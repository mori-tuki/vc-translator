import argparse
import base64
import json
import logging
import os
import re
import signal
import sys
import threading
import time
import unicodedata
from functools import partial
from pathlib import Path

from translator import (
    ConfigurationError, TranslationError, open_translator, settings, start_translator, startup_advice, status,
)

SAMPLE_RATE = 16_000
MAX_PCM_BYTES = 15 * SAMPLE_RATE * 2
MIN_SPEECH_SECONDS = 0.4
MAX_NO_SPEECH_PROB = 0.6
DEFAULT_MAX_HOURS = 3
EMIT_LOCK = threading.Lock()


def max_hours(value=None):
    """Hours before the tool stops by itself (MAX_HOURS, default 3, up to 24)."""
    value = os.getenv("MAX_HOURS", "") if value is None else value
    if not str(value).strip():
        return DEFAULT_MAX_HOURS
    hours = float(value)
    if not 0 < hours <= 24:
        raise ValueError("MAX_HOURS")
    return hours


def normalize(text):
    return "".join(
        char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum()
    )


HALLUCINATIONS = re.compile("(?:" + "|".join(map(normalize, (
    "ご視聴ありがとうございました",
    "ご視聴ありがとう",
    "ご視聴ありがとうございます",
    "チャンネル登録よろしくお願いします",
    "字幕をご覧いただきありがとうございます",
    "Thank you for watching",
    "Thanks for watching",
    "Thank you for listening",
    "Please subscribe to my channel",
    "Subtitles by the Amara.org community",
))) + ")+")


def clean_transcript(segments, speech_seconds):
    if speech_seconds < MIN_SPEECH_SECONDS:
        return ""
    accepted = []
    for segment in segments:
        text = segment.text.strip()
        normalized = normalize(text)
        if (segment.no_speech_prob <= MAX_NO_SPEECH_PROB and normalized
                and not HALLUCINATIONS.fullmatch(normalized)):
            accepted.append(text)
    return " ".join(accepted)


def configured_languages(value):
    if value == "auto":
        return None
    languages = set(part.strip() for part in value.split(","))
    if not languages or not languages <= {"ja", "en"}:
        raise ValueError("LANGS")
    return languages


def load_whisper(choice):
    import ctranslate2
    import numpy as np
    from faster_whisper import WhisperModel

    def load(model, device, compute_type):
        started = time.monotonic()
        engine = WhisperModel(model, device=device, compute_type=compute_type)
        # Keep VAD off for the probe so the silent input reaches the CUDA kernels.
        segments, _ = engine.transcribe(
            np.zeros(SAMPLE_RATE, dtype=np.float32),
            language="en", vad_filter=False, condition_on_previous_text=False,
        )
        list(segments)
        status(f"Whisper ready ({model}, {device}) {time.monotonic() - started:.2f}s")
        return engine

    if choice == "small":
        return load("small", "cpu", "int8")
    if choice not in {"auto", "large-v3-turbo"}:
        raise ValueError("WHISPER_MODEL")

    try:
        if ctranslate2.get_cuda_device_count():
            return load("large-v3-turbo", "cuda", "float16")
    except Exception as error:
        status(f"Whisper CUDA probe failed ({type(error).__name__})")
    cpu_model = "small" if choice == "auto" else choice
    return load(cpu_model, "cpu", "int8")


def transcribe(engine, audio, languages):
    options = {
        "vad_filter": True,
        "vad_parameters": {"speech_pad_ms": 0},
        "condition_on_previous_text": False,
    }
    segments, info = engine.transcribe(audio, **options)
    speech_seconds = info.duration_after_vad
    if speech_seconds < MIN_SPEECH_SECONDS:
        return "", info.language

    language = info.language
    if languages and language not in languages:
        candidates = [
            (code, probability) for code, probability in (info.all_language_probs or [])
            if code in languages
        ]
        if not candidates:
            return "", language
        language = max(candidates, key=lambda candidate: candidate[1])[0]
        segments, _ = engine.transcribe(audio, language=language, **options)
    return clean_transcript(segments, speech_seconds), language


def process_audio(
    engine, translator, audio, languages, speaker, translate=True, *,
    japanese_only=False, direction=None, on_translation=None,
):
    """Transcribe and translate one utterance.

    With a deferred translator (Codex) and an on_translation callback, the result
    comes back with the original only and translation_pending=True; the
    translation arrives later through on_translation(text or None).
    """
    started = time.monotonic()
    original, language = transcribe(engine, audio, languages)
    if direction == "ja2en":
        translate = translate and language == "ja"
    elif direction == "en2ja" or japanese_only:
        translate = translate and language != "ja"
    translate = bool(original and translate)
    translation = None
    pending = False
    if translate and not getattr(translator, "available", True):
        translate = False  # The translator failed its startup check: originals only.
    elif translate and getattr(translator, "deferred", False) and on_translation is not None:
        pending = translator.submit(speaker, original, language, on_translation)
        translate = pending
    if translate and not pending:
        translation = translator.translate(speaker, original, language)
    return {
        "type": "result",
        "original": original,
        "language": language,
        "translation": translation,
        "translation_pending": pending,
        "translation_failed": bool(translate and not pending and not translation),
        "audio_seconds": round(len(audio) / SAMPLE_RATE, 3),
        "seconds": round(time.monotonic() - started, 3),
    }


def emit(frame):
    with EMIT_LOCK:
        print(json.dumps(frame, ensure_ascii=False), flush=True)


def translation_sender(request_id):
    def send(translation):
        emit({"type": "translation", "id": request_id, "translation": translation})
    return send


def serve(engine, translator, languages):
    import numpy as np

    # "none" makes the join notice say that only originals are posted.
    kind = translator.kind if getattr(translator, "available", True) else "none"
    emit({"type": "ready", "translator": kind})
    for line in sys.stdin:
        try:
            frame = json.loads(line)
            pcm = base64.b64decode(frame["pcm"], validate=True)
            speaker = frame["speaker"]
            translate = frame.get("translate", True)
            request_id = frame.get("id")
            if not (0 < len(pcm) <= MAX_PCM_BYTES and len(pcm) % 2 == 0
                    and isinstance(speaker, str) and isinstance(translate, bool)
                    and (request_id is None or type(request_id) is int)):
                raise ValueError()
            audio = np.frombuffer(pcm, dtype="<i2").astype(np.float32) / 32768
            on_translation = translation_sender(request_id) if request_id is not None else None
            result = process_audio(
                engine, translator, audio, languages, speaker, translate, on_translation=on_translation,
            )
            emit({**result, "id": request_id})
        except Exception as error:
            status(f"worker request failed ({type(error).__name__})")
            emit({"type": "error"})


def main():
    parser = argparse.ArgumentParser(description="Local speech transcription and translation")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--wav", metavar="FILE")
    mode.add_argument("--selftest", action="store_true")
    mode.add_argument("--desktop", action="store_true", help="caption the Windows default output")
    parser.add_argument("--direction", choices=("en2ja", "ja2en"), help="desktop translation direction (default: en2ja)")
    parser.add_argument("--log", type=Path, metavar="FOLDER", help="enable desktop text logs in FOLDER")
    args = parser.parse_args()
    if not args.desktop and (args.direction is not None or args.log is not None):
        parser.error("--direction and --log require --desktop")
    logging.getLogger("faster_whisper").disabled = True
    stage = "configuration"
    try:
        if args.selftest:
            stage = "Whisper startup"
            load_whisper(os.getenv("WHISPER_MODEL", "auto"))
            return 0
        config = settings("WHISPER_MODEL", "MAX_HOURS", "LANGS")
        whisper_model = config["WHISPER_MODEL"] or "auto"
        translator = open_translator(defer_cleanup=args.desktop)
        if args.desktop:
            stage = "desktop"
            if sys.platform != "win32":
                status("desktop mode requires Windows")
                return 1
            from desktop import run_desktop

            return run_desktop(
                lambda: load_whisper(whisper_model),
                translator,
                partial(process_audio, languages=None, speaker="desktop"),
                direction=args.direction or "en2ja",
                log_folder=args.log,
                max_seconds=max_hours(config["MAX_HOURS"]) * 3600,
            )
        languages = configured_languages(config["LANGS"] or "ja,en")
        stage = "Whisper startup"
        engine = load_whisper(whisper_model)
        stage = "translator startup"
        # Never raises for translator trouble: a failed check gives originals only.
        translator = start_translator(translator)
        try:
            if args.wav:
                from faster_whisper.audio import decode_audio

                stage = "WAV transcription"
                audio = decode_audio(args.wav, sampling_rate=SAMPLE_RATE)
                result = process_audio(engine, translator, audio, languages, "WAV")
                emit(result)
                return int(not result["original"] or not result["translation"])
            stage = "worker"
            serve(engine, translator, languages)
        finally:
            translator.close()
        return 0
    except KeyboardInterrupt:
        return 130
    except TranslationError as error:
        status(f"{stage} failed ({error})")
        if isinstance(error, ConfigurationError):
            status(startup_advice(error))
        return 1
    except Exception as error:
        status(f"{stage} failed ({type(error).__name__})")
        return 1


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")

    def on_terminate(*_):
        raise KeyboardInterrupt()

    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, on_terminate)
    raise SystemExit(main())
