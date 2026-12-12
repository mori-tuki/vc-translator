import ctypes
import itertools
import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path
from typing import NamedTuple

import numpy as np

from translator import TranslationError, UnavailableTranslator, start_translator, startup_advice, status

SILENCE_SECONDS = 0.6
MAX_SEGMENT_SECONDS = 6
CUT_SEARCH_SECONDS = 1.5
QUIET_RMS = 160  # About -46 dBFS in signed 16-bit PCM.
DIRECTION_LABELS = {"en2ja": "英→日", "ja2en": "日→英"}


class AudioPacket(NamedTuple):
    pcm: bytes
    start: float
    end: float
    rms: float


class SpeechSegmenter:
    def __init__(self, rate, channels):
        self.bytes_per_second = rate * channels * 2
        self.packets = []
        self.last_loud = None

    def push(self, pcm, ended_at):
        started_at = ended_at - len(pcm) / self.bytes_per_second
        # Check for a gap before letting resumed audio extend the previous turn.
        yield from self.advance(started_at)
        samples = np.frombuffer(pcm, dtype="<i2").astype(np.float32)
        rms = np.sqrt(np.mean(samples ** 2))
        if rms >= QUIET_RMS:
            self.last_loud = ended_at
        if self.packets or self.last_loud is not None:
            self.packets.append(AudioPacket(pcm, started_at, ended_at, rms))
        yield from self.advance(ended_at)

    def advance(self, now):
        while self.packets:
            deadline = self.packets[0].start + MAX_SEGMENT_SECONDS
            silence_at = self.last_loud + SILENCE_SECONDS
            if silence_at <= min(now, deadline):
                yield self._take(len(self.packets))
            elif now >= deadline:
                # Prefer the latest boundary when the levels are equal.
                candidates = [
                    (packet.rms, -index) for index, packet in enumerate(self.packets, 1)
                    if deadline - CUT_SEARCH_SECONDS <= packet.end <= deadline
                ]
                cut = -min(candidates)[1] if candidates else len(self.packets)
                yield self._take(cut)
            else:
                return

    def _take(self, count):
        pcm = b"".join(packet.pcm for packet in self.packets[:count])
        self.packets = self.packets[count:]
        self.last_loud = next(
            (packet.end for packet in reversed(self.packets) if packet.rms >= QUIET_RMS), None,
        )
        if self.last_loud is None:
            self.packets.clear()
        return pcm


class PendingAudio:
    def __init__(self):
        self.items = deque(maxlen=2)
        self.condition = threading.Condition()
        self.closed = False

    def put(self, item):
        with self.condition:
            if not self.closed:
                self.items.append(item)
                self.condition.notify()

    def get(self):
        with self.condition:
            self.condition.wait_for(lambda: self.items or self.closed)
            return self.items.popleft() if self.items else None

    def close(self):
        with self.condition:
            self.closed = True
            self.items.clear()
            self.condition.notify_all()


def resample_audio(pcm, rate, channels):
    import av

    layout = "stereo" if channels == 2 else "mono"
    samples = np.frombuffer(pcm, dtype="<i2").reshape(1, -1)
    frame = av.AudioFrame.from_ndarray(samples, format="s16", layout=layout)
    frame.sample_rate = rate
    resampler = av.AudioResampler(format="s16", layout="mono", rate=16000)
    frames = resampler.resample(frame) + resampler.resample(None)
    if not frames:
        return np.empty(0, dtype=np.float32)
    samples = np.concatenate([frame.to_ndarray().reshape(-1) for frame in frames])
    return samples.astype(np.float32) / 32768


def record(pending, ui, stopping):
    import pyaudiowpatch as pyaudio

    packets = queue.SimpleQueue()

    def callback(pcm, _frames, _timing, _flags):
        if pcm:
            packets.put((pcm, time.monotonic()))
        return None, pyaudio.paContinue

    with pyaudio.PyAudio() as audio:
        device = audio.get_default_wasapi_loopback()
        rate = int(device["defaultSampleRate"])
        channels = min(2, device["maxInputChannels"])
        segmenter = SpeechSegmenter(rate, channels)
        with audio.open(
            format=pyaudio.paInt16, channels=channels, rate=rate, input=True,
            input_device_index=device["index"], frames_per_buffer=rate // 50,
            stream_callback=callback,
        ) as stream:
            ui.put(("status", "聞いています"))
            while not stopping.is_set():
                try:
                    packet = packets.get(timeout=0.05)
                except queue.Empty:
                    if not stream.is_active():
                        raise RuntimeError("WASAPI stream stopped")
                    segments = segmenter.advance(time.monotonic())
                else:
                    segments = segmenter.push(*packet)
                for pcm in segments:
                    pending.put((pcm, rate, channels))


class CaptionLog:
    def __init__(self, folder=None):
        self.folder = Path.cwd() if folder is None else Path(folder)
        self.enabled = folder is not None
        self.path = None

    def write(self, original, translation):
        if not self.enabled:
            return
        now = datetime.now()
        if self.path is None:
            self.folder.mkdir(parents=True, exist_ok=True)
            self.path = self.folder / f"vc_log_{now:%Y%m%d_%H%M%S}.txt"
        fields = [now.isoformat(sep=" ", timespec="seconds")]
        for text in (original, translation or ""):
            fields.append(" ".join(text.replace("\t", " ").splitlines()))
        with self.path.open("a", encoding="utf-8", newline="\n") as log:
            log.write("\t".join(fields) + "\n")


class CaptionBoard:
    """The last three captions. Codex translations arrive after their original."""

    def __init__(self, log):
        self.log = log
        self.recent = deque(maxlen=3)
        self.waiting = {}

    def add(self, caption_id, original, translation, pending):
        entry = {"original": original, "translation": translation, "pending": pending}
        self.recent.append(entry)
        if pending:
            self.waiting[caption_id] = entry
        else:
            self.log.write(original, translation)

    def resolve(self, caption_id, translation):
        entry = self.waiting.pop(caption_id, None)
        if entry is None:
            return False
        entry["translation"] = translation
        entry["pending"] = False
        self.log.write(entry["original"], translation)
        return any(item is entry for item in self.recent)

    def clear(self):
        self.recent.clear()


def translator_startup_message(error, kind=None):
    """Japanese guidance named after the chosen translator (see translator.startup_advice)."""
    return startup_advice(error, kind)


def run_desktop(
    load_engine, translator, process_audio, *, direction="en2ja", log_folder=None, max_seconds=None,
):
    import tkinter as tk

    ctypes.windll.shcore.SetProcessDpiAwareness(1)
    root = tk.Tk()
    root.title("VC Translator")
    root.geometry("760x330")
    root.configure(bg="black")
    root.attributes("-topmost", True)
    root.attributes("-alpha", 0.85)

    font = "Yu Gothic UI"
    toolbar = tk.Frame(root, bg="black")
    toolbar.pack(fill="x", padx=12, pady=(5, 0))
    status_bar = tk.Frame(root, bg="black")
    status_bar.pack(fill="x", padx=16, pady=(2, 0))
    indicator = tk.Label(status_bar, text="準備中…", bg="black", fg="#cccccc", font=(font, 11))
    captions = tk.Text(
        root, bg="black", fg="white", wrap="word", relief="flat",
        highlightthickness=0, padx=16, pady=6, state="disabled",
    )
    captions.tag_configure("original", foreground="#cccccc", spacing1=5)
    captions.tag_configure("translation", spacing3=4)
    # Shown only when the translator could not start (originals only).
    notice = tk.Label(
        root, text="", bg="black", fg="#ffcc66", font=(font, 10), anchor="w", justify="left", wraplength=720,
    )
    notice.bind("<Configure>", lambda event: notice.configure(wraplength=max(200, event.width - 8)))
    captions.pack(fill="both", expand=True)

    pending = PendingAudio()
    ui = queue.SimpleQueue()
    stopping = threading.Event()
    failed = threading.Event()
    original_font_size = 14
    translation_font_size = 23
    font_adjustment = 0
    caption_log = CaptionLog(log_folder)
    board = CaptionBoard(caption_log)
    caption_ids = itertools.count(1)
    log_checked = tk.BooleanVar(master=root, value=caption_log.enabled)
    recording = tk.Label(
        status_bar, text="● 記録中" if caption_log.enabled else "", bg="black", fg="#ff8181", font=(font, 10),
    )
    recording.pack(side="right", padx=(8, 0))
    indicator.pack(side="left")

    def resize_captions(steps):
        nonlocal font_adjustment
        font_adjustment += steps * 2
        font_adjustment = min(72 - original_font_size, max(12 - translation_font_size, font_adjustment))
        for tag, base_size in (("original", original_font_size), ("translation", translation_font_size)):
            size = min(72, max(12, base_size + font_adjustment))
            captions.tag_configure(tag, font=(font, size, "bold"))
        captions.see("end-1c")
        return "break"

    def toggle_direction():
        nonlocal direction
        direction = "ja2en" if direction == "en2ja" else "en2ja"
        direction_button.configure(text=DIRECTION_LABELS[direction])

    def set_logging():
        enabled = log_checked.get()
        if enabled and collect_updates():
            render_captions()
        caption_log.enabled = enabled
        recording.configure(text="● 記録中" if enabled else "")

    def clear_captions(_event=None):
        collect_updates()
        board.clear()
        render_captions()
        return "break"

    def stop():
        stopping.set()
        pending.close()

    def fail(stage, error):
        if not stopping.is_set():
            reason = str(error) if isinstance(error, TranslationError) else type(error).__name__
            status(f"desktop {stage} failed ({reason})")
            failed.set()
            ui.put(("status", "起動または処理に失敗しました。コンソールを確認してください。"))
            stop()

    def capture():
        try:
            record(pending, ui, stopping)
        except Exception as error:
            fail("capture", error)

    def process():
        recorder = threading.Thread(target=capture, name="desktop capture")
        stage = "Whisper startup"
        try:
            engine = load_engine()
            if stopping.is_set():
                return
            stage = "translator startup"
            active = start_translator(translator)
            if isinstance(active, UnavailableTranslator):
                ui.put(("notice", active.notice()))
            stage = "processing"
            if stopping.is_set():
                return
            recorder.start()
            while (turn := pending.get()) is not None:
                turn_direction = direction
                audio = resample_audio(*turn)
                if not audio.size:
                    continue
                caption_id = next(caption_ids)
                result = process_audio(
                    engine, active, audio, direction=turn_direction,
                    on_translation=lambda text, caption_id=caption_id: ui.put(("translation", (caption_id, text))),
                )
                if result["original"] and not stopping.is_set():
                    ui.put(("caption", (
                        caption_id, result["original"], result["translation"],
                        result.get("translation_pending", False),
                    )))
        except Exception as error:
            fail(stage, error)
        finally:
            if recorder.ident is not None:
                recorder.join()
            translator.close()

    def collect_updates():
        changed = False
        while True:
            try:
                kind, value = ui.get_nowait()
            except queue.Empty:
                return changed
            if kind == "status":
                indicator.configure(text=value)
                continue
            if kind == "notice":
                notice.configure(text=value)
                if not notice.winfo_ismapped():
                    notice.pack(fill="x", padx=16, pady=(2, 0), before=captions)
                continue
            try:
                if kind == "caption":
                    board.add(*value)
                    changed = True
                elif board.resolve(*value):
                    changed = True
            except OSError as error:
                changed = True
                caption_log.enabled = False
                log_checked.set(False)
                recording.configure(text="ログを書き込めません")
                status(f"desktop log failed ({type(error).__name__})")

    def render_captions():
        captions.configure(state="normal")
        captions.delete("1.0", "end")
        for entry in board.recent:
            captions.insert("end", entry["original"] + "\n", "original")
            if entry["translation"]:
                captions.insert("end", entry["translation"] + "\n", "translation")
            elif entry["pending"]:
                captions.insert("end", "…\n", "original")
        captions.configure(state="disabled")
        captions.see("end-1c")

    def update():
        if collect_updates():
            render_captions()
        root.after(100, update)

    button_style = {"font": (font, 10), "padx": 5, "pady": 0}
    tk.Button(toolbar, text="A−", command=lambda: resize_captions(-1), **button_style).pack(side="left")
    tk.Button(toolbar, text="A＋", command=lambda: resize_captions(1), **button_style).pack(side="left")
    direction_button = tk.Button(
        toolbar, text=DIRECTION_LABELS[direction], command=toggle_direction, **button_style,
    )
    direction_button.pack(side="left", padx=(6, 0))
    tk.Button(toolbar, text="消去", command=clear_captions, **button_style).pack(side="left", padx=(6, 0))
    tk.Checkbutton(
        toolbar, text="ログ保存", variable=log_checked, command=set_logging,
        font=(font, 10), bg="black", fg="white", activebackground="black", activeforeground="white",
        selectcolor="#303030", pady=0,
    ).pack(side="left", padx=(6, 0))

    root.update_idletasks()
    root.minsize(max(320, toolbar.winfo_reqwidth() + 24), 150)
    resize_captions(0)
    for key in ("minus", "KP_Subtract"):
        root.bind(f"<Control-{key}>", lambda _event: resize_captions(-1))
    for key in ("plus", "equal", "KP_Add"):
        root.bind(f"<Control-{key}>", lambda _event: resize_captions(1))
    root.bind("<Control-l>", clear_captions)
    processor = threading.Thread(target=process, name="desktop processing")
    root.protocol("WM_DELETE_WINDOW", root.destroy)
    root.bind("<Escape>", lambda _event: root.destroy())
    root.after(0, processor.start)
    root.after(100, update)
    if max_seconds:
        def reach_limit():
            hours = max_seconds / 3600
            status(f"stopping after the {hours:g}-hour limit (MAX_HOURS)")
            indicator.configure(text=f"上限の {hours:g} 時間になったので終了します")
            stop()
            root.after(3000, root.destroy)

        root.after(int(max_seconds * 1000), reach_limit)
    try:
        root.mainloop()
    finally:
        stop()
        translator.close()
        if processor.ident is not None:
            processor.join()
    return int(failed.is_set())
