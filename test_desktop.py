import json
import queue
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from desktop import CaptionLog, PendingAudio, SpeechSegmenter, resample_audio, translator_startup_message
from translator import (
    ClaudeSession, ClaudeTranslator, CodexTranslator, TranslationError, UnavailableTranslator, start_translator,
)
from worker import process_audio


class StartupTests(unittest.TestCase):
    def test_claude_login_error_has_actionable_message_without_raw_output(self):
        cli = ClaudeSession.__new__(ClaudeSession)
        cli.requests, cli.events, cli.verified, cli.turns = queue.Queue(), queue.Queue(), False, 0
        cli.events.put({"type": "result", "is_error": True, "result": "Not logged in. Run /login. private"})
        with self.assertRaises(TranslationError) as failure:
            cli.ask("startup check", "こんにちは", "ja", 1)
        self.assertNotIn("private", str(failure.exception))
        message = translator_startup_message(failure.exception)
        self.assertIn("ログインが必要", message)
        self.assertIn("claude", message)

    def test_translator_startup_messages_are_specific_and_safe(self):
        for error, hint in (
            (TranslationError("Claude CLI unavailable"), "PATH"),
            (TranslationError("Claude CLI version does not support the startup flags"), "更新"),
            (TranslationError("Claude tool or MCP isolation failed"), "MCP"),
            (TimeoutError(), "タイムアウト"),
            (OSError("private"), "実行権限"),
        ):
            with self.subTest(error=error):
                message = translator_startup_message(error)
                self.assertIn(hint, message)
                self.assertNotIn("private", message)

    def test_unknown_startup_error_names_the_chosen_translator(self):
        for kind, name in (
            ("local", "ローカル LLM"), ("anthropic-api", "Anthropic API"), ("openai-api", "OpenAI API"),
            ("claude-cli", "Claude CLI"), ("codex-cli", "Codex CLI"),
        ):
            with self.subTest(kind=kind):
                message = translator_startup_message(TranslationError("something new"), kind)
                self.assertIn(name, message)
                if kind != "claude-cli":
                    self.assertNotIn("Claude", message)
                self.assertNotIn("something new", message)
                self.assertIn(name, translator_startup_message(OSError("private"), kind))

    def test_failed_startup_check_gives_originals_only_stand_in(self):
        for error in (TranslationError("local model check failed (check LOCAL_LLM_URL and LOCAL_LLM_MODEL)"),
                      TimeoutError(), OSError("private")):
            with self.subTest(error=error):
                broken = Mock(kind="local", spec=["kind", "__enter__", "close"])
                broken.__enter__ = Mock(side_effect=error)
                with patch("translator.status") as log:
                    active = start_translator(broken)
                broken.close.assert_called_once()
                self.assertIsInstance(active, UnavailableTranslator)
                self.assertFalse(active.available)
                self.assertTrue(active.notice().startswith("翻訳役が使えないので原文だけ表示しています（理由："))
                self.assertNotIn("private", active.notice() + str(log.call_args_list))

    def test_codex_without_cli_or_failed_check_gives_originals_only(self):
        for executable, reason in ((None, "見つかりません"), ("codex", "起動確認に失敗")):
            with self.subTest(executable=executable), patch("translator.status"):
                codex = CodexTranslator(executable=executable, runner=Mock(side_effect=TimeoutError()))
                codex.executable, codex.available = executable, bool(executable)
                active = start_translator(codex)
                self.assertIsInstance(active, UnavailableTranslator)
                self.assertIn(reason, active.notice())
                self.assertIn("Codex", active.notice())

    def test_working_translator_is_kept(self):
        working = Mock(kind="local", spec=["kind", "__enter__", "close"])
        working.__enter__ = Mock()
        self.assertIs(start_translator(working), working)
        working.close.assert_not_called()


class SegmenterTests(unittest.TestCase):
    def setUp(self):
        self.segmenter = SpeechSegmenter(rate=1000, channels=2)
        self.loud = self.packet(2400)
        self.silence = self.packet(0)

    @staticmethod
    def packet(level):
        return np.full(200, level, dtype="<i2").tobytes()

    def test_cuts_after_quiet_packets(self):
        self.assertEqual(list(self.segmenter.push(self.loud, 0.1)), [])
        for step in range(2, 7):
            self.assertEqual(list(self.segmenter.push(self.silence, step / 10)), [])
        self.assertEqual(
            list(self.segmenter.push(self.silence, 0.7)), [self.loud + self.silence * 6],
        )
        self.assertEqual(list(self.segmenter.push(self.silence, 0.8)), [])

    def test_cuts_if_wasapi_stops_delivering_packets(self):
        self.assertEqual(list(self.segmenter.push(self.loud, 0.1)), [])
        self.assertEqual(list(self.segmenter.advance(0.699)), [])
        self.assertEqual(list(self.segmenter.advance(0.7)), [self.loud])
        self.assertEqual(list(self.segmenter.advance(1)), [])

    def test_cuts_before_accepting_a_packet_after_a_gap(self):
        list(self.segmenter.push(self.loud, 0.1))
        self.assertEqual(list(self.segmenter.push(self.loud, 1)), [self.loud])
        self.assertEqual(list(self.segmenter.advance(1.61)), [self.loud])

    def test_cuts_at_six_seconds_at_quietest_boundary_and_keeps_tail(self):
        soft = self.packet(300)
        for step in range(1, 60):
            pcm = soft if step == 50 else self.loud
            self.assertEqual(list(self.segmenter.push(pcm, step / 10)), [])
        self.assertEqual(list(self.segmenter.push(self.loud, 6)), [self.loud * 49 + soft])
        self.assertEqual(list(self.segmenter.advance(6.61)), [self.loud * 10])

    def test_resamples_stereo_to_mono_at_16_khz(self):
        for rate in (48000, 44100):
            with self.subTest(rate=rate):
                pcm = np.full(rate * 2, 16000, dtype="<i2").tobytes()
                audio = resample_audio(pcm, rate, 2)
                self.assertEqual(audio.shape, (16000,))
                self.assertEqual(audio.dtype, np.float32)
                self.assertGreater(audio[8000], 0)


class PendingAudioTests(unittest.TestCase):
    def test_drops_oldest_waiting_audio_and_discards_on_close(self):
        pending = PendingAudio()
        for item in ("old", "recent", "latest"):
            pending.put(item)
        self.assertEqual(pending.get(), "recent")
        self.assertEqual(pending.get(), "latest")
        pending.put("discard on close")
        pending.close()
        pending.put("discard after close")
        self.assertIsNone(pending.get())


class CaptionTests(unittest.TestCase):
    @staticmethod
    def recognize(text, language):
        segment = SimpleNamespace(text=text, no_speech_prob=0.1)
        info = SimpleNamespace(language=language, duration_after_vad=1)
        return Mock(transcribe=Mock(return_value=([segment], info)))

    def test_japanese_caption_skips_claude(self):
        translator = Mock()
        result = process_audio(
            self.recognize("こんにちは。", "ja"), translator, [0], None, "desktop", japanese_only=True,
        )
        self.assertEqual(result["original"], "こんにちは。")
        self.assertIsNone(result["translation"])
        self.assertFalse(result["translation_failed"])
        translator.translate.assert_not_called()

    def test_directions_change_claude_target(self):
        protocol = ClaudeSession.__new__(ClaudeSession)
        protocol.requests, protocol.events, protocol.verified = queue.Queue(), queue.Queue(), True
        session = Mock(turns=0, ask=protocol.ask)
        protocol.events.put({"type": "result", "result": "Hello"})  # Warm-up.
        with patch("translator.status"), ClaudeTranslator(session_factory=Mock(return_value=session)) as translator:
            protocol.requests.get_nowait()
            for direction, original, language, translation, target in (
                ("en2ja", "Good morning.", "en", "おはようございます。", "ja"),
                ("ja2en", "おはようございます。", "ja", "Good morning.", "en"),
            ):
                with self.subTest(direction=direction):
                    protocol.events.put({"type": "result", "result": translation})
                    result = process_audio(
                        self.recognize(original, language), translator, [0], None, "desktop", direction=direction,
                    )
                    self.assertEqual(result["translation"], translation)
                    frame = json.loads(protocol.requests.get_nowait())
                    self.assertIn(f'target="{target}"', frame["message"]["content"])

                    result = process_audio(
                        self.recognize(translation, target), translator, [0], None, "desktop", direction=direction,
                    )
                    self.assertEqual(result["original"], translation)
                    self.assertIsNone(result["translation"])
                    self.assertFalse(result["translation_failed"])
                    self.assertTrue(protocol.requests.empty())

    def test_english_caption_survives_timeout_while_claude_cleanup_is_pending(self):
        first = Mock(turns=0)
        first.ask.side_effect = ["Hello", TimeoutError()]
        release = threading.Event()
        first.close.side_effect = lambda: release.wait(2)
        replacement = Mock()
        replacement.ask.return_value = "Hello"
        factory = Mock(side_effect=[first, replacement])
        with patch("translator.status"), ClaudeTranslator(
            session_factory=factory, defer_cleanup=True,
        ) as translator:
            try:
                result = process_audio(
                    self.recognize("Good morning.", "en"), translator, [0], None, "desktop",
                    japanese_only=True,
                )
                first.ask.assert_called_with("desktop", "Good morning.", "en", 8)
                self.assertEqual(result["original"], "Good morning.")
                self.assertIsNone(result["translation"])
                self.assertTrue(result["translation_failed"])
                self.assertLess(result["seconds"], 2)
            finally:
                release.set()


class CaptionLogTests(unittest.TestCase):
    def test_logging_is_off_by_default_and_creates_no_file(self):
        with TemporaryDirectory() as temporary, patch("desktop.Path.cwd", return_value=Path(temporary)):
            log = CaptionLog()
            log.write("Good morning.", "おはようございます。")
            self.assertFalse(log.enabled)
            self.assertEqual(list(Path(temporary).iterdir()), [])

    def test_enabled_logging_writes_one_utf8_line_per_caption(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary) / "logs"
            log = CaptionLog(folder)
            self.assertTrue(log.enabled)
            self.assertFalse(folder.exists())
            log.write("おはよう\nございます。", "Good\tmorning.")
            path, = folder.iterdir()
            self.assertRegex(path.name, r"^vc_log_\d{8}_\d{6}\.txt$")
            row, = path.read_text(encoding="utf-8").splitlines()
            timestamp, original, translation = row.split("\t")
            self.assertRegex(timestamp, r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$")
            self.assertEqual((original, translation), ("おはよう ございます。", "Good morning."))

            log.enabled = False
            log.write("Skipped", "Skipped")
            log.enabled = True
            log.write("Original only.", None)
            rows = path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(rows), 2)
            self.assertEqual(rows[-1].split("\t")[1:], ["Original only.", ""])
