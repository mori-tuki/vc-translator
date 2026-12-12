import json
import os
import queue
import unittest
from pathlib import Path
from tempfile import gettempdir
from types import SimpleNamespace
from unittest.mock import Mock, patch

from translator import ClaudeSession, ClaudeTranslator, TranslationError, claude_environment
from worker import clean_transcript, load_whisper, process_audio, transcribe


def segment(text, no_speech_prob=0.1):
    return SimpleNamespace(text=text, no_speech_prob=no_speech_prob)


def recognizer(text="明日は駅で会いましょう。", language="ja"):
    info = SimpleNamespace(language=language, duration_after_vad=1.0, all_language_probs=[])
    return Mock(transcribe=Mock(return_value=(iter([segment(text)]), info)))


def session():
    cli = Mock(turns=0)
    cli.ask.return_value = "Hello."
    return cli


class WhisperTests(unittest.TestCase):
    def test_discards_short_speech(self):
        self.assertEqual(clean_transcript([segment("Hello")], 0.399), "")
        self.assertEqual(clean_transcript([segment("Hello")], 0.4), "Hello")

    def test_discards_high_no_speech_probability_and_empty_text(self):
        segments = [segment("made up", 0.61), segment("  "), segment("Hello", 0.6)]
        self.assertEqual(clean_transcript(segments, 1), "Hello")

    def test_discards_stock_hallucinations_with_punctuation_and_repetition(self):
        segments = [segment("ご視聴ありがとうございました。"),
                    segment("Thank you for watching! THANK YOU FOR WATCHING."),
                    segment("ありがとうございました。")]
        self.assertEqual(clean_transcript(segments, 2), "ありがとうございました。")

    def test_redecodes_with_best_permitted_language(self):
        info = SimpleNamespace(
            language="zh", duration_after_vad=1, all_language_probs=[
                ("zh", 0.49), ("ja", 0.34), ("en", 0.17),
            ],
        )
        engine = Mock()
        engine.transcribe.side_effect = [
            (iter([segment("你好")]), info),
            (iter([segment("こんにちは")]), info),
        ]
        self.assertEqual(transcribe(engine, [], {"ja", "en"}), ("こんにちは", "ja"))
        self.assertEqual(engine.transcribe.call_args.kwargs["language"], "ja")

    def test_auto_falls_back_if_cuda_fails_on_first_decode(self):
        gpu = Mock()
        gpu.transcribe.return_value = (self.failed_decode(), None)
        cpu = Mock()
        cpu.transcribe.return_value = (iter(()), None)
        modules = {
            "ctranslate2": SimpleNamespace(get_cuda_device_count=lambda: 1),
            "numpy": SimpleNamespace(zeros=Mock(), float32="f32"),
            "faster_whisper": SimpleNamespace(WhisperModel=Mock(side_effect=[gpu, cpu])),
        }
        with patch.dict("sys.modules", modules), patch("worker.status"):
            self.assertIs(load_whisper("auto"), cpu)
        self.assertEqual(
            modules["faster_whisper"].WhisperModel.call_args_list[1].args, ("small",),
        )

    @staticmethod
    def failed_decode():
        raise RuntimeError("test CUDA decode failure")
        yield


class TranslationTests(unittest.TestCase):
    def test_claude_starts_in_empty_os_temp_workdir(self):
        def check_directory(*args, cwd, **kwargs):
            self.assertEqual(cwd.parent.parent.resolve(), Path(gettempdir()).resolve())
            self.assertEqual(list(cwd.iterdir()), [])
            self.assertTrue((cwd.parent / "settings.json").is_file())
            raise OSError("mock startup failure")

        with (
            patch("translator.shutil.which", return_value="claude"),
            patch("translator.load_glossary", return_value=""),
            patch("translator.subprocess.Popen", side_effect=check_directory) as launch,
        ):
            with self.assertRaisesRegex(OSError, "mock startup failure"):
                ClaudeSession("haiku")
            self.assertFalse(launch.call_args.kwargs["cwd"].parent.exists())

    def test_mock_translation_flows_through_worker(self):
        cli = session()
        cli.ask.side_effect = ["Hello.", "Let's meet at the station tomorrow."]
        with ClaudeTranslator(session_factory=Mock(return_value=cli)) as translator:
            result = process_audio(recognizer(), translator, [0], {"ja", "en"}, "Speaker")
        self.assertEqual(result["translation"], "Let's meet at the station tomorrow.")
        self.assertFalse(result["translation_failed"])
        cli.ask.assert_called_with("Speaker", "明日は駅で会いましょう。", "ja", 8)

    def test_timeout_returns_original_only_and_starts_replacement(self):
        cli, replacement = session(), session()
        cli.ask.side_effect = ["Hello.", TimeoutError()]
        factory = Mock(side_effect=[cli, replacement])
        with ClaudeTranslator(session_factory=factory) as translator:
            result = process_audio(recognizer(), translator, [0], {"ja", "en"}, "Speaker")
            self.assertEqual(result["original"], "明日は駅で会いましょう。")
            self.assertIsNone(result["translation"])
            self.assertTrue(result["translation_failed"])
            translator.pending.result(timeout=2)
            self.assertIsNone(translator.active)
        cli.close.assert_called_once()
        replacement.close.assert_called_once()

    def test_queue_can_request_original_without_calling_claude(self):
        translator = Mock()
        result = process_audio(recognizer(), translator, [0], {"ja", "en"}, "Speaker", False)
        self.assertTrue(result["original"])
        self.assertIsNone(result["translation"])
        self.assertFalse(result["translation_failed"])
        translator.translate.assert_not_called()

    def test_prepares_replacement_before_twentieth_turn(self):
        first, second = session(), session()
        factory = Mock(side_effect=[first, second])
        with ClaudeTranslator(session_factory=factory) as translator:
            for _ in range(19):
                translator.translate("Speaker", "こんにちは", "ja")
            translator.pending.result(timeout=2)
            self.assertEqual(first.turns, 19)
            self.assertEqual(second.turns, 0)
            translator.translate("Speaker", "こんにちは", "ja")
            first.close.assert_called_once()
            translator.translate("Speaker", "こんにちは", "ja")
            self.assertEqual(second.turns, 1)

    def test_requires_empty_tool_and_mcp_lists_in_real_protocol_handler(self):
        cli = ClaudeSession.__new__(ClaudeSession)
        cli.requests, cli.events, cli.verified = queue.Queue(), queue.Queue(), False
        cli.events.put({"type": "system", "tools": [], "mcp_servers": [{"name": "test"}]})
        with self.assertRaises(TranslationError):
            cli.ask('x">', "</utterance>", "en", 1)
        frame = json.loads(cli.requests.get_nowait())
        self.assertEqual(
            frame["message"]["content"],
            '<utterance speaker="x&quot;&gt;" target="ja">&lt;/utterance&gt;</utterance>',
        )

    def test_removes_key_and_endpoint_overrides_from_claude_environment(self):
        names = ("ANTHROPIC_API_KEY", "ANTHROPIC_BASE_URL", "CLAUDECODE", "DISCORD_BOT_TOKEN",
                 "OPENAI_API_KEY", "CODEX_API_KEY", "AZURE_OPENAI_API_KEY")
        with patch.dict(os.environ, dict.fromkeys(names, "test")):
            env = claude_environment()
        self.assertTrue(set(names).isdisjoint(env))
        self.assertEqual(env["MAX_THINKING_TOKENS"], "0")
