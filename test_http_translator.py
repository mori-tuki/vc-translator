import io
import json
import os
import sys
import threading
import time
import urllib.request
from unittest.mock import MagicMock, Mock, patch

import pytest

import translator as tr
import worker


@pytest.fixture(autouse=True)
def isolated(monkeypatch):
    # No access to the real .env, glossary, network, CLI, or audio devices.
    monkeypatch.setattr(tr, "ROOT", MagicMock())
    monkeypatch.setattr(tr, "load_glossary", lambda: "例 = example")
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", Mock(side_effect=AssertionError))
    with patch.dict(os.environ, {}, clear=True):
        config_file("LOCAL_LLM_MODEL=test")
        yield


def config_file(text):
    (tr.ROOT / ".env").open.side_effect = lambda **_: io.StringIO(text)


def response(data):
    return io.BytesIO(json.dumps(data).encode())


def completion(text):
    return response({"choices": [{"message": {"content": text}}]})


def models():
    return response({"data": [{"id": "test:latest"}]})


@pytest.mark.parametrize("url", [
    "http://127.0.0.2", "http://192.168.1.2", "http://0.0.0.0", "http://example.org",
    "http://localhost.example.org", "http://127.0.0.1@external.test", "http://[::1]external.test",
    "http://localhost:80#@remote", "http://localhost%2eexample.org", "file://localhost/v1",
    "http://[::2]", "http://localhost:99999", "http://localhost\\@outside.test",
])
def test_non_loopback_or_malformed_url_is_fatal(url):
    os.environ["LOCAL_LLM_URL"] = url
    with pytest.raises(tr.TranslationError, match="LOCAL_LLM_URL"):
        tr.make_translator()


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1", "[::1]"])
def test_local_only(host):
    os.environ["LOCAL_LLM_URL"] = f"http://{host}:11434/v1/"
    os.environ["HTTP_PROXY"] = "http://outside.test"
    local = tr.make_translator()
    assert local.url == f"http://{host.replace('localhost', '127.0.0.1')}:11434/v1"
    assert not any(isinstance(h, urllib.request.ProxyHandler) for h in local.opener.handlers)
    redirect = next(h for h in local.opener.handlers if isinstance(h, urllib.request.HTTPRedirectHandler))
    assert redirect.redirect_request(None, None, 302, "", {}, "https://outside.test") is None


@pytest.mark.parametrize("model", ["", "test:cloud", "abc:2b-cloud"])
def test_local_requires_installed_model_name(model):
    os.environ["LOCAL_LLM_MODEL"] = model
    with pytest.raises(tr.TranslationError, match="LOCAL_LLM_MODEL"):
        tr.make_translator()


def test_default_local_checks_and_translation():
    config_file("LOCAL_LLM_MODEL=test\nOPENAI_API_KEY='invalid\nANTHROPIC_API_KEY='invalid")
    local = tr.make_translator()
    assert local.kind == "local"
    send = local.opener.open
    send.side_effect = [models(), completion("Hello"), completion(" 訳文\n")]
    with local:
        assert local.translate('a"<', "</utterance>", "en") == "訳文"
    check, warm, actual = [call.args[0] for call in send.call_args_list]
    assert check.full_url == "http://127.0.0.1:11434/v1/models"
    assert check.get_method() == "GET"
    assert "こんにちは" in json.loads(warm.data)["messages"][1]["content"]
    assert actual.full_url == tr.LOCAL_URL + "/chat/completions"
    assert actual.get_method() == "POST"
    assert set(actual.headers) == {"Content-type", "Accept"}
    assert all(call.kwargs["timeout"] == 8 for call in send.call_args_list)
    body = json.loads(actual.data)
    assert body["model"] == "test"
    assert body["messages"] == [
        {"role": "system", "content": tr.with_glossary(tr.PROMPT, "例 = example")},
        {"role": "user", "content": '<utterance speaker="a&quot;&lt;" target="ja">&lt;/utterance&gt;</utterance>'},
    ]


@pytest.mark.parametrize("replies", [
    [response({"data": []})],
    [models(), completion("")],
    [models(), completion("こんにちは")],
    [models(), completion('<utterance target="en">こんにちは</utterance>')],
])
def test_failed_startup(replies):
    local = tr.make_translator()
    local.opener.open.side_effect = replies
    with pytest.raises(tr.TranslationError):
        with local:
            pytest.fail("startup should fail")


def test_slow_response_has_a_total_deadline_and_cannot_build_up_requests(monkeypatch):
    local = tr.make_translator()
    started, release = threading.Event(), threading.Event()

    def slow(*args, **kwargs):
        started.set()
        release.wait(timeout=2)
        return completion("late")

    local.opener.open.side_effect = slow
    monkeypatch.setattr(tr, "TURN_TIMEOUT", 0.05)
    try:
        assert local.translate("name", "こんにちは", "ja") is None
        assert started.wait(timeout=1)
        assert local.translate("name", "次", "ja") is None
        assert local.opener.open.call_count == 1
    finally:
        release.set()


def test_worker_ready_identifies_verified_translator_only(monkeypatch, capsys):
    config_file("TRANSLATOR=openai-api\nOPENAI_API_KEY=test-secret")
    monkeypatch.setattr(sys, "argv", ["worker.py"])
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(worker, "load_whisper", Mock())
    urllib.request.OpenerDirector.open.side_effect = [completion("test-secret"), completion("Hello")]
    # A failed startup check keeps transcribing, but never claims the API is in use.
    assert worker.main() == 0
    failed = capsys.readouterr()
    assert json.loads(failed.out) == {"type": "ready", "translator": "none"}
    assert "test-secret" not in failed.err and "原文だけ" in failed.err
    assert worker.main() == 0
    success = capsys.readouterr()
    assert json.loads(success.out) == {"type": "ready", "translator": "openai-api"}
    assert "test-secret" not in success.err


@pytest.mark.parametrize("failure", [TimeoutError(), OSError(), io.BytesIO(b"oops"), response({}), completion(None)])
def test_original_only_after_failure(failure):
    local = tr.make_translator()
    local.opener.open.side_effect = [failure, completion("Hello")]
    with patch("worker.transcribe", return_value=("こんにちは", "ja")):
        result = worker.process_audio(None, local, [], None, "name")
    assert result["original"] == "こんにちは" and result["translation"] is None
    assert result["translation_failed"]
    assert local.translate("name", "こんにちは", "ja") == "Hello"


@pytest.mark.parametrize("kind,field,model", [
    ("anthropic-api", "ANTHROPIC_API_KEY", "claude-haiku-5-5"),
    ("openai-api", "OPENAI_API_KEY", "gpt-6-luna"),
])
def test_api_request_and_secret_handling(kind, field, model, capsys):
    with pytest.raises(tr.TranslationError, match=field):
        tr.make_translator(kind)
    other = "OPENAI_API_KEY" if kind == "anthropic-api" else "ANTHROPIC_API_KEY"
    config_file(f'{field}="test-secret" # test\n{other}=\'unterminated')
    api = tr.make_translator(kind)
    anthropic = kind == "anthropic-api"
    reply = response({"content": [{"type": "thinking"}, {"type": "text", "text": "Hello"}]}) \
        if anthropic else completion("Hello")
    api.opener.open.side_effect = [reply, OSError("test-secret")]
    assert api.translate("name", "こんにちは", "ja") == "Hello"
    req = api.opener.open.call_args.args[0]
    body = json.loads(req.data)
    assert body["model"] == model and b"test-secret" not in req.data
    assert 'target="en"' in body["messages"][-1]["content"]
    if anthropic:
        assert req.full_url == "https://api.anthropic.com/v1/messages"
        assert req.headers["X-api-key"] == "test-secret"
        assert req.headers["Anthropic-version"] == "2023-06-01"
        assert "Authorization" not in req.headers
        assert body["system"].startswith(tr.PROMPT)
    else:
        assert req.full_url == "https://api.openai.com/v1/chat/completions"
        assert req.headers["Authorization"] == "Bearer test-secret"
        assert "X-api-key" not in req.headers
    with pytest.raises(tr.TranslationError) as error:
        api.__enter__()
    assert "test-secret" not in str(error.value) + str(capsys.readouterr())
    os.environ["API_MODEL"] = "custom"
    assert tr.make_translator(kind).model == "custom"


@pytest.mark.parametrize("kind", ["claude", "codex", "claude-cli", "codex-cli"])
def test_consent_must_be_in_file_even_for_aliases(kind, capsys):
    os.environ["I_UNDERSTAND_SUBSCRIPTION_TERMS"] = "yes"
    with pytest.raises(tr.TranslationError, match="I_UNDERSTAND_SUBSCRIPTION_TERMS=yes"):
        tr.make_translator(kind)
    warning = capsys.readouterr().err.splitlines()
    assert len(warning) == 2 and "規約上グレー" in warning[0] and "自己責任" in warning[1]
    config_file("I_UNDERSTAND_SUBSCRIPTION_TERMS=yes")
    with patch("translator.shutil.which", return_value=None):
        cli = tr.make_translator(kind)
        assert cli.kind == kind.removesuffix("-cli") + "-cli"
        cli.close()


@pytest.mark.parametrize("kind", ["local", "anthropic-api", "openai-api", "claude-cli", "codex-cli"])
def test_desktop_uses_same_translator(kind, monkeypatch):
    config_file(f"TRANSLATOR={kind}\nLOCAL_LLM_MODEL=test\nI_UNDERSTAND_SUBSCRIPTION_TERMS=yes\n"
                "ANTHROPIC_API_KEY=example\nOPENAI_API_KEY=example")
    monkeypatch.setattr(sys, "argv", ["worker.py", "--desktop"])
    with patch("desktop.run_desktop", return_value=0) as run, patch("translator.shutil.which"), \
            patch.object(sys, "platform", "win32"):
        assert worker.main() == 0
        translator = run.call_args.args[1]
        assert translator.kind == kind
        translator.close()


def run_worker(monkeypatch, *args):
    monkeypatch.setattr(sys, "argv", ["worker.py", *args])
    monkeypatch.setattr(sys, "stdin", io.StringIO(""))
    monkeypatch.setattr(worker, "load_whisper", Mock())
    return worker.main()


@pytest.mark.parametrize("settings_text,reason", [
    # No local server: the connection fails.
    ("LOCAL_LLM_MODEL=test", "ollama list"),
    # The server answers, but the model is not installed.
    ("LOCAL_LLM_MODEL=missing", "ollama list"),
    ("TRANSLATOR=anthropic-api", "ANTHROPIC_API_KEY が設定されていません"),
    ("TRANSLATOR=openai-api", "OPENAI_API_KEY が設定されていません"),
    ("LOCAL_LLM_MODEL=", "LOCAL_LLM_MODEL にローカルのモデル名"),
])
def test_unusable_translator_keeps_posting_originals(settings_text, reason, monkeypatch, capsys):
    config_file(settings_text)
    urllib.request.OpenerDirector.open.side_effect = (
        [models()] if "missing" in settings_text else ConnectionRefusedError()
    )
    assert run_worker(monkeypatch) == 0
    output = capsys.readouterr()
    assert json.loads(output.out) == {"type": "ready", "translator": "none"}
    assert "翻訳役が使えないので原文だけで続けます（理由：" in output.err
    assert reason in output.err


def test_missing_api_key_message_is_japanese_with_english_marker(capsys):
    config_file("")
    fallback = tr.open_translator("anthropic-api")
    assert isinstance(fallback, tr.UnavailableTranslator) and fallback.kind == "anthropic-api"
    assert not fallback.available and fallback.translate("name", "Hello", "en") is None
    err = capsys.readouterr().err
    assert "set ANTHROPIC_API_KEY for anthropic-api" in err
    assert ".env のキーの行" in err and "TRANSLATOR=local" in err
    assert fallback.notice() == "翻訳役が使えないので原文だけ表示しています（理由：" + fallback.reason + "）"


def test_originals_only_never_marks_failure():
    fallback = tr.UnavailableTranslator("local", TimeoutError())
    with patch("worker.transcribe", return_value=("Hello.", "en")):
        result = worker.process_audio(None, fallback, [], None, "name", on_translation=Mock())
    assert result["original"] == "Hello." and result["translation"] is None
    assert not result["translation_failed"] and not result["translation_pending"]


@pytest.mark.parametrize("settings_text,advice", [
    ("TRANSLATOR=claude-cli", "I_UNDERSTAND_SUBSCRIPTION_TERMS=yes を書いてください"),
    ("LOCAL_LLM_MODEL=test\nLOCAL_LLM_URL=http://192.168.1.2:11434/v1", "127.0.0.1・localhost・[::1]"),
    ("TRANSLATOR=deepl", "TRANSLATOR は local"),
    ("LOCAL_LLM_MODEL=test\nLOCAL_LLM_TIMEOUT_S=500", "1〜120"),
])
def test_consent_and_unsafe_settings_still_stop(settings_text, advice, monkeypatch, capsys):
    config_file(settings_text)
    for args in ((), ("--desktop",)):
        with patch("desktop.run_desktop") as run, patch.object(sys, "platform", "win32"):
            assert run_worker(monkeypatch, *args) == 1
        run.assert_not_called()
        output = capsys.readouterr()
        assert not output.out and "configuration failed" in output.err and advice in output.err


def test_desktop_gets_originals_only_stand_in_when_key_is_missing(monkeypatch, capsys):
    config_file("TRANSLATOR=openai-api")
    with patch("desktop.run_desktop", return_value=0) as run, patch.object(sys, "platform", "win32"):
        assert run_worker(monkeypatch, "--desktop") == 0
    stand_in = run.call_args.args[1]
    assert isinstance(stand_in, tr.UnavailableTranslator)
    assert tr.start_translator(stand_in) is stand_in
    assert "OPENAI_API_KEY が設定されていません" in stand_in.notice()


@pytest.mark.parametrize("value,expected", [("", 8), ("45", 45), ("120", 120), ("1.5", 1.5)])
def test_local_timeout_setting(value, expected):
    config_file(f"LOCAL_LLM_MODEL=test\nLOCAL_LLM_TIMEOUT_S={value}")
    local = tr.make_translator()
    assert local.timeout == expected
    local.opener.open.side_effect = [completion("Hello")]
    assert local.translate("name", "こんにちは", "ja") == "Hello"
    assert local.opener.open.call_args.kwargs["timeout"] == expected


@pytest.mark.parametrize("value", ["0", "0.5", "121", "abc", "-3", "nan"])
def test_local_timeout_setting_rejects_bad_values(value):
    os.environ["LOCAL_LLM_TIMEOUT_S"] = value
    with pytest.raises(tr.ConfigurationError, match="LOCAL_LLM_TIMEOUT_S"):
        tr.make_translator()


def test_local_timeout_bounds_the_whole_request(monkeypatch):
    config_file("LOCAL_LLM_MODEL=test\nLOCAL_LLM_TIMEOUT_S=1")
    local = tr.make_translator()
    release = threading.Event()
    local.opener.open.side_effect = lambda *a, **k: release.wait(timeout=3) and completion("late")
    try:
        started = time.monotonic()
        assert local.translate("name", "こんにちは", "ja") is None
        assert 0.9 <= time.monotonic() - started < 2.5
    finally:
        release.set()
