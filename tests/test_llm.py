from types import SimpleNamespace

import httpx
import pytest
from google.genai import errors, types

from app import config, llm
from app.llm import GeminiClient, LLMError, get_llm
from app.main import main


def api_error(code, message="boom"):
    cls = errors.ClientError if code < 500 else errors.ServerError
    return cls(code, {"error": {"code": code, "message": message, "status": "X"}})


def response(text="An answer [p.4].", reason=types.FinishReason.STOP, block=None,
             tokens_in=10, tokens_out=5):
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=reason)],
        usage_metadata=SimpleNamespace(prompt_token_count=tokens_in, candidates_token_count=tokens_out),
        prompt_feedback=SimpleNamespace(block_reason=block) if block else None,
    )


class FakeModels:
    def __init__(self, outcomes, listed=()):
        self.outcomes = list(outcomes)   # responses or exceptions, used in order
        self.listed = list(listed)
        self.calls = []

    def generate_content(self, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    def list(self):
        return iter(self.listed)


def make_client(*outcomes, listed=()):
    fake = SimpleNamespace(models=FakeModels(outcomes, listed))
    waits = []
    client = GeminiClient(api_key="k", model="m", client=fake, sleep=waits.append)
    return client, fake.models, waits


# ---------- successful calls ----------

def test_generate_returns_text_and_usage():
    client, models, _ = make_client(response("  The rate was 0.1 [p.8].  ", tokens_in=40, tokens_out=9))
    result = client.generate("What dropout rate?")
    assert result.text == "The rate was 0.1 [p.8]."
    assert (result.model, result.input_tokens, result.output_tokens) == ("m", 40, 9)
    assert result.finish_reason == "STOP" and not result.truncated
    assert result.seconds >= 0


def test_generate_sends_prompt_system_and_settings():
    client, models, _ = make_client(response())
    client.generate("question", system="Only use the passages.", temperature=0.0, max_output_tokens=100)
    call = models.calls[0]
    assert call["model"] == "m" and call["contents"] == "question"
    assert call["config"].system_instruction == "Only use the passages."
    assert call["config"].temperature == 0.0
    assert call["config"].max_output_tokens == 100


def test_thinking_level_setting(monkeypatch):
    client, models, _ = make_client(response(), response())
    client.generate("q")
    assert models.calls[0]["config"].thinking_config is None      # default: model decides
    monkeypatch.setattr(config, "GEMINI_THINKING_LEVEL", "low")
    client.generate("q")
    assert models.calls[1]["config"].thinking_config.thinking_level.name == "LOW"


def test_answer_cut_off_by_length_is_flagged():
    client, _, _ = make_client(response(reason=types.FinishReason.MAX_TOKENS))
    assert client.generate("q").truncated


# ---------- retries ----------

@pytest.mark.parametrize("error", [api_error(429), api_error(500), api_error(503),
                                   httpx.ConnectError("no network")])
def test_temporary_failures_are_retried(error):
    client, models, waits = make_client(error, error, response("finally"))
    assert client.generate("q").text == "finally"
    assert len(models.calls) == 3
    assert waits == [2.0, 4.0]          # waits double each time


def test_gives_up_after_max_retries():
    client, models, waits = make_client(*[api_error(429)] * 4)
    with pytest.raises(LLMError, match="rate limit"):
        client.generate("q")
    assert len(models.calls) == 4       # first try + 3 retries
    assert waits == [2.0, 4.0, 8.0]


@pytest.mark.parametrize("code, match", [(400, "failed \\(400\\)"), (401, "API key"),
                                         (403, "API key"), (404, "not found")])
def test_permanent_failures_are_not_retried(code, match):
    client, models, waits = make_client(api_error(code))
    with pytest.raises(LLMError, match=match):
        client.generate("q")
    assert len(models.calls) == 1 and waits == []


def test_retired_model_message_says_how_to_fix():
    client, _, _ = make_client(api_error(404))
    with pytest.raises(LLMError, match="app.main models"):
        client.generate("q")


# ---------- responses without a usable answer ----------

def test_blocked_prompt_raises():
    client, _, _ = make_client(response(block="SAFETY"))
    with pytest.raises(LLMError, match="blocked"):
        client.generate("q")


@pytest.mark.parametrize("reason", [types.FinishReason.SAFETY, types.FinishReason.RECITATION])
def test_stopped_without_answer_raises(reason):
    client, _, _ = make_client(response(reason=reason))
    with pytest.raises(LLMError, match=reason.name):
        client.generate("q")


@pytest.mark.parametrize("text", ["", "   ", None])
def test_empty_answer_raises(text):
    client, _, _ = make_client(response(text=text))
    with pytest.raises(LLMError, match="empty"):
        client.generate("q")


# ---------- setup problems ----------

@pytest.mark.parametrize("key", ["", "your-key-here"])
def test_missing_key_explains_what_to_do(key):
    with pytest.raises(LLMError, match="GEMINI_API_KEY is not set"):
        GeminiClient(api_key=key, model="m").generate("q")


def test_client_gets_the_request_timeout_in_ms(monkeypatch):
    seen = {}

    class FakeGenaiClient:
        def __init__(self, api_key, http_options):
            seen.update(api_key=api_key, timeout=http_options.timeout)

    monkeypatch.setattr("google.genai.Client", FakeGenaiClient)
    monkeypatch.setattr(config, "GEMINI_TIMEOUT", 45.5)
    GeminiClient(api_key="k", model="m").client
    assert seen == {"api_key": "k", "timeout": 45500}


@pytest.mark.parametrize("seconds", [0, -3])
def test_bad_timeout_is_rejected(monkeypatch, seconds):
    monkeypatch.setattr(config, "GEMINI_TIMEOUT", seconds)
    with pytest.raises(LLMError, match="GEMINI_TIMEOUT"):
        GeminiClient(api_key="k", model="m").client


def test_timed_out_request_is_retried():
    client, models, waits = make_client(httpx.ReadTimeout("timed out"), response("ok"))
    assert client.generate("q").text == "ok"
    assert len(models.calls) == 2 and len(waits) == 1


def test_empty_prompt_is_rejected():
    client, models, _ = make_client()
    with pytest.raises(ValueError):
        client.generate("  ")
    assert models.calls == []


def test_missing_model_name():
    client, _, _ = make_client()
    client.model = ""
    with pytest.raises(LLMError, match="GEMINI_MODEL is not set"):
        client.generate("q")


def test_default_model_when_env_is_empty(monkeypatch):
    import importlib
    monkeypatch.setenv("GEMINI_MODEL", "")
    try:
        assert importlib.reload(config).GEMINI_MODEL == "gemini-3.5-flash-lite"
    finally:
        monkeypatch.undo()
        importlib.reload(config)


def test_get_llm_follows_settings(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_MODEL", "model-a")
    first = get_llm()
    assert get_llm() is first and first.model == "model-a"
    monkeypatch.setattr(config, "GEMINI_MODEL", "model-b")
    assert get_llm().model == "model-b"


# ---------- listing models ----------

def model_info(name, actions):
    return SimpleNamespace(name=f"models/{name}", supported_actions=actions)


def test_list_models_keeps_text_models_only():
    client, _, _ = make_client(listed=[
        model_info("z-flash", ["generateContent", "countTokens"]),
        model_info("embedder", ["embedContent"]),
        model_info("a-pro", ["generateContent"]),
        model_info("odd", None),
    ])
    assert client.list_models() == ["a-pro", "z-flash"]


# ---------- the `models` command ----------

@pytest.fixture
def cli_client(monkeypatch):
    def install(*outcomes, listed=()):
        client, models, _ = make_client(*outcomes, listed=listed)
        client.model = config.GEMINI_MODEL
        monkeypatch.setattr(llm, "get_llm", lambda: client)
        monkeypatch.setattr("app.main.get_llm", lambda: client)
        return models
    return install


def test_models_command_marks_the_configured_model(cli_client, capsys):
    cli_client(listed=[model_info("test-model", ["generateContent"]),
                       model_info("other", ["generateContent"])])
    assert main(["models"]) == 0
    out = capsys.readouterr().out
    assert "test-model  ← GEMINI_MODEL" in out and "other" in out


def test_models_command_warns_if_configured_model_missing(cli_client, capsys):
    cli_client(listed=[model_info("other", ["generateContent"])])
    assert main(["models"]) == 1
    assert "not in this list" in capsys.readouterr().err


def test_models_check(cli_client, capsys):
    cli_client(response("OK"))
    assert main(["models", "--check"]) == 0
    assert "✓ test-model answered" in capsys.readouterr().out


def test_models_check_reports_errors(cli_client, capsys):
    cli_client(api_error(404))
    assert main(["models", "--check"]) == 1
    assert "not found" in capsys.readouterr().err


def test_models_command_without_key(capsys):
    assert main(["models"]) == 1          # the test fixture blanks the key
    assert "GEMINI_API_KEY is not set" in capsys.readouterr().err


# ---------- per-call thinking level ----------

def test_thinking_level_per_call_overrides_the_global_setting(monkeypatch):
    monkeypatch.setattr(config, "GEMINI_THINKING_LEVEL", "high")
    client, models, _ = make_client(response(), response(), response())
    client.generate("q", thinking_level="low")
    client.generate("q")                       # None -> global setting
    client.generate("q", thinking_level="")    # "" -> model default, no thinking config
    levels = [c["config"].thinking_config for c in models.calls]
    assert str(levels[0].thinking_level).lower().endswith("low")
    assert str(levels[1].thinking_level).lower().endswith("high")
    assert levels[2] is None


def test_model_without_thinking_levels_is_asked_again_without_one():
    client, models, waits = make_client(
        api_error(400, "Thinking level is not supported for this model."), response("ok"))
    assert client.generate("q", thinking_level="low").text == "ok"
    assert models.calls[0]["config"].thinking_config is not None
    assert models.calls[1]["config"].thinking_config is None
    assert waits == []                         # not a retry with a wait


def test_other_400_errors_are_not_retried_without_thinking():
    client, models, _ = make_client(api_error(400, "Invalid argument: contents"))
    with pytest.raises(LLMError):
        client.generate("q", thinking_level="low")
    assert len(models.calls) == 1


def test_thinking_fallback_happens_only_once():
    client, models, _ = make_client(api_error(400, "thinking not supported"),
                                    api_error(400, "thinking not supported"))
    with pytest.raises(LLMError):
        client.generate("q", thinking_level="low")
    assert len(models.calls) == 2


# ---------- structured output ----------

def test_response_schema_requests_json():
    from app.summarizer import PaperSummary
    client, models, _ = make_client(response('{"a": 1}'), response("plain"))
    client.generate("q", response_schema=PaperSummary)
    client.generate("q")
    with_schema, without = (c["config"] for c in models.calls)
    assert with_schema.response_mime_type == "application/json"
    assert with_schema.response_schema is not None
    assert without.response_mime_type is None and without.response_schema is None


def test_schema_kept_when_retrying_without_thinking():
    from app.summarizer import PaperSummary
    client, models, _ = make_client(api_error(400, "thinking not supported"), response("{}"))
    client.generate("q", thinking_level="low", response_schema=PaperSummary)
    assert models.calls[1]["config"].response_mime_type == "application/json"
