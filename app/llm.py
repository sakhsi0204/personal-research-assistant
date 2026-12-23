"""Gemini client: one place for API calls, retries and error messages.

Everything else asks this module for text and gets a GenerationResult
or an LLMError with a message that says what to do.
"""

import time
from dataclasses import dataclass

from app import config

# HTTP status codes worth retrying: rate limit, server errors, overloaded
RETRYABLE_STATUS = {429, 500, 502, 503, 504}

# A response that stopped for these reasons has no usable answer
BLOCKED_REASONS = {"SAFETY", "RECITATION", "BLOCKLIST", "PROHIBITED_CONTENT", "SPII", "LANGUAGE", "OTHER"}

_llm = None


class LLMError(Exception):
    """A Gemini call failed; the message says why and what to do."""


@dataclass
class GenerationResult:
    text: str
    model: str
    input_tokens: int
    output_tokens: int
    seconds: float
    finish_reason: str          # "STOP" normally, "MAX_TOKENS" if cut off

    @property
    def truncated(self):
        return self.finish_reason == "MAX_TOKENS"


class GeminiClient:

    def __init__(self, api_key=None, model=None, client=None,
                 max_retries=3, retry_wait=2.0, sleep=time.sleep):
        self.api_key = config.GEMINI_API_KEY if api_key is None else api_key
        self.model = model or config.GEMINI_MODEL
        self._client = client
        self.max_retries = max_retries
        self.retry_wait = retry_wait
        self._sleep = sleep

    @property
    def client(self):
        if self._client is None:
            if not self.api_key or self.api_key == "your-key-here":
                raise LLMError(
                    "GEMINI_API_KEY is not set. Get a key at https://aistudio.google.com/ "
                    "and add it to the .env file."
                )
            from google import genai
            from google.genai import types
            if config.GEMINI_TIMEOUT <= 0:
                raise LLMError("GEMINI_TIMEOUT must be a positive number of seconds.")
            self._client = genai.Client(
                api_key=self.api_key,
                http_options=types.HttpOptions(timeout=int(config.GEMINI_TIMEOUT * 1000)))  # in ms
        return self._client

    def _config(self, system, temperature, max_output_tokens, thinking_level="",
                response_schema=None):
        from google.genai import types
        thinking = None
        if thinking_level:
            thinking = types.ThinkingConfig(thinking_level=thinking_level)
        return types.GenerateContentConfig(
            system_instruction=system,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            thinking_config=thinking,
            response_mime_type="application/json" if response_schema is not None else None,
            response_schema=response_schema,
        )

    def generate(self, prompt, system=None, temperature=0.2, max_output_tokens=2048,
                 thinking_level=None, response_schema=None):
        """Send a prompt and return a GenerationResult.

        thinking_level ("minimal", "low", "medium", "high") lets the model
        reason before answering; None uses GEMINI_THINKING_LEVEL, "" the
        model's default. A model that doesn't accept thinking levels is
        asked again without one.

        response_schema (a pydantic model or JSON schema) makes Gemini reply
        with JSON in that shape (structured output); the text is the JSON.

        Retries rate limits, server errors and network failures (waiting
        longer each time); raises LLMError for everything else, or once
        retries run out.
        """
        if not prompt or not prompt.strip():
            raise ValueError("prompt must not be empty")
        if not self.model:
            raise LLMError("GEMINI_MODEL is not set. Add it to .env "
                           "(see `python -m app.main models` for the names you can use).")

        if thinking_level is None:
            thinking_level = config.GEMINI_THINKING_LEVEL
        request_config = self._config(system, temperature, max_output_tokens, thinking_level,
                                      response_schema)
        attempt = 0
        while True:
            started = time.monotonic()
            try:
                response = self.client.models.generate_content(
                    model=self.model, contents=prompt, config=request_config)
                break
            except LLMError:
                raise
            except Exception as error:     # SDK errors carry .code; network errors don't
                if (thinking_level and getattr(error, "code", None) == 400
                        and "thinking" in str(error).lower()):
                    thinking_level = ""        # e.g. an older model: retry without it, once
                    request_config = self._config(system, temperature, max_output_tokens,
                                                  response_schema=response_schema)
                    continue
                retryable, message = _describe(error, self.model)
                if not retryable or attempt >= self.max_retries:
                    raise LLMError(message) from error
                self._sleep(self.retry_wait * (2 ** attempt))
                attempt += 1

        return _to_result(response, self.model, time.monotonic() - started)

    def list_models(self):
        """Names of models this key can use for text generation."""
        try:
            models = list(self.client.models.list())
        except LLMError:
            raise
        except Exception as error:
            raise LLMError(_describe(error, self.model)[1]) from error
        return sorted(
            model.name.removeprefix("models/")
            for model in models
            if "generateContent" in (model.supported_actions or [])
        )


def _describe(error, model):
    """Return (retryable, message) for an exception from the SDK."""
    code = getattr(error, "code", None)
    detail = getattr(error, "message", None) or str(error)

    if code is None:                       # no HTTP status: connection problem
        return True, f"Could not reach Gemini (network problem): {detail}"
    if code in (401, 403):
        return False, f"Gemini rejected the API key ({code}). Check GEMINI_API_KEY in .env. {detail}"
    if code == 404:
        return False, (f"Gemini model {model!r} was not found or is no longer available. "
                       "Run `python -m app.main models` and set GEMINI_MODEL in .env.")
    if code == 429:
        return True, f"Gemini rate limit reached; try again in a minute. {detail}"
    if code in RETRYABLE_STATUS:
        return True, f"Gemini server error ({code}); try again shortly. {detail}"
    return False, f"Gemini request failed ({code}): {detail}"


def _finish_reason(response):
    candidates = getattr(response, "candidates", None) or []
    if not candidates or candidates[0].finish_reason is None:
        return "UNKNOWN"
    reason = candidates[0].finish_reason
    return getattr(reason, "name", str(reason))


def _to_result(response, model, seconds):
    reason = _finish_reason(response)

    feedback = getattr(response, "prompt_feedback", None)
    if feedback is not None and getattr(feedback, "block_reason", None):
        raise LLMError(f"Gemini blocked the prompt ({feedback.block_reason}).")
    if reason in BLOCKED_REASONS:
        raise LLMError(f"Gemini stopped without an answer (reason: {reason}).")

    text = (response.text or "").strip()
    if not text:
        raise LLMError(f"Gemini returned an empty answer (reason: {reason}).")

    usage = getattr(response, "usage_metadata", None)
    return GenerationResult(
        text=text,
        model=model,
        input_tokens=getattr(usage, "prompt_token_count", None) or 0,
        output_tokens=getattr(usage, "candidates_token_count", None) or 0,
        seconds=seconds,
        finish_reason=reason,
    )


def get_llm():
    """The shared GeminiClient, rebuilt if the model or key setting changes."""
    global _llm
    if _llm is None or _llm.model != config.GEMINI_MODEL or _llm.api_key != config.GEMINI_API_KEY:
        _llm = GeminiClient()
    return _llm
