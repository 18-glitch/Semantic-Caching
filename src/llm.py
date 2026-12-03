import os
import time

from openai import (
    OpenAI,
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    RateLimitError,
)

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_URL = "https://api.groq.com/openai/v1"
LARGE_MODEL = "openai/gpt-oss-120b"
SMALL_MODEL = "openai/gpt-oss-20b"

# both models reason before answering; "low" keeps that thinking short
REASONING_EFFORT = "low"

# USD per 1M tokens (input, output): Groq's paid-tier list prices when this
# was written. The free tier costs nothing, but we report cost as if paid so
# that savings are measurable. Check Groq's pricing page, then keep these fixed.
PRICE_PER_MILLION = {
    LARGE_MODEL: (0.15, 0.60),
    SMALL_MODEL: (0.075, 0.30),
}

REQUEST_TIMEOUT = 60
MAX_RETRIES = 6
MIN_INTERVAL = 2.0  # seconds between calls (free tier: 30 requests per minute)
MAX_WAIT = 60       # never sleep longer than this between retries

_client = None
_last_call = 0.0


def _get_client():
    global _client
    if _client is None:
        key = os.environ.get("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set (put it in .env)")
        _client = OpenAI(
            base_url=BASE_URL,
            api_key=key,
            timeout=REQUEST_TIMEOUT,
            max_retries=0,  # we handle retries ourselves
        )
    return _client


def estimate_cost(model, input_tokens, output_tokens):
    price_in, price_out = PRICE_PER_MILLION.get(model, (0.0, 0.0))
    return (input_tokens * price_in + output_tokens * price_out) / 1_000_000


def _retry_wait(error, attempt):
    # on a 429, Groq says how long to wait in the retry-after header
    try:
        header = error.response.headers.get("retry-after")
        if header:
            return min(float(header) + 0.5, MAX_WAIT)
    except Exception:
        pass
    return min(2 ** attempt, MAX_WAIT)

def _client_for(api_key=None):
    if api_key:
        # a visitor's own key: a fresh client for this call only, never stored
        return OpenAI(
            base_url=BASE_URL,
            api_key=api_key,
            timeout=REQUEST_TIMEOUT,
            max_retries=0,
        )
    return _get_client()


def generate(prompt, model=LARGE_MODEL, system=None, max_tokens=1024, temperature=0.0,
             api_key=None, throttle=True, max_retries=None):
    """Never raises for API problems; check result["error"].

    api_key:     a visitor's own key, used for this call only (never stored or logged)
    throttle:    set False when every caller has their own key and rate limit
    max_retries: retries for rate-limit and server errors (default MAX_RETRIES)
    """
    global _last_call
    limit = MAX_RETRIES if max_retries is None else max_retries

    result = {
        "text": "",
        "model": model,
        "input_tokens": 0,
        "output_tokens": 0,
        "cost_usd": 0.0,
        "latency_ms": 0.0,  # time of the successful request only
        "retries": 0,
        "error": None,
    }

    if not isinstance(prompt, str) or not prompt.strip():
        result["error"] = "empty prompt"
        return result

    try:
        client = _client_for(api_key)
    except RuntimeError as e:
        result["error"] = str(e)
        return result

    messages = []
    if system:
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": prompt})

    for attempt in range(limit + 1):
        if throttle:
            wait = MIN_INTERVAL - (time.monotonic() - _last_call)
            if wait > 0:
                time.sleep(wait)
            _last_call = time.monotonic()

        start = time.perf_counter()
        exc = None
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                extra_body={"reasoning_effort": REASONING_EFFORT},
            )
        except (RateLimitError, APITimeoutError, APIConnectionError) as e:
            exc = e
            retryable, error = True, f"{type(e).__name__}: {e}"
        except APIStatusError as e:
            exc = e
            if e.status_code in (401, 403):
                # never echo the provider's message: it can contain part of the key
                retryable, error = False, f"HTTP {e.status_code}: the API key was rejected"
            else:
                retryable = e.status_code >= 500
                error = f"HTTP {e.status_code}: {e}"
        except Exception as e:
            exc = e
            retryable, error = False, f"{type(e).__name__}: {e}"
        else:
            latency_ms = (time.perf_counter() - start) * 1000
            choices = response.choices or []
            text = (choices[0].message.content or "") if choices else ""

            usage = response.usage
            input_tokens = getattr(usage, "prompt_tokens", None)
            output_tokens = getattr(usage, "completion_tokens", None)
            if input_tokens is None:
                input_tokens = max(1, len(prompt) // 4)
            if output_tokens is None:
                output_tokens = max(1, len(text) // 4)

            result.update(
                text=text,
                input_tokens=int(input_tokens),
                output_tokens=int(output_tokens),
                cost_usd=estimate_cost(model, int(input_tokens), int(output_tokens)),
                latency_ms=latency_ms,
                error=None,
            )
            if not text.strip():
                result["error"] = "empty answer (token limit reached while thinking?)"
            return result

        result["error"] = error
        if not retryable or attempt == limit:
            return result
        result["retries"] += 1
        time.sleep(_retry_wait(exc, attempt))

    return result
