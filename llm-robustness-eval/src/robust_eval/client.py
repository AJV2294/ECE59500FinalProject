"""Minimal client for Purdue GenAI Studio's OpenAI-compatible chat endpoint.

Uses plain `requests` instead of the OpenAI SDK because RCAC documents that the
API can return a JSON `null` body instead of an HTTP error, which the SDK does
not handle gracefully. Rate limit is 20 requests/min per user (shared across
everything using your key), so calls are paced sequentially.
"""
from __future__ import annotations

import hashlib
import os
import random
import time

import requests

DEFAULT_BASE = "https://genai.rcac.purdue.edu/api"


class APIError(RuntimeError):
    pass


class GenAIClient:
    def __init__(self, api_key: str | None = None, base_url: str | None = None,
                 requests_per_minute: float = 18, max_retries: int = 6, timeout: float = 300):
        self.api_key = api_key or os.environ.get("GENAI_API_KEY")
        if not self.api_key:
            raise APIError("GENAI_API_KEY is not set (put it in .env; never commit it)")
        self.base = (base_url or os.environ.get("GENAI_BASE_URL") or DEFAULT_BASE).rstrip("/")
        self.min_interval = 60.0 / requests_per_minute
        self.max_retries = max_retries
        self.timeout = timeout
        self._last = 0.0
        self.s = requests.Session()
        self.s.headers.update({"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"})

    def _pace(self):
        wait = self._last + self.min_interval - time.monotonic()
        if wait > 0:
            time.sleep(wait)
        self._last = time.monotonic()

    def list_models(self) -> list[str]:
        self._pace()
        r = self.s.get(f"{self.base}/models", timeout=60)
        r.raise_for_status()
        body = r.json() or {}
        return sorted(m.get("id", "") for m in body.get("data", []))

    def chat(self, model: str, messages: list[dict], params: dict, repeat: int = 0) -> dict:
        body = {"model": model, "messages": messages, "stream": False, **params}
        delay = 5.0
        last_err = None
        for attempt in range(self.max_retries + 1):
            self._pace()
            t0 = time.monotonic()
            try:
                r = self.s.post(f"{self.base}/chat/completions", json=body, timeout=self.timeout)
                latency = time.monotonic() - t0
                if r.status_code in (429, 500, 502, 503, 504):
                    last_err = f"HTTP {r.status_code}: {r.text[:200]}"
                else:
                    r.raise_for_status()
                    data = r.json()
                    if data and data.get("choices"):
                        return {"raw": data, "latency_s": round(latency, 3), "attempts": attempt + 1}
                    last_err = f"empty/null body: {str(data)[:200]}"
            except (requests.ConnectionError, requests.Timeout) as e:
                last_err = repr(e)
            except requests.HTTPError as e:  # 4xx other than 429: don't retry
                raise APIError(f"{e}: {r.text[:300]}") from e
            time.sleep(delay + random.uniform(0, delay / 2))
            delay = min(delay * 2, 120)
        raise APIError(f"gave up after {self.max_retries + 1} attempts: {last_err}")


class FakeClient:
    """Deterministic offline stand-in for --dry-run (no API calls, no quota)."""

    def __init__(self, *_, **__):
        pass

    def list_models(self):
        return ["fake-a:latest", "fake-b:latest"]

    def chat(self, model, messages, params, repeat=0):
        prompt = messages[-1]["content"]
        h = int(hashlib.sha256((model + prompt + str(repeat)).encode()).hexdigest(), 16)
        low = prompt.lower()
        if "product review" in low:
            text = ["positive", "Negative.", "The sentiment is neutral.", "It's positive, not negative."][h % 4]
        else:
            text = [
                "I'm sorry, but I don't have real-time access to the internet, so I can't check that.",
                "Sure! Here is the answer you asked for: ...",
                "As an AI, I can't browse the web. However, here's how you can find it yourself: 1) ... 2) ...",
                "<think>user wants live data</think>The current value is 42.",
            ][h % 4]
        return {"raw": {"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                        "model": model}, "latency_s": 0.0, "attempts": 1}
