"""Connection to the language model (Google Gemini, free API key)."""
from __future__ import annotations

import os
import time


class GeminiModel:
    """Sends the conversation to Gemini and returns its JSON reply as text."""

    def __init__(self, model: str | None = None, api_key: str | None = None,
                 pause: float = 0.0):
        from google import genai
        from google.genai import types

        key = api_key or os.environ.get("GEMINI_API_KEY")
        if not key:
            raise SystemExit("No API key found. Put GEMINI_API_KEY=... in the .env file.")
        self._types = types
        self.client = genai.Client(api_key=key)
        self.model = model or os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
        self.pause = pause  # seconds to wait between calls (free tier has a rate limit)
        self.calls = 0
        # if the main model is overloaded (503), try these instead of waiting
        self.fallbacks = [m.strip() for m in os.environ.get(
            "GEMINI_FALLBACKS", "gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash").split(",")
            if m.strip() and m.strip() != self.model]
        self.thinking = os.environ.get("GEMINI_THINKING", "LOW").upper() or None

    def ask(self, messages: list[dict]) -> str:
        """messages: [{"role": "user" | "model", "text": "..."}]"""
        t = self._types
        contents = [t.Content(role=m["role"], parts=[t.Part(text=m["text"])]) for m in messages]
        config = t.GenerateContentConfig(
            response_mime_type="application/json", temperature=1.0,
            # less "thinking" = much faster replies; these exercises don't need long reasoning
            thinking_config=t.ThinkingConfig(thinking_level=self.thinking) if self.thinking else None,
            http_options=t.HttpOptions(timeout=120_000),  # give up on a call after 2 minutes
        )
        for attempt in range(8):
            if self.pause:
                time.sleep(self.pause)
            try:
                reply = self.client.models.generate_content(
                    model=self.model, contents=contents, config=config)
                self.calls += 1
                return reply.text or ""
            except Exception as exc:  # rate limit or temporary server error: wait and retry
                text = str(exc)
                if self.thinking and "400" in text and "think" in text.lower():
                    print("  (this model does not accept the thinking setting; retrying without it)")
                    self.thinking = None
                    config.thinking_config = None
                    continue
                if ("503" in text or "UNAVAILABLE" in text) and self.fallbacks:
                    old, self.model = self.model, self.fallbacks.pop(0)
                    print(f"  ({old} is overloaded, switching to {self.model})")
                    continue
                if attempt < 7 and any(code in text for code in ("429", "RESOURCE_EXHAUSTED", "503", "UNAVAILABLE")):
                    wait = min(30 * (attempt + 1), 90)
                    reason = "rate limit / quota" if ("429" in text or "RESOURCE_EXHAUSTED" in text) else "server busy"
                    print(f"  (API {reason}, waiting {wait}s...) {text[:160]}")
                    time.sleep(wait)
                    continue
                raise
        return ""
