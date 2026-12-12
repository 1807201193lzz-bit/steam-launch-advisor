"""Structured LLM calls for the agent (Gemini through the google-genai SDK).

The agent never parses free text: every LLM call returns JSON that must match a Pydantic schema
(Gemini's `response_schema`), so a node either gets a valid object or an error it can handle.
"""
from __future__ import annotations

import re
import time
from typing import TypeVar

from pydantic import BaseModel

from app.config import settings

T = TypeVar("T", bound=BaseModel)


class StructuredLLM:
    def __init__(self, model: str | None = None, fallback_model: str | None = None, temperature: float = 0.0,
                 max_tries: int = 3):
        from google import genai
        self.client = genai.Client()          # reads GEMINI_API_KEY / GOOGLE_API_KEY from the environment
        self.model = model or settings.chat_model
        # second model, used when the first one is overloaded (503) or out of quota (429) after all retries
        self.fallback_model = fallback_model if fallback_model is not None else settings.fallback_chat_model
        self.temperature = temperature
        self.max_tries = max_tries

    def __call__(self, system: str, prompt: str, schema: type[T]) -> T:
        try:
            return self._generate(self.model, system, prompt, schema)
        except Exception as exc:
            if not self.fallback_model or not re.search(r"429|503|RESOURCE_EXHAUSTED|UNAVAILABLE", str(exc)):
                raise
            return self._generate(self.fallback_model, system, prompt, schema)

    def _generate(self, model: str, system: str, prompt: str, schema: type[T]) -> T:
        from google.genai import types
        config = types.GenerateContentConfig(system_instruction=system, temperature=self.temperature,
                                             response_mime_type="application/json", response_schema=schema)
        for attempt in range(self.max_tries):
            try:
                reply = self.client.models.generate_content(model=model, contents=prompt, config=config)
                if isinstance(reply.parsed, schema):
                    return reply.parsed
                return schema.model_validate_json(reply.text or "")
            except Exception as exc:
                transient = re.search(r"429|503|RESOURCE_EXHAUSTED|UNAVAILABLE|DEADLINE", str(exc))
                if attempt == self.max_tries - 1 or not transient:
                    raise
                wait = re.search(r"retry in ([\d.]+)s", str(exc))
                time.sleep(min(float(wait.group(1)) + 1, 30) if wait else 5 * (attempt + 1))
        raise RuntimeError("unreachable")
