"""
Google Gemini provider — the real LLM behind the email classifier.

Implements the same `LLMProvider` protocol as `MockLLMProvider`, so the
eval runner, diff engine and reports work unchanged. Unlike the mock,
nothing here is scripted: a weaker prompt (v2) or a subtly flawed one
(v3) only regresses if the model actually behaves worse with it.

Setup:
  - Create a key at https://aistudio.google.com/apikey
  - export GEMINI_API_KEY=...            (never commit it)
  - optional: export GEMINI_MODEL=...    (overrides the model in the prompt YAML)

Free-tier keys allow only a few requests per minute, so 429 / 5xx
responses are retried with exponential backoff. Keep concurrency low
(`run_eval.py --provider gemini --max-concurrency 2`).
"""

from __future__ import annotations

import json
import os
import time
from typing import Any

from src.models import ClassificationResult, EmailCategory, PromptConfig

# JSON schema Gemini must follow; mirrors ClassificationResult.
CLASSIFICATION_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "category": {"type": "string", "enum": [c.value for c in EmailCategory]},
        "summary": {"type": "string"},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
    },
    "required": ["category", "summary", "confidence"],
}

DEFAULT_MODEL = "gemini-3.5-flash-lite"


class GeminiProvider:
    """Async Gemini classifier with structured JSON output and retries."""

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        client: Any = None,
        retry_attempts: int = 6,
    ):
        from google import genai
        from google.genai import types

        self._types = types
        key = api_key or os.environ.get("GEMINI_API_KEY")
        if client is None and not key:
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Create a key at "
                "https://aistudio.google.com/apikey and export it, "
                "or run with --provider mock."
            )
        # Model precedence: explicit arg > GEMINI_MODEL env > a Gemini model
        # named in the prompt YAML > DEFAULT_MODEL. (The demo YAMLs keep their
        # original non-Gemini model field: editing v2/v3 would, correctly,
        # trip the CI gate because those are the deliberately weaker prompts.)
        self._model_override = model or os.environ.get("GEMINI_MODEL")
        self._client = client or genai.Client(
            api_key=key,
            http_options=types.HttpOptions(
                timeout=120_000,
                retry_options=types.HttpRetryOptions(
                    attempts=retry_attempts,
                    initial_delay=2.0,
                    max_delay=60.0,
                    exp_base=2.0,
                    http_status_codes=[429, 500, 502, 503, 504],
                ),
            ),
        )

    def __repr__(self) -> str:  # never show the key
        return f"GeminiProvider(model={self._model_override or 'from prompt'})"

    def _model_for(self, prompt_config: PromptConfig) -> str:
        if self._model_override:
            return self._model_override
        if prompt_config.model.startswith("gemini"):
            return prompt_config.model
        return DEFAULT_MODEL

    def _contents(self, prompt_config: PromptConfig, email_text: str) -> list:
        """Few-shot examples as alternating user/model turns, then the email."""
        types = self._types
        contents = []
        for ex in prompt_config.few_shot_examples:
            contents.append(types.Content(role="user", parts=[types.Part(text=ex.email)]))
            answer = ClassificationResult(category=ex.category, summary=ex.summary).model_dump_json()
            contents.append(types.Content(role="model", parts=[types.Part(text=answer)]))
        contents.append(types.Content(role="user", parts=[types.Part(text=email_text)]))
        return contents

    async def classify(
        self, prompt_config: PromptConfig, email_text: str
    ) -> tuple[ClassificationResult, float, int]:
        types = self._types
        start = time.perf_counter()
        resp = await self._client.aio.models.generate_content(
            model=self._model_for(prompt_config),
            contents=self._contents(prompt_config, email_text),
            config=types.GenerateContentConfig(
                system_instruction=prompt_config.system_prompt,
                temperature=prompt_config.temperature,
                # Generous budget: on "thinking" models reasoning tokens
                # count towards the output limit.
                max_output_tokens=max(prompt_config.max_tokens, 2048),
                response_mime_type="application/json",
                response_json_schema=CLASSIFICATION_SCHEMA,
            ),
        )
        latency_ms = (time.perf_counter() - start) * 1000

        text = (resp.text or "").strip()
        if not text:
            raise RuntimeError("Gemini returned an empty response (possibly blocked by safety filters).")
        try:
            data = json.loads(text)
        except json.JSONDecodeError as exc:
            raise RuntimeError("Gemini did not return valid JSON.") from exc

        result = ClassificationResult(
            category=EmailCategory(str(data["category"]).lower()),
            summary=str(data.get("summary", ""))[:300],
            confidence=min(1.0, max(0.0, float(data.get("confidence", 1.0)))),
        )
        usage = getattr(resp, "usage_metadata", None)
        tokens = int(getattr(usage, "total_token_count", 0) or 0)
        return result, round(latency_ms, 2), tokens


def get_provider(name: str, **kwargs):
    """Factory used by the CLI and the DeepEval tests: 'mock' or 'gemini'."""
    name = (name or "mock").lower()
    if name == "mock":
        from src.mock_llm import MockLLMProvider
        return MockLLMProvider(seed=kwargs.get("seed", 42))
    if name == "gemini":
        return GeminiProvider(model=kwargs.get("model"))
    raise ValueError(f"Unknown provider '{name}'. Use 'mock' or 'gemini'.")
