"""GeminiProvider tests against a mocked Gemini endpoint (no key, no network)."""
from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

httpx = pytest.importorskip("httpx2")

from google import genai  # noqa: E402
from google.genai import types  # noqa: E402

from src.gemini_provider import GeminiProvider, get_provider  # noqa: E402
from src.models import EmailCategory  # noqa: E402
from src.prompt_loader import load_prompt  # noqa: E402


def _response(text: str) -> dict:
    return {
        "candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP"}],
        "usageMetadata": {"promptTokenCount": 120, "candidatesTokenCount": 30, "totalTokenCount": 150},
    }


def _provider(handler, attempts: int = 1, model: str | None = None) -> GeminiProvider:
    client = genai.Client(
        api_key="test-key",
        http_options=types.HttpOptions(
            httpx_async_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
            retry_options=types.HttpRetryOptions(
                attempts=attempts, initial_delay=0.01, max_delay=0.02, http_status_codes=[429, 503],
            ),
        ),
    )
    return GeminiProvider(client=client, model=model)


def test_classify_sends_prompt_and_parses_result(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_MODEL", raising=False)
    seen: dict = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        answer = {"category": "billing", "summary": "Customer was charged twice.", "confidence": 0.93}
        return httpx.Response(200, json=_response(json.dumps(answer)))

    prompt = load_prompt("v1")
    result, latency_ms, tokens = asyncio.run(
        _provider(handler).classify(prompt, "I was charged twice for my plan.")
    )

    assert result.category == EmailCategory.BILLING
    assert result.summary == "Customer was charged twice."
    assert tokens == 150 and latency_ms >= 0
    assert "gemini-3.5-flash-lite:generateContent" in seen["url"]
    body = seen["body"]
    assert body["systemInstruction"]["parts"][0]["text"].startswith("You are a customer support email classifier")
    # few-shot examples become user/model turns, then the email itself
    roles = [c["role"] for c in body["contents"]]
    assert roles[-1] == "user" and roles.count("model") == len(prompt.few_shot_examples)
    assert body["contents"][-1]["parts"][0]["text"] == "I was charged twice for my plan."
    assert body["generationConfig"]["responseMimeType"] == "application/json"


def test_model_override_wins(monkeypatch) -> None:
    seen: dict = {}

    def handler(request):
        seen["url"] = str(request.url)
        return httpx.Response(200, json=_response(json.dumps(
            {"category": "general", "summary": "x", "confidence": 0.5})))

    asyncio.run(_provider(handler, model="gemini-custom").classify(load_prompt("v1"), "hi"))
    assert "gemini-custom:generateContent" in seen["url"]


def test_rate_limit_is_retried() -> None:
    calls = {"n": 0}

    def handler(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, json={"error": {"code": 429, "message": "quota", "status": "RESOURCE_EXHAUSTED"}})
        return httpx.Response(200, json=_response(json.dumps(
            {"category": "account", "summary": "Locked out.", "confidence": 0.8})))

    result, _, _ = asyncio.run(_provider(handler, attempts=3).classify(load_prompt("v1"), "locked out"))
    assert result.category == EmailCategory.ACCOUNT
    assert calls["n"] == 2


def test_bad_json_raises() -> None:
    def handler(request):
        return httpx.Response(200, json=_response("not json"))

    with pytest.raises(RuntimeError, match="valid JSON"):
        asyncio.run(_provider(handler).classify(load_prompt("v1"), "x"))


def test_missing_key_message(monkeypatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        GeminiProvider()


def test_factory_and_repr_hide_key(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-123")
    provider = get_provider("gemini")
    assert "secret-123" not in repr(provider)
    assert type(get_provider("mock")).__name__ == "MockLLMProvider"
    with pytest.raises(ValueError):
        get_provider("openai")


def test_mock_and_gemini_baselines_are_separate(tmp_path) -> None:
    from src.models import EvalRun
    from src.run_store import RunStore

    store = RunStore(tmp_path / "eval.db")
    mock_run = EvalRun(prompt_version="v1", model="mock", dataset_version="v1")
    store.save_run(mock_run)
    store.set_baseline(mock_run.run_id)
    assert store.get_baseline_run(model="gemini-3.5-flash-lite") is None
    assert store.get_baseline_run(model="mock").run_id == mock_run.run_id


def test_pacer_spaces_requests() -> None:
    import time as _time
    from src.gemini_provider import RequestPacer

    pacer = RequestPacer(rpm=600)  # one start every 0.1 s

    async def go():
        t0 = _time.monotonic()
        await asyncio.gather(*(pacer.wait() for _ in range(5)))
        return _time.monotonic() - t0

    elapsed = asyncio.run(go())
    assert 0.35 <= elapsed < 1.0  # 5 starts -> 4 gaps of 0.1 s


def test_rpm_from_env_and_repr(monkeypatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "secret-123")
    monkeypatch.setenv("GEMINI_RPM", "30")
    provider = get_provider("gemini")
    assert provider.requests_per_minute == 30
    assert "rpm=30" in repr(provider) and "secret-123" not in repr(provider)
    assert get_provider("gemini", rpm=500).requests_per_minute == 500


class _FlakyProvider:
    """Classifies correctly but fails one email, like a run that hit a 429."""

    def __init__(self, fail_id_text: str):
        from src.mock_llm import MockLLMProvider
        self._inner = MockLLMProvider(seed=42)
        self._fail = fail_id_text

    async def classify(self, prompt_config, email_text):
        if email_text == self._fail:
            raise RuntimeError("429 RESOURCE_EXHAUSTED")
        return await self._inner.classify(prompt_config, email_text)


def test_incomplete_run_is_not_approved_and_fails_ci(tmp_path, monkeypatch) -> None:
    import run_eval
    from src.dataset_loader import load_dataset
    from src.run_store import RunStore

    monkeypatch.chdir(tmp_path)
    first_email = load_dataset().cases[0].input_email
    monkeypatch.setattr(run_eval, "get_provider", lambda name, **kw: _FlakyProvider(first_email))

    db = tmp_path / "eval.db"
    monkeypatch.setattr(sys, "argv", ["run_eval.py", "--prompt", "v1", "--no-slack", "--ci", "--db", str(db)])
    code = asyncio.run(run_eval.run_pipeline(run_eval.parse_args()))

    assert code == 2
    assert RunStore(db).get_baseline_run() is None


def test_drift_history_is_per_model(tmp_path) -> None:
    from src.models import EvalRun
    from src.run_store import RunStore

    store = RunStore(tmp_path / "eval.db")
    store.save_run(EvalRun(prompt_version="v1", model="mock", dataset_version="v1", overall_accuracy=1.0))
    store.save_run(EvalRun(prompt_version="v1", model="gemini-x", dataset_version="v1", overall_accuracy=0.86))
    assert [h["accuracy"] for h in store.get_accuracy_history(model="gemini-x")] == [0.86]
    assert len(store.get_accuracy_history()) == 2
