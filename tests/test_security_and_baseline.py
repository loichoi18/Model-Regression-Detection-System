"""Regression tests for the fixes in this branch (pytest)."""
from __future__ import annotations

import asyncio
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.diff_engine import CaseDiff  # noqa: E402
from src.mock_llm import _version_number  # noqa: E402
from src.models import EmailCategory  # noqa: E402
from src.reporter import _diff_row  # noqa: E402
from src.run_store import RunStore  # noqa: E402


def test_report_rows_escape_llm_output() -> None:
    diff = CaseDiff(
        test_case_id="bil_001",
        direction="regression",
        old_category=EmailCategory.BILLING,
        new_category=EmailCategory.GENERAL,
        old_summary="ok",
        new_summary='<script>alert("x")</script><img src=x onerror=alert(1)>',
    )
    row = _diff_row(diff, "regression")
    assert "<script>" not in row
    assert "<img" not in row
    assert "&lt;script&gt;" in row


def test_version_number_orders_numerically() -> None:
    assert _version_number("v10") > _version_number("v3")
    assert _version_number("v3") == 3


def _run_cli(prompt: str, db: Path, *extra: str) -> int:
    import run_eval

    argv = ["run_eval.py", "--prompt", prompt, "--no-slack", "--ci", "--db", str(db), *extra]
    old = sys.argv
    sys.argv = argv
    try:
        return asyncio.run(run_eval.run_pipeline(run_eval.parse_args()))
    finally:
        sys.argv = old


def test_rerunning_a_regressed_prompt_still_fails(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "eval.db"
    assert _run_cli("v1", db) == 0          # first run -> approved baseline
    assert _run_cli("v2", db) == 1          # regression
    assert _run_cli("v2", db) == 1          # still a regression the 2nd time
    store = RunStore(db)
    assert store.get_baseline_run().prompt_version == "v1"


def test_set_baseline_promotes_a_run(tmp_path, monkeypatch) -> None:
    monkeypatch.chdir(tmp_path)
    db = tmp_path / "eval.db"
    _run_cli("v1", db)
    _run_cli("v3", db, "--set-baseline")
    assert RunStore(db).get_baseline_run().prompt_version == "v3"


def test_unknown_run_cannot_be_baseline(tmp_path) -> None:
    with pytest.raises(ValueError):
        RunStore(tmp_path / "eval.db").set_baseline("does-not-exist")


def test_mock_results_do_not_depend_on_concurrency() -> None:
    """The mock must give identical predictions however the async tasks are
    scheduled (Windows vs Linux timers, Python versions, concurrency)."""
    from src.classifier import EmailClassifier
    from src.eval_runner import EvalRunner
    from src.dataset_loader import load_dataset
    from src.mock_llm import MockLLMProvider
    from src.prompt_loader import load_prompt

    dataset = load_dataset()
    prompt = load_prompt("v2")

    def predictions(concurrency: int) -> dict:
        runner = EvalRunner(
            classifier=EmailClassifier(provider=MockLLMProvider(seed=42)),
            max_concurrency=concurrency,
        )
        run = asyncio.run(runner.execute(prompt, dataset))
        return {r.test_case_id: r.predicted_category for r in run.results}

    assert predictions(1) == predictions(25)
