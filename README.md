# Model Regression Detection System

CI/CD pipeline that continuously evaluates LLM-powered features against a golden dataset, detects quality regressions on prompt or model changes, and alerts the team before degraded outputs reach users.

[![Model Eval CI](https://github.com/loichoi18/Model-Regression-Detection-System/actions/workflows/eval.yml/badge.svg)](https://github.com/loichoi18/Model-Regression-Detection-System/actions/workflows/eval.yml)

> **Two providers.** The classifier runs either on a **real Google Gemini
> model** (`--provider gemini`) or on a **deterministic mock**
> (`--provider mock`, the default). The mock is a keyword classifier with
> scripted, version-specific degradations, so `v2`/`v3` produce known
> regressions; CI uses it on every PR because it is free, fast and
> reproducible, which makes those headline numbers a *test of the
> pipeline*. With Gemini nothing is scripted: a prompt only regresses if
> the model really does worse with it.

Sample reports: [v2 regression](docs/sample-reports/v2_regression.html) ·
[v3 subtle regression](docs/sample-reports/v3_subtle.html)

## Results (real model)

Run on **6 Dec 2026** with **Google Gemini `gemini-3.5-flash-lite`** (free tier,
paced at 12 requests/min), 100-case golden dataset, 0 failed cases.

| Prompt | Accuracy | vs. v1 baseline | Avg latency |
|---|---|---|---|
| **v1** (baseline, 3 few-shot examples) | **88.0%** | — | 698 ms |
| **v2** (weaker prompt, fewer examples) | **88.0%** | ±0.0%, 1 regression, 1 improvement → **OK** | 681 ms |

**What the mock predicted vs. what the real model did**

| | Mock provider | Gemini |
|---|---|---|
| v2 accuracy change | −6.0% (scripted) → **CRITICAL** | ±0.0% → **OK** |

**Findings**

- The prompt change that the mock "predicted" would cost 6 points had **no
  aggregate effect** on a real model. A mock is useful to test the pipeline,
  but it cannot tell you how a real model reacts to a prompt change.
- Aggregate accuracy hid **two real behaviour changes**: `acc_013` regressed
  (account → technical) and `edge_005` improved (billing → account). Both
  flipped the same way in two independent runs, so they are a consistent
  effect of the prompt, not sampling noise; they simply cancel out in the
  average. This is why the pipeline reports per-case diffs, not just a score.

**Caveats**

- One model and 100 cases: a ±1–2 point change is within noise.
- Summary relevance (~2.4/5) is a word-overlap heuristic against reference
  summaries; Gemini paraphrases, so it scores low even for good summaries.
- The drift thresholds (relevance ≥ 3.0, latency ≤ 500 ms) were calibrated
  for the mock and flag every real-API run; they should be set per provider.

Reproduce:
```bash
export GEMINI_API_KEY=...            # PowerShell: $env:GEMINI_API_KEY="..."
python run_eval.py --prompt v1 --provider gemini
python run_eval.py --prompt v2 --provider gemini
```

## Architecture

```
prompts/*.yaml          Versioned prompt configurations (the "code" under test)
golden_dataset/         Human-verified test cases with expected outputs
src/
  models.py             Pydantic type contracts for the entire pipeline
  prompt_loader.py      Loads and validates versioned YAML prompts
  classifier.py         The LLM feature under test (email classifier)
  mock_llm.py           Deterministic mock provider (default, used in CI)
  gemini_provider.py    Real Google Gemini provider + provider factory
  dataset_loader.py     Golden dataset loading and filtering
  eval_runner.py        Async test runner with concurrency control
  scoring.py            Multi-dimensional scoring (accuracy, relevance, latency)
  diff_engine.py        Run comparison and regression detection
  run_store.py          SQLite persistence for eval history
  reporter.py           Self-contained HTML diff reports
  slack_alert.py        Slack webhook integration
  drift.py              Rolling-average drift detection
  deepeval_adapter.py   DeepEval integration (custom metrics, dataset conversion)
test_email_classifier.py  DeepEval pytest tests - assert_test() on every golden
conftest.py             Pytest config with DeepEval hyperparameter logging
run_eval.py             CLI entry point - orchestrates the full pipeline
streamlit_app.py        Dashboard for browsing runs and comparisons
```

The system has two evaluation layers that work together:

1. **DeepEval layer** (`test_email_classifier.py`): Pytest-style unit tests using `assert_test()` with custom metrics. Runs via `deepeval test run` in CI. Fails individual test cases - great for per-case visibility.

2. **Custom pipeline** (`run_eval.py`): Run-to-run comparison, drift detection, HTML reports, and Slack alerts. DeepEval doesn't do historical diff analysis - this is what makes our system production-grade.

## Quick Start

```bash
# Install
pip install -r requirements-dev.txt

# ── DeepEval tests (pytest-style, per-case pass/fail) ──
deepeval test run test_email_classifier.py                          # v1: 100/100
EVAL_PROMPT_VERSION=v3 deepeval test run test_email_classifier.py   # v3:  99/100 (1 subtle regression)
EVAL_PROMPT_VERSION=v2 deepeval test run test_email_classifier.py   # v2:  94/100 (6 regressions)

# ── Custom pipeline (diff analysis, drift, reports) ──
python run_eval.py --prompt v1                    # first run → approved baseline (100%)
python run_eval.py --prompt v3                    # 99%: 1 case regression listed, aggregate OK
python run_eval.py --prompt v2                    # 94%: CRITICAL (exit 1 with --ci)
python run_eval.py --prompt v3 --set-baseline     # approve a run as the new baseline

# ── Real model: Google Gemini ──
cp .env.example .env               # then put your GEMINI_API_KEY in it
export $(grep -v '^#' .env | xargs)  # PowerShell: see "Running with Gemini" below
python run_eval.py --prompt v1 --provider gemini   # baseline for this model
python run_eval.py --prompt v2 --provider gemini   # does the weaker prompt really regress?

# ── Dashboard ──
streamlit run streamlit_app.py

# ── Tests ──
python -m pytest tests/ -q --ignore=tests/test_e2e.py    # baseline, XSS, Gemini provider (mocked HTTP)
python tests/test_e2e.py                                   # 80 end-to-end assertions
```

## Adding Test Cases

Edit `golden_dataset/dataset_v1.json`. Each case needs:

- `id`: Stable identifier (e.g., `bil_013`). Never reuse deleted IDs.
- `input_email`: The raw email text. Write realistic content - don't generate with an LLM.
- `expected_category`: One of `billing`, `technical`, `account`, `general`.
- `expected_summary`: The ideal one-sentence summary. This is ground truth.
- `difficulty`: One of `easy`, `medium`, `hard`, `edge_case`.
- `notes`: Why this case matters. What does it test?

**When to add cases:** After every production incident where the classifier got something wrong, add the real email (anonymized) to the dataset. The eval bar should rise over time.

## Adjusting Thresholds

Pass as CLI flags or set in CI:

| Flag | Default | What it does |
|------|---------|-------------|
| `--warn-threshold` | `0.02` (env `EVAL_WARN_THRESHOLD`) | Accuracy drop to trigger WARNING |
| `--critical-threshold` | `0.04` (env `EVAL_CRITICAL_THRESHOLD`) | Accuracy drop to trigger CRITICAL (blocks merge) |

CI uses `0.03` / `0.08`. With 100 cases, a 1-point drop is within noise,
so the aggregate gate deliberately ignores it; the DeepEval stage still
fails on any per-case regression.

### Baselines

New runs are compared against the most recently **approved** baseline,
not simply the previous run (otherwise re-running a regressed prompt
would make it its own baseline). The first run in an empty database is
approved automatically; approve later runs with `--set-baseline`, or
compare against a specific run with `--baseline <run_id>`.

Drift detection thresholds are in `src/drift.py` (`DriftConfig`). Adjust `accuracy_floor` if your baseline accuracy shifts after dataset changes.

## Running with Gemini

1. Create a free API key at <https://aistudio.google.com/apikey>.
2. Put it in `.env` (copy `.env.example`; `.env` is git-ignored) or set it
   in your shell:
   - bash: `export GEMINI_API_KEY=...`
   - PowerShell: `$env:GEMINI_API_KEY="..."`
3. Run `python run_eval.py --prompt v1 --provider gemini`.

Notes:
- The default model is `gemini-3.5-flash-lite`; override it with `--model`
  or `GEMINI_MODEL` (a `model:` in a prompt YAML is used only if it names a
  Gemini model). Model IDs change, so copy a current one from AI Studio if
  you get a "model not found" error.
- The free tier allows ~15 requests per minute per model. The provider
  paces itself to **12 requests/minute** by default, so a 100-case run takes
  about 8–9 minutes but doesn't hit the quota. With a paid key, raise it:
  `--rpm 500` (or `GEMINI_RPM`). 429s that still happen are retried with
  backoff.
- If any case still fails (API error), the run is flagged **incomplete**:
  the failed cases are listed, the run is never approved as a baseline,
  and `--ci` exits with code 2.
- Drift detection only looks at runs of the same model.
- Baselines are kept **per model**: Gemini runs are never compared with
  mock runs.
- On the free tier Google may use your prompts to improve its products -
  fine for this synthetic dataset, not for real customer emails.
- DeepEval can use Gemini too: `EVAL_PROVIDER=gemini deepeval test run
  test_email_classifier.py`.

Any other model can be added by implementing the `LLMProvider` protocol
(`async def classify(prompt_config, email_text) -> (ClassificationResult,
latency_ms, tokens)`) and registering it in `src/gemini_provider.get_provider`.

## CI pipeline

`.github/workflows/eval.yml` runs on pull requests that touch prompts,
the dataset or the code:

1. Detects the highest changed `prompts/vN.yaml` (validated against
   `^v[0-9]+$`; untrusted values are passed via env vars, never
   interpolated into scripts).
2. Runs the pytest suite and the end-to-end script.
3. DeepEval per-case tests for the new prompt (fails on any mismatch).
4. Regression analysis against a fresh v1 baseline, with HTML report.
5. Uploads reports, comments on the PR, sends Slack if configured, and
   blocks the merge if either stage failed.

## Slack Setup

1. Create an [Incoming Webhook](https://api.slack.com/messaging/webhooks) in your Slack workspace.
2. Set `SLACK_WEBHOOK_URL` as an environment variable (or GitHub secret for CI).
3. Alerts fire automatically on WARNING and CRITICAL runs.

## Design Decisions

**Why DeepEval + custom pipeline instead of one or the other?**
DeepEval gives us pytest-style test assertions, per-case pass/fail visibility, and a battle-tested CI/CD runner. But it doesn't do run-to-run comparison, historical drift detection, or custom HTML diff reports. Our custom pipeline fills those gaps. The two layers complement each other: DeepEval catches regressions at the test-case level, our pipeline catches them at the aggregate level across runs.

**Why custom DeepEval metrics instead of built-in G-Eval?**
G-Eval requires an API key and costs money per eval. Our custom `CategoryCorrectnessMetric` is deterministic and free - ideal for CI that runs on every PR. When `GEMINI_API_KEY` is set, the system can use G-Eval with Gemini as the judge for deeper scoring. The adapter (`src/deepeval_adapter.py`) makes both modes seamless.

**Why hand-curated test cases, not LLM-generated?**
Evaluation quality is bounded by data quality. LLM-generated test cases inherit the biases and failure modes of the generator - they can't test for blind spots they share. The dataset grows organically from real failures.

**Why track drift separately from per-run regressions?**
A prompt can pass every individual eval but still degrade slowly. If accuracy drops 0.5% across 10 runs, no single run triggers an alert. The drift detector watches the rolling average and catches cumulative degradation that per-run checks miss.

**Why SQLite instead of Postgres?**
This is an append-only audit log with single-writer access (the CI runner). SQLite is zero-config, portable, and fast enough for thousands of runs. The database file ships with the repo for local development. If you need multi-writer access, swap `RunStore` for a Postgres-backed implementation.

**Why mock the LLM in CI instead of always calling Gemini?**
CI runs on every PR. At 100 test cases per run (plus the v1 baseline), that's 200+ API calls per PR, which a free-tier key can't absorb, and PR code should never see the API key. The mock produces deterministic, version-aware outputs that exercise the full pipeline. Real Gemini runs are on-demand: locally, or via the workflow's manual "Run workflow" button with `provider: gemini` (uses the `GEMINI_API_KEY` repository secret).

## Docker

```bash
# Build
docker build -t model-eval .

# Run
docker run --rm \
  -e SLACK_WEBHOOK_URL="https://hooks.slack.com/..." \
  -v $(pwd)/runs:/app/runs \
  model-eval --prompt v2 --ci

# With the real model
docker run --rm -e GEMINI_API_KEY \
  -v $(pwd)/runs:/app/runs \
  model-eval --prompt v2 --provider gemini
```

Mount `/app/runs` to persist eval history across container runs.
