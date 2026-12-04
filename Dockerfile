FROM python:3.11-slim

LABEL org.opencontainers.image.title="model-regression-detector" \
      org.opencontainers.image.description="Model Regression Detection System — LLM eval pipeline" \
      org.opencontainers.image.source="https://github.com/loichoi18/Model-Regression-Detection-System"

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEEPEVAL_TELEMETRY_OPT_OUT=YES \
    EVAL_WARN_THRESHOLD="0.03" \
    EVAL_CRITICAL_THRESHOLD="0.08"
# Secrets (SLACK_WEBHOOK_URL, provider API keys) are passed at runtime with
# `docker run -e ...`; they are never baked into the image.

WORKDIR /app

COPY requirements.txt .
RUN pip install -r requirements.txt

RUN useradd --create-home --uid 10001 app
COPY --chown=app:app src/ src/
COPY --chown=app:app prompts/ prompts/
COPY --chown=app:app golden_dataset/ golden_dataset/
COPY --chown=app:app run_eval.py .
RUN mkdir -p reports runs && chown app:app reports runs
USER app

ENTRYPOINT ["python", "run_eval.py"]
CMD ["--prompt", "v1", "--ci"]
