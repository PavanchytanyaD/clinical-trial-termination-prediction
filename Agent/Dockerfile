# Explainer agent service (FastAPI). Build from the repository root, because
# the image also needs the model pipeline's package loader:
#   Agent/build_image.sh            (stages a small context, any builder)
#   docker build -f Agent/Dockerfile -t ctt-agent .   (BuildKit only: uses
#                                   Agent/Dockerfile.dockerignore)
# Run with the local cache (data version, index and model) mounted:
#   docker run -p 8080:8080 -v "$PWD/Agent/.cache:/data" \
#     -e CLAUDE_CODE_OAUTH_TOKEN ctt-agent
# Without a mounted cache the container downloads the data version and the
# model from the bucket at start-up (needs Google credentials) and builds the
# index (about a minute).
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app/Agent
COPY Agent/requirements.txt requirements.txt
RUN pip install -r requirements.txt
# BioBERT for trials fetched from ClinicalTrials.gov: torch for the CPU only,
# and the model weights (the revision the data pipeline used), so nothing is
# downloaded at start-up.
COPY Agent/requirements-text.txt requirements-text.txt
RUN pip install --index-url https://download.pytorch.org/whl/cpu \
        "$(grep '^torch==' requirements-text.txt)" \
    && pip install -r requirements-text.txt \
    && python -c "from huggingface_hub import snapshot_download; snapshot_download('dmis-lab/biobert-base-cased-v1.2', revision='67c9c25b46986521ca33df05d8540da1210b3256', local_dir='/opt/biobert', allow_patterns=['config.json', 'vocab.txt', 'pytorch_model.bin'])"

# model_pipeline/artifact.py loads the champion package (read only here)
COPY Model-Pipeline/model_pipeline/ /app/Model-Pipeline/model_pipeline/
# the data pipeline's feature and text-cleaning code, reused for trials
# fetched from ClinicalTrials.gov (agent/ctgov.py)
COPY src/__init__.py src/error_handling.py src/logging_utils.py /app/src/
COPY src/features/ /app/src/features/
COPY src/bias/__init__.py src/bias/slicing.py /app/src/bias/
COPY Agent/agent/ agent/
# the web page, the saved reports it opens without Claude, and the
# evaluation summary it shows
COPY Agent/web/ web/
COPY Agent/library/ library/
COPY Agent/eval/results/summary.json eval/results/summary.json

RUN useradd --create-home --uid 1000 app && mkdir -p /data \
    && chown app /data
USER app

# /data: cache of the data version, the index and the model package.
# HOME must be writable: the Claude Code engine keeps its session files
# there.
ENV AGENT_CACHE_DIR=/data AGENT_MODEL_DIR=/data/model \
    AGENT_TEXT_MODEL=/opt/biobert HF_HUB_OFFLINE=1 \
    AGENT_REPORTS_DIR=/tmp/reports HOME=/home/app PORT=8080
EXPOSE 8080
CMD ["python", "-m", "agent.service"]
