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

# model_pipeline/artifact.py loads the champion package (read only here)
COPY Model-Pipeline/model_pipeline/ /app/Model-Pipeline/model_pipeline/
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
    AGENT_REPORTS_DIR=/tmp/reports HOME=/home/app PORT=8080
EXPOSE 8080
CMD ["python", "-m", "agent.service"]
