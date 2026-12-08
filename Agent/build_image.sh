#!/usr/bin/env bash
# Build the agent image from a small staged context: only the files the
# image needs (Agent/agent, Agent/requirements.txt and the model pipeline's
# package loader), so the local data cache and virtual environments are
# never sent to Docker. Works with or without BuildKit.
#   Agent/build_image.sh [tag]        (default tag: ctt-agent)
set -euo pipefail
cd "$(dirname "$0")/.."
TAG="${1:-ctt-agent}"
CTX="$(mktemp -d)"
trap 'rm -rf "$CTX"' EXIT
mkdir -p "$CTX/Agent" "$CTX/Model-Pipeline"
cp Agent/Dockerfile Agent/requirements.txt Agent/requirements-text.txt \
    "$CTX/Agent/"
rsync -a --exclude __pycache__ Agent/agent Agent/web Agent/library "$CTX/Agent/"
mkdir -p "$CTX/Agent/eval/results"
cp Agent/eval/results/summary.json "$CTX/Agent/eval/results/"
rsync -a --exclude __pycache__ Model-Pipeline/model_pipeline \
    "$CTX/Model-Pipeline/"
mkdir -p "$CTX/src/bias"
cp src/__init__.py src/error_handling.py src/logging_utils.py "$CTX/src/"
rsync -a --exclude __pycache__ src/features "$CTX/src/"
cp src/bias/__init__.py src/bias/slicing.py "$CTX/src/bias/"
docker build -f "$CTX/Agent/Dockerfile" -t "$TAG" "$CTX"
