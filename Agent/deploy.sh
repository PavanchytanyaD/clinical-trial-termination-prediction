#!/usr/bin/env bash
# Deploy the explainer agent (web page + API) to Cloud Run.
#
#   Agent/deploy.sh cache     pack the local agent cache (data version, index,
#                             model) and upload it to the bucket (once per
#                             data version or model)
#   Agent/deploy.sh image     build the image with Cloud Build
#   Agent/deploy.sh secrets   create the service account and the access-code
#                             secret; the Claude token secret is added by hand
#                             (see below)
#   Agent/deploy.sh deploy    deploy or update the Cloud Run service
#   Agent/deploy.sh url       print the service address
#   Agent/deploy.sh delete    delete the service
#
# The Claude token: run `claude setup-token` on a machine logged in to
# Claude, then store what it prints (it never goes in a file or in git):
#   printf '%s' 'PASTE-TOKEN' | gcloud secrets create claude-oauth-token \
#     --data-file=- --project ctt-mlops-project
# (or `gcloud secrets versions add claude-oauth-token --data-file=-` to
# replace it). ANTHROPIC_API_KEY works the same way if you use an API key.
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT="${PROJECT:-ctt-mlops-project}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-ctt-agent}"
BUCKET="${BUCKET:-ctt-mlops-project-data}"
DATA_VERSION="${DATA_VERSION:-20261115}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/ctt-images/agent"
SA_NAME="agent-sa"
SA="${SA_NAME}@${PROJECT}.iam.gserviceaccount.com"
CACHE="${AGENT_CACHE_DIR:-Agent/.cache}"
gc() { gcloud --project "${PROJECT}" "$@"; }

case "${1:-}" in
  cache)
    tmp="$(mktemp -d)/cache.tar.gz"
    tar czf "${tmp}" -C "${CACHE}" data index model
    gcloud storage cp "${tmp}" "gs://${BUCKET}/agent/cache/${DATA_VERSION}.tar.gz"
    ;;
  image)
    tag="$(git rev-parse --short=12 HEAD)"
    gc builds submit --config Agent/cloudbuild.yaml \
      --gcs-source-staging-dir "gs://${BUCKET}/cloudbuild-source" \
      --substitutions "_TAG=${tag},_DATA_VERSION=${DATA_VERSION}" .
    ;;
  secrets)
    gc iam service-accounts describe "${SA}" >/dev/null 2>&1 \
      || gc iam service-accounts create "${SA_NAME}" \
           --display-name "Explainer agent (Cloud Run)"
    if ! gc secrets describe agent-passcode >/dev/null 2>&1; then
      code="$(openssl rand -hex 5)"
      printf '%s' "${code}" | gc secrets create agent-passcode --data-file=-
      echo "access code for writing new reports: ${code}"
    fi
    # reports written in the cloud are kept in gs://BUCKET/agent/reports/
    gc storage buckets add-iam-policy-binding "gs://${BUCKET}" \
      --member "serviceAccount:${SA}" --role roles/storage.objectUser >/dev/null
    for s in agent-passcode claude-oauth-token; do
      if gc secrets describe "${s}" >/dev/null 2>&1; then
        gc secrets add-iam-policy-binding "${s}" --member "serviceAccount:${SA}" \
          --role roles/secretmanager.secretAccessor >/dev/null
      else
        echo "secret ${s} is missing (see the top of this file)"
      fi
    done
    ;;
  deploy)
    gc run deploy "${SERVICE}" --image "${IMAGE}:latest" --region "${REGION}" \
      --service-account "${SA}" --allow-unauthenticated \
      --cpu 2 --memory 4Gi --timeout 900 --concurrency 8 \
      --min-instances 0 --max-instances 2 --cpu-boost \
      --execution-environment gen2 \
      --add-volume "name=reports,type=cloud-storage,bucket=${BUCKET},mount-options=only-dir=agent/reports" \
      --add-volume-mount "volume=reports,mount-path=/reports" \
      --set-env-vars "AGENT_REPORTS_DIR=/reports,AGENT_MAX_RUNS=2" \
      --set-secrets "CLAUDE_CODE_OAUTH_TOKEN=claude-oauth-token:latest,AGENT_PASSCODE=agent-passcode:latest"
    ;;
  url)
    gc run services describe "${SERVICE}" --region "${REGION}" --format 'value(status.url)'
    ;;
  delete)
    gc run services delete "${SERVICE}" --region "${REGION}"
    ;;
  *)
    sed -n '2,20p' "$0"; exit 1 ;;
esac
