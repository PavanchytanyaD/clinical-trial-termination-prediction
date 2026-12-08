#!/usr/bin/env bash
# Deploy the explainer agent and the champion model (web page + API) to
# Cloud Run. CI runs `all` (.github/workflows/agent-deploy.yml); every step
# also works by hand from the repository root.
#
#   Agent/deploy.sh all       champion -> cache -> image -> deploy -> verify
#   Agent/deploy.sh champion  the model the registry calls "champion" now
#   Agent/deploy.sh cache     the agent's data, index and model for that
#                             champion, packed once into the bucket
#                             (gs://BUCKET/agent/cache/<data>-<run>.tar.gz)
#   Agent/deploy.sh image     build the image with Cloud Build
#   Agent/deploy.sh deploy    deploy or update the Cloud Run service
#   Agent/deploy.sh verify    wait for /health to report the champion, then
#                             score one trial through the API (with the
#                             access code from Secret Manager)
#   Agent/deploy.sh status    the serving revision, image and model
#   Agent/deploy.sh secrets   one-time setup: service account, access code,
#                             sign-in cookie key, bucket and secret
#                             permissions
#   Agent/deploy.sh url | delete
#
# Settings (environment): PROJECT, REGION, SERVICE, BUCKET, PYTHON. Set
# MODEL_URI (a gs:// model package) and DATA_VERSION to deploy a model
# other than the champion (a rollback does this, see DEPLOYMENT.md).
#
# The Claude token: run `claude setup-token` on a machine logged in to
# Claude, then store what it prints (it never goes in a file or in git):
#   read -s T && printf '%s' "$T" | gcloud secrets versions add \
#     claude-oauth-token --data-file=- --project ctt-mlops-project; unset T
# (`gcloud secrets create claude-oauth-token --data-file=-` the first time).
# ANTHROPIC_API_KEY works the same way if you use an API key.
set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT="${PROJECT:-ctt-mlops-project}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-ctt-agent}"
BUCKET="${BUCKET:-ctt-mlops-project-data}"
MODEL_NAME="${MODEL_NAME:-ctt-termination-model}"
PYTHON="${PYTHON:-python3}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT}/ctt-images/agent"
SA_NAME="agent-sa"
SA="${SA_NAME}@${PROJECT}.iam.gserviceaccount.com"
gc() { gcloud --project "${PROJECT}" "$@"; }
log() { echo "[deploy $(date -u +%H:%M:%S)] $*"; }

# The champion's package, run, registry version and data version, unless
# MODEL_URI and DATA_VERSION are given.
champion() {
  if [ -n "${MODEL_URI:-}" ] && [ -n "${DATA_VERSION:-}" ]; then
    MODEL_RUN="${MODEL_URI%/}"; MODEL_RUN="${MODEL_RUN##*/}"
    MODEL_VERSION="${MODEL_VERSION:-manual}"
  else
    local id
    id="$(gc ai models list --region "${REGION}" \
            --filter "display_name=${MODEL_NAME}" --format 'value(name)' \
            2>/dev/null | head -1)"
    id="${id##*/}"
    [ -n "${id}" ] || { echo "no model ${MODEL_NAME} in the registry" >&2; exit 1; }
    read -r MODEL_URI MODEL_VERSION DATA_VERSION MODEL_RUN < <(
      gc ai models describe "${id}@champion" --region "${REGION}" \
        --format 'value(artifactUri,versionId,labels.data_snapshot,labels.run_id)' \
        2>/dev/null)
  fi
  CACHE_KEY="${DATA_VERSION}-${MODEL_RUN}"
  export MODEL_URI MODEL_VERSION DATA_VERSION MODEL_RUN CACHE_KEY
}

cache() {
  local dest="gs://${BUCKET}/agent/cache/${CACHE_KEY}.tar.gz"
  if gcloud storage ls "${dest}" >/dev/null 2>&1; then
    log "cache ${CACHE_KEY} is already in the bucket"
    return
  fi
  local dir; dir="$(mktemp -d)"
  log "building the cache ${CACHE_KEY} (data version, index, model)"
  ( cd Agent && export AGENT_CACHE_DIR="${dir}" \
      AGENT_DATA_VERSION="${DATA_VERSION}" AGENT_MODEL_URI="${MODEL_URI}" \
    && "${PYTHON}" -m agent.index && "${PYTHON}" -m agent.data >/dev/null )
  tar czf "${dir}.tar.gz" -C "${dir}" data index model
  gcloud storage cp "${dir}.tar.gz" "${dest}"
  rm -rf "${dir}" "${dir}.tar.gz"
}

image() {
  TAG="$(git rev-parse --short=12 HEAD)-v${MODEL_VERSION}"
  export TAG
  log "building ${IMAGE}:${TAG}"
  gc builds submit --config Agent/cloudbuild.yaml \
    --gcs-source-staging-dir "gs://${BUCKET}/cloudbuild-source" \
    --substitutions "_TAG=${TAG},_CACHE_KEY=${CACHE_KEY},_DATA_VERSION=${DATA_VERSION},_MODEL_URI=${MODEL_URI},_MODEL_VERSION=${MODEL_VERSION}" .
}

deploy() {
  local tag="${TAG:-latest}"
  log "deploying ${IMAGE}:${tag} to ${SERVICE}"
  gc run deploy "${SERVICE}" --image "${IMAGE}:${tag}" --region "${REGION}" \
    --service-account "${SA}" --allow-unauthenticated \
    --cpu 2 --memory 4Gi --timeout 900 --concurrency 8 \
    --min-instances 0 --max-instances 2 --cpu-boost \
    --execution-environment gen2 \
    --add-volume "name=reports,type=cloud-storage,bucket=${BUCKET},mount-options=only-dir=agent/reports" \
    --add-volume-mount "volume=reports,mount-path=/reports" \
    --add-volume "name=predictions,type=cloud-storage,bucket=${BUCKET},mount-options=only-dir=agent/predictions" \
    --add-volume-mount "volume=predictions,mount-path=/predictions" \
    --add-volume "name=users,type=cloud-storage,bucket=${BUCKET},mount-options=only-dir=agent/users" \
    --add-volume-mount "volume=users,mount-path=/users" \
    --set-env-vars "AGENT_REPORTS_DIR=/reports,AGENT_PREDICTIONS_DIR=/predictions,AGENT_USERS_DIR=/users,AGENT_MAX_RUNS=2" \
    --set-secrets "CLAUDE_CODE_OAUTH_TOKEN=claude-oauth-token:latest,AGENT_PASSCODE=agent-passcode:latest,AGENT_SESSION_SECRET=agent-session-key:latest" \
    --labels "model-version=${MODEL_VERSION:-unknown},data-version=${DATA_VERSION:-unknown}"
}

verify() {
  local url health="" run nct
  url="$(gc run services describe "${SERVICE}" --region "${REGION}" --format 'value(status.url)')"
  for i in $(seq 1 20); do
    health="$(curl -fsS --max-time 60 "${url}/health" || true)"
    run="$(printf '%s' "${health}" | "${PYTHON}" -c 'import json,sys; print(json.load(sys.stdin).get("model_run",""))' 2>/dev/null || true)"
    if [ -n "${run}" ] && { [ -z "${MODEL_RUN:-}" ] || [ "${run}" = "${MODEL_RUN}" ]; }; then
      log "healthy: ${health}"
      # the data endpoints need a session or the access code
      local code
      if code="$(gc secrets versions access latest --secret agent-passcode 2>/dev/null)" && [ -n "${code}" ]; then
        nct="$(curl -fsS -H "X-Access-Code: ${code}" "${url}/api/trials?limit=1" | "${PYTHON}" -c 'import json,sys; print(json.load(sys.stdin)["trials"][0]["nct_id"])')"
        log "inference check: $(curl -fsS -H "X-Access-Code: ${code}" "${url}/api/score/${nct}")"
        if curl -fsS -o /dev/null "${url}/api/score/${nct}"; then
          echo "deployment check failed: /api/score answers without a session or code" >&2
          exit 1
        fi
        log "data endpoints refuse requests without a session or code"
      else
        log "WARNING: cannot read the secret agent-passcode, so the inference check is skipped (grant this account roles/secretmanager.secretAccessor on it: Agent/deploy.sh secrets)"
      fi
      unset code
      log "service: ${url}"
      return 0
    fi
    log "waiting for ${url}/health to report ${MODEL_RUN:-a model} (${i}/20)"
    sleep 15
  done
  echo "deployment check failed: ${url}/health says ${health:-nothing}" >&2
  exit 1
}

case "${1:-}" in
  champion)
    champion
    echo "model ${MODEL_RUN} (registry version ${MODEL_VERSION}), data ${DATA_VERSION}"
    echo "package ${MODEL_URI}"
    ;;
  cache) champion; cache ;;
  image) champion; cache; image ;;
  deploy) champion; deploy ;;
  verify) champion; verify ;;
  all)
    champion
    log "champion ${MODEL_RUN} (version ${MODEL_VERSION}), data ${DATA_VERSION}"
    cache; image; deploy; verify
    ;;
  status)
    gc run services describe "${SERVICE}" --region "${REGION}" \
      --format 'value(status.latestReadyRevisionName,spec.template.spec.containers[0].image,metadata.labels)'
    curl -fsS "$(gc run services describe "${SERVICE}" --region "${REGION}" --format 'value(status.url)')/health"; echo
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
    # the key that signs the web page's sign-in cookies (never printed)
    if ! gc secrets describe agent-session-key >/dev/null 2>&1; then
      openssl rand -hex 32 | tr -d '\n' | gc secrets create agent-session-key --data-file=-
      echo "created the secret agent-session-key"
    fi
    # reports, predictions and accounts written in the cloud are kept in
    # the bucket
    gc storage buckets add-iam-policy-binding "gs://${BUCKET}" \
      --member "serviceAccount:${SA}" --role roles/storage.objectUser >/dev/null
    # CI's deploy check scores a trial with the access code
    CICD_SA="${CICD_SA:-cicd-sa@${PROJECT}.iam.gserviceaccount.com}"
    gc secrets add-iam-policy-binding agent-passcode \
      --member "serviceAccount:${CICD_SA}" \
      --role roles/secretmanager.secretAccessor >/dev/null
    for s in agent-passcode agent-session-key claude-oauth-token; do
      if gc secrets describe "${s}" >/dev/null 2>&1; then
        gc secrets add-iam-policy-binding "${s}" --member "serviceAccount:${SA}" \
          --role roles/secretmanager.secretAccessor >/dev/null
      else
        echo "secret ${s} is missing (see the top of this file)"
      fi
    done
    ;;
  url)
    gc run services describe "${SERVICE}" --region "${REGION}" --format 'value(status.url)'
    ;;
  delete)
    gc run services delete "${SERVICE}" --region "${REGION}"
    ;;
  *)
    sed -n '2,30p' "$0"; exit 1 ;;
esac
