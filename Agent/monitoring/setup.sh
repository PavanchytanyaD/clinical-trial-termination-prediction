#!/usr/bin/env bash
# One-time Cloud Monitoring setup for the deployed agent and model
# (safe to run again: existing pieces are kept and reported).
#
#   ALERT_EMAIL=you@example.com Agent/monitoring/setup.sh
#
# Creates:
#   - an email notification channel per address in ALERT_EMAIL
#     (comma-separated);
#   - log-based metrics: agent_predictions (served predictions, by
#     endpoint), agent_prediction_probability (their distribution) and
#     agent_claude_failures;
#   - an uptime check on the service's /health;
#   - alert policies (policies/*.json): service down, server errors,
#     Claude failing, retraining needed (from the weekly model monitor);
#   - the dashboard (dashboard.json): traffic, latency, predictions and
#     their distribution, Claude failures, model quality over time, data
#     shift, retraining flag and instances.
# The model-quality and data-shift charts fill in once agent/monitor.py
# has run (CI: the model-monitor workflow); run it once before this script
# so the retraining policy finds its metric.
set -euo pipefail
cd "$(dirname "$0")"

PROJECT="${PROJECT:-ctt-mlops-project}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-ctt-agent}"
: "${ALERT_EMAIL:?set ALERT_EMAIL to the address(es) that get alerts}"
gc() { gcloud --project "${PROJECT}" "$@"; }

# notification channels
channels=()
IFS=',' read -ra emails <<< "${ALERT_EMAIL}"
for email in "${emails[@]}"; do
  email="$(echo "${email}" | tr -d ' ')"
  [ -n "${email}" ] || continue
  id="$(gc beta monitoring channels list \
          --filter "type=\"email\" AND labels.email_address=\"${email}\"" \
          --format 'value(name)' | head -1)"
  if [ -z "${id}" ]; then
    id="$(gc beta monitoring channels create --type email \
            --display-name "ctt alerts (${email%%@*})" \
            --channel-labels "email_address=${email}" --format 'value(name)')"
    echo "email channel created"
  fi
  channels+=("${id}")
done

# log-based metrics
log_metric() {  # name, then the create arguments
  local name="$1"; shift
  if gc logging metrics describe "${name}" >/dev/null 2>&1; then
    echo "log metric ${name}: exists"
  else
    gc logging metrics create "${name}" "$@" >/dev/null
    echo "log metric ${name}: created"
  fi
}
log_metric agent_predictions --config-from-file metric-predictions.yaml
log_metric agent_prediction_probability --config-from-file metric-probability.yaml
log_metric agent_claude_failures \
  --description "Failed Claude calls in the ctt-agent service" \
  --log-filter "resource.type=\"cloud_run_revision\" AND resource.labels.service_name=\"${SERVICE}\" AND textPayload:\"Claude call failed\""

# uptime check on /health
url="$(gc run services describe "${SERVICE}" --region "${REGION}" --format 'value(status.url)')"
host="${url#https://}"
check="$(gc monitoring uptime list-configs --filter "displayName=\"${SERVICE} health\"" \
           --format 'value(name)' | head -1)"
if [ -z "${check}" ]; then
  gc monitoring uptime create "${SERVICE} health" --resource-type uptime-url \
    --resource-labels "host=${host},project_id=${PROJECT}" \
    --protocol https --path /health --period 15 --timeout 60 \
    --matcher-content '"status":"ok"' --matcher-type contains-string >/dev/null
  check="$(gc monitoring uptime list-configs --filter "displayName=\"${SERVICE} health\"" \
             --format 'value(name)' | head -1)"
  echo "uptime check created"
fi
check_id="${check##*/}"

# alert policies, with the channels and the uptime check filled in
for file in policies/*.json; do
  name="$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["displayName"])' "${file}")"
  if [ -n "$(gc monitoring policies list --filter "displayName=\"${name}\"" --format 'value(name)')" ]; then
    echo "policy '${name}': exists"
    continue
  fi
  tmp="$(mktemp)"
  python3 - "${file}" "${check_id}" "${channels[@]}" > "${tmp}" <<'EOF'
import json, sys
policy = json.load(open(sys.argv[1]))
text = json.dumps(policy).replace("__CHECK_ID__", sys.argv[2])
policy = json.loads(text)
policy["notificationChannels"] = sys.argv[3:]
print(json.dumps(policy))
EOF
  gc monitoring policies create --policy-from-file "${tmp}" >/dev/null
  rm -f "${tmp}"
  echo "policy '${name}': created"
done

# dashboard
name="$(python3 -c 'import json; print(json.load(open("dashboard.json"))["displayName"])')"
if [ -n "$(gc monitoring dashboards list --filter "displayName=\"${name}\"" --format 'value(name)')" ]; then
  echo "dashboard '${name}': exists (delete it to recreate from dashboard.json)"
else
  gc monitoring dashboards create --config-from-file dashboard.json >/dev/null
  echo "dashboard '${name}': created"
fi
echo "https://console.cloud.google.com/monitoring/dashboards?project=${PROJECT}"
