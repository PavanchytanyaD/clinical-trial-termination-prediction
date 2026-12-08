# Model deployment

How the trained model and the explainer agent are deployed, kept up to date
and monitored, and how to replicate all of it in a fresh Google Cloud
project.

**Live service:** https://ctt-agent-431597074609.us-central1.run.app
(web page, `/health`, `/api/score/{nct_id}`, `/predict`, `/docs`).

## Contents

1. [What is deployed, and where](#1-what-is-deployed-and-where)
2. [Set up a fresh environment](#2-set-up-a-fresh-environment)
3. [Deploy](#3-deploy)
4. [Verify the deployment](#4-verify-the-deployment)
5. [CI/CD: automatic redeployment](#5-cicd-automatic-redeployment)
6. [Model monitoring and automatic retraining](#6-model-monitoring-and-automatic-retraining)
7. [Logs, alerts and the dashboard](#7-logs-alerts-and-the-dashboard)
8. [Rollback, costs and teardown](#8-rollback-costs-and-teardown)

## 1. What is deployed, and where

Cloud deployment on **Google Cloud Platform**, served by **Cloud Run**.

| Piece | Service | Name |
|---|---|---|
| Model versions and the `champion` alias | Vertex AI Model Registry | `ctt-termination-model` |
| Model packages, data versions, agent caches, reports, predictions, monitoring reports | Cloud Storage | `gs://ctt-mlops-project-data` |
| Image builds | Cloud Build | `Agent/cloudbuild.yaml` |
| Images | Artifact Registry | `us-central1-docker.pkg.dev/ctt-mlops-project/ctt-images/agent` |
| Serving (model + agent + web page) | Cloud Run | `ctt-agent` (us-central1) |
| Claude token, report access code, sign-in cookie key | Secret Manager | `claude-oauth-token`, `agent-passcode`, `agent-session-key` |
| Logs, metrics, uptime check, alerts, dashboard | Cloud Logging and Cloud Monitoring | `Agent/monitoring/` |
| CI/CD | GitHub Actions with Workload Identity Federation | `.github/workflows/` |

```
 model-pipeline (Vertex AI) ──registers──> Model Registry  "champion" = best version
                                               │
 agent-deploy workflow / Agent/deploy.sh all   │ reads the champion
   1 cache: data version + trial index + model package  -> gs://.../agent/cache/
   2 image: Cloud Build bakes the cache into the image  -> Artifact Registry
   3 deploy: Cloud Run service ctt-agent (secrets from Secret Manager,
             reports and predictions on a bucket volume)
   4 verify: /health reports the champion, one trial scored through the API
                                               │
 users ──HTTPS──> Cloud Run: web page, /api/score, /predict, report writing (Claude)
                                               │ logs every prediction
 model-monitor workflow (weekly) ── decay / drift ── over threshold? ──> model-pipeline (retrain)
```

The image holds everything the service needs (agent code, model package,
the BioBERT trial index of the data version the model was trained on), so
an instance starts in a few seconds and never downloads data. The model
and the agent are tied together only through the registry: deploying always
means "deploy whatever is champion now".

## 2. Set up a fresh environment

On a clean machine you need git, Python 3.11 and the Google Cloud SDK.

```bash
# macOS (Homebrew); on Linux use your package manager or the SDK installer
brew install git python@3.11 google-cloud-sdk
git clone https://github.com/PavanchytanyaD/clinical-trial-termination-prediction.git
cd clinical-trial-termination-prediction
python3.11 -m venv .venv && source .venv/bin/activate
pip install -r Agent/requirements-dev.txt
```

Sign in and pick the project:

```bash
gcloud auth login
gcloud auth application-default login
gcloud config set project ctt-mlops-project     # or your own project
```

**In your own project** (skip on ours, it is done): enable the APIs, create
the bucket and the image repository, run the data and model pipelines once
(see `README.md` and `Model-Pipeline/README.md`) so the registry has a
champion, then set `PROJECT=<your project>` and `BUCKET=<your bucket>` for
the commands below.

```bash
gcloud services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com aiplatform.googleapis.com \
  secretmanager.googleapis.com monitoring.googleapis.com \
  logging.googleapis.com storage.googleapis.com iamcredentials.googleapis.com
```

**Permissions.** The person or CI account that deploys needs:
`roles/cloudbuild.builds.editor`, `roles/artifactregistry.writer`,
`roles/storage.objectAdmin` on the bucket, `roles/aiplatform.user` (read the
registry), `roles/run.admin`, `roles/iam.serviceAccountUser` (to run the
service as `agent-sa`) and, for the monitor, `roles/monitoring.metricWriter`.
CI signs in as `cicd-sa@ctt-mlops-project.iam.gserviceaccount.com` through
Workload Identity Federation (no keys); the pool and provider are set up
as described in `Model-Pipeline/docs/SETUP.md`.

**One-time service setup** (service account `agent-sa`, the access code for
writing new reports, the key that signs sign-in cookies, bucket and secret
access). The deploy reads `agent-session-key`, so run this before the
first deploy that has accounts:

```bash
Agent/deploy.sh secrets
```

**The Claude login for the report writer.** On a machine logged in to
Claude, run `claude setup-token`; it prints a long-lived token for the same
subscription. Store it without it touching a file or the shell history:

```bash
read -s T && printf '%s' "$T" | gcloud secrets create claude-oauth-token \
  --data-file=- --project ctt-mlops-project; unset T
Agent/deploy.sh secrets        # gives agent-sa access to it
```

(`gcloud secrets versions add claude-oauth-token --data-file=-` replaces it
later.) Without the token the service still scores trials and shows saved
reports; only writing new reports needs Claude.

## 3. Deploy

One command does the whole deployment, the same one CI runs:

```bash
Agent/deploy.sh all
```

1. **champion**: reads the version with the `champion` alias from the
   Vertex AI Model Registry, with its package (`artifactUri`), run id and
   data version (`labels.data_snapshot`).
2. **cache**: if `gs://ctt-mlops-project-data/agent/cache/<data>-<run>.tar.gz`
   is missing, downloads that data version from the DVC store, builds the
   trial index (`python -m agent.index`), copies the model package and
   uploads the archive.
3. **image**: Cloud Build builds `Agent/Dockerfile` and bakes the cache in
   (`Agent/Dockerfile.cloud`); the image is tagged `<git sha>-v<registry
   version>` and `latest`.
4. **deploy**: `gcloud run deploy ctt-agent` with that exact image (2 CPU,
   4 GiB, scales 0 to 2), the secrets, and two bucket folders mounted
   (`agent/reports/`, `agent/predictions/`); the revision is labelled with
   the model and data version.
5. **verify**: waits until `/health` reports the champion's run id, then
   scores one trial through `/api/score`. A failure exits non-zero.

Each step can be run alone (`Agent/deploy.sh champion|cache|image|deploy|verify`),
and `Agent/deploy.sh status` shows the serving revision, image and model.
Output of a real run:

```
[deploy] champion run-20261201-170759 (version 3), data 20261115
[deploy] building the cache 20261115-run-20261201-170759 (data version, index, model)
[deploy] building .../ctt-images/agent:<sha>-v3
[deploy] deploying .../ctt-images/agent:<sha>-v3 to ctt-agent
[deploy] healthy: {"status":"ok","data_version":"20261115","model_run":"run-20261201-170759","model_version":"3",...}
[deploy] inference check: {"nct_id":"NCT...","probability":...,"band":...}
```

## 4. Verify the deployment

```bash
URL=$(Agent/deploy.sh url)
curl -s $URL/health
curl -s $URL/api/score/NCT04199754
curl -s -X POST $URL/predict -H 'Content-Type: application/json' \
  -d '{"instances": ["NCT04199754", "NCT04169360"]}'
```

`/health` names the model run, registry version, package and data version
being served. `/api/score/{nct_id}` and `/predict` return the model's raw
score, threshold, flag, calibrated probability of stopping, risk band and
the design features that push the score up or down. The trials served are
the data version's trials (the test split, registered October to December
2019, is what the page lists). Open `$URL` in a browser for the web page:
pick an example trial to read its report, or type an NCT number; writing a
new report needs the access code (`gcloud secrets versions access latest
--secret agent-passcode`). Everything but the landing page, `/about` and
`/health` needs a signed-in account; scripts and the deploy check call
`/api/score`, `/api/trials` and `/predict` with the access code in the
`X-Access-Code` header (so CI's `cicd-sa` needs
`roles/secretmanager.secretAccessor` on `agent-passcode`; `Agent/deploy.sh
secrets` grants it). Accounts made on the page live in
`gs://ctt-mlops-project-data/agent/users/`; signing in unlocks scoring any
trial of the data version, and `python -m agent.users reset <email>` (with
`AGENT_USERS_DIR` set to that folder) resets a password. `$URL/docs` has
the API reference.

## 5. CI/CD: automatic redeployment

| Workflow | When | What |
|---|---|---|
| `ci.yml` | every push | data pipeline lint and tests |
| `model-pipeline.yml` | push to `Model-Pipeline/**` on main, by hand, or started by the monitor | tests, then the Vertex AI pipeline: pull the data version, train, validate, bias check, select, test, register; promotes the new version to `champion` only if its test PR-AUC beats the current champion's on the same rows |
| `agent-deploy.yml` | push to `Agent/**` on main; **when `model-pipeline` finishes on main**; by hand | agent tests, then `Agent/deploy.sh all`; after a model-pipeline run it deploys only if the champion changed (a model that was not better leaves production as it is); emails the result |
| `model-monitor.yml` | every Monday 13:00 UTC; by hand | `python -m agent.monitor --trigger` (section 6); starts `model-pipeline` when a threshold is crossed; emails |

So a new model version reaches production with no manual step: a push (or
the monitor) runs the model pipeline, the registry promotes the better
model, and `agent-deploy` deploys it and checks it.

## 6. Model monitoring and automatic retraining

`Agent/agent/monitor.py`, run weekly by `model-monitor.yml`, on real data
from the bucket:

- **Model decay.** The model the service is serving (read from its
  `/health`) scores the test split of the newest data version: the most
  recently registered trials that have finished, so their outcome is known.
  PR-AUC, ROC-AUC, precision, recall and F1 are compared with the model
  card's test metrics. Predictions the service logged whose trials have
  since finished are scored the same way once there are enough.
- **Data shift.** The population stability index (PSI) of each of the 148
  structured model features and of the model score, newest test split
  against the test split of the data version the model was validated on;
  served predictions' scores against the same reference.
- **Thresholds** (`Agent/monitoring/thresholds.yaml`): retrain if test
  PR-AUC or ROC-AUC fell more than 0.05 (with at least 200 finished trials
  to judge), if more than 10% of features have PSI above 0.2, or if the
  score PSI is above 0.2.
- **Action.** The report goes to
  `gs://ctt-mlops-project-data/agent/monitoring/` (`history/` and
  `latest.json`), the numbers to Cloud Monitoring
  (`custom.googleapis.com/ctt/model/*`). If retraining is needed, the job
  starts `model-pipeline.yml` on the newest data version and emails the
  reasons. The pipeline pulls that data, retrains, validates and tests;
  the registry promotes the new model only if it is better; `agent-deploy`
  then deploys it, or keeps the current model.

Run it by hand:

```bash
cd Agent
python -m agent.monitor --service-url "$(./deploy.sh url)"          # check + report
python -m agent.monitor --data-version 20261025 --no-upload          # another snapshot, local only
```

Results on our data versions (deployed model `run-20261201-170759`,
trained on `20261115`):

| Data version checked | PR-AUC | ROC-AUC | Features shifted | Score PSI | Decision |
|---|---|---|---|---|---|
| 20261115 (current) | 0.467 | 0.784 | 0 of 148 | 0.00 | healthy |
| 20261025 (early snapshot, 71 finished test trials) | 0.286 | 0.561 | 64 of 148 | 1.68 | retrain (data shift); decay not judged, too few trials |

## 7. Logs, alerts and the dashboard

- **Logs.** Cloud Run keeps the service's logs (requests, agent steps,
  Claude errors). Every prediction is one structured log line
  (`jsonPayload.message="prediction"`, with the trial, score, probability,
  model run and endpoint) and one JSON file in
  `gs://ctt-mlops-project-data/agent/predictions/<date>/`. Cloud Build and
  GitHub Actions keep the build and deployment logs; each deployment's
  steps are in the run's summary.
- **Monitoring setup** (once): `ALERT_EMAIL=you@example.com
  Agent/monitoring/setup.sh` creates the email channel, the log-based
  metrics (`agent_predictions`, `agent_prediction_probability`,
  `agent_claude_failures`), an uptime check on `/health` every 15 minutes,
  four alert policies (service down, server errors, Claude failing,
  retraining needed) and the dashboard **ctt-agent: service and model**:
  traffic by response class, latency, predictions served and their
  probability distribution, Claude failures, model quality over time, data
  shift (PSI), the retraining flag and instance count.

## 8. Rollback, costs and teardown

- **Roll back the service** to the previous revision:
  `gcloud run services update-traffic ctt-agent --region us-central1 --to-revisions <REVISION>=100`
  (`gcloud run revisions list --service ctt-agent --region us-central1`).
- **Roll back the model**: move the champion alias back
  (`python -m model_pipeline.registry rollback --version N` in
  `Model-Pipeline/`), then run `agent-deploy` by hand, or deploy a given
  package directly:
  `MODEL_URI=gs://.../models/<run> DATA_VERSION=<version> MODEL_VERSION=N Agent/deploy.sh all`.
- **Costs.** Cloud Run scales to zero (`--min-instances 0`), so an idle
  service costs almost nothing; the first request after idling takes about
  5 seconds. Each image build is about 3 minutes of Cloud Build.
- **Teardown:** `Agent/deploy.sh delete`.
