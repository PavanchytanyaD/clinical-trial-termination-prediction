# Explainer agent

The second part of the system in the project scoping document: for a
registered trial, the agent gives the model's risk of stopping early and
explains **why** the trial may stop, by citing similar past trials and the
reasons they recorded when they stopped.

- Data: only data version `20261115` of the data pipeline (24,235 trials
  registered in 2019), fetched by md5 from the DVC store in
  `gs://ctt-mlops-project-data`.
- Model: whatever the Vertex AI Model Registry calls `champion`, loaded
  with the model pipeline's own loader; the deployment picks it up
  automatically. Now the blend (registry version 8, test PR-AUC 0.513,
  ROC-AUC 0.796). The agent reproduces the model card's test metrics
  exactly. The evaluation below was run with the earlier champion,
  `xgboost_text` (test PR-AUC 0.467, ROC-AUC 0.784).
- Product: the web app and API are deployed as **TrialSight** on Cloud Run:
  https://ctt-agent-431597074609.us-central1.run.app
- Writer: Claude (`claude-opus-5-5`) through the Claude Agent SDK,
  orchestrated with LangGraph.
- `why_stopped` is never a model feature. It is the agent's reference data
  for past trials only, and the trial being explained never shows its own.

## Contents

1. [How it works](#how-it-works)
2. [Quick start](#quick-start)
3. [Example reports](#example-reports)
4. [Evaluation](#evaluation)
5. [Serving: API, Docker and tests](#serving-api-docker-and-tests)
6. [Deploying on Google Cloud](#deploying-on-google-cloud)
7. [Files](#files)
8. [Limits](#limits)

## How it works

```mermaid
flowchart LR
    L["load_trial<br/>design only, outcome hidden"] --> S["score_trial<br/>champion model"]
    S --> R["retrieve<br/>similar past trials"]
    R --> G["group_reasons<br/>themes of why_stopped"]
    G --> C["compare_design<br/>stopped vs completed"]
    C -->|weak evidence| D["decline"]
    C --> W["write_report<br/>Claude"]
    W --> V["review_draft<br/>Claude fact check"]
    V --> K["check_citations<br/>code"]
    K -->|failed, first time| W
    K -->|failed twice| P["repair<br/>drop unverified"]
    K -->|ok| O["render_report<br/>Markdown + HTML"]
    D --> O
    P --> O
```

One LangGraph node per step ([`agent/graph.py`](agent/graph.py)); the state
is a dict passed from node to node.

1. **load_trial** reads the trial from the data version and drops
   everything written after registration (`overall_status`, `why_stopped`).
2. **score_trial** scores it with the champion package
   ([`agent/scoring.py`](agent/scoring.py)): calibrated probability of
   stopping, risk band (low below 15%, moderate 15 to 30%, high 30% and
   above; the average past trial stopped 18.4% of the time), the model's flag
   (score at or above its threshold), and the design elements that push the
   score up or down (XGBoost per-trial SHAP contributions).
3. **retrieve** searches the trial index for similar past trials: the 40
   closest stopped trials with a recorded reason, the 60 closest completed
   trials, and the stop rate among the 100 closest finished trials. Ranking
   is BioBERT text similarity (title, summary, inclusion criteria) plus a
   small bonus for the same phase, a shared therapeutic area and the same
   sponsor class.
4. **group_reasons** sorts the recorded reasons of the 30 closest stopped
   trials into themes ([`agent/themes.py`](agent/themes.py)): enrollment,
   funding, sponsor decision, safety, efficacy, other, plus two very common
   ones for 2019 trials split out of "other": COVID-19 disruption and
   investigator, site or regulatory issues. Each theme's share among the
   similar trials is compared with its share among all stopped trials. It
   also picks the evidence list (the closest stopped trials plus examples of
   each main theme) and measures how strong the evidence is.
5. **compare_design** compares the trial's design (arms, eligibility
   criteria, age range, outcomes, masking, sponsor, collaborators and more)
   with the similar stopped and similar completed trials
   ([`agent/compare.py`](agent/compare.py)). A field is a risk factor when
   the two groups differ clearly and the trial sits on the stopped side.
   Enrollment and site counts are not used: the registry overwrites them
   when a trial stops.
6. **decline**: if fewer than 3 past stopped trials reach a text similarity
   of 0.30, the agent does not guess. The report keeps the risk score and
   says politely that there is not enough evidence. The writer can also
   decline on its own.
7. **write_report**: Claude gets one JSON evidence pack (the trial, the
   score, the themes, the design comparison, the evidence list with recorded
   reasons) and writes the summary, 1 to 3 likely reasons with quoted
   citations, risk factors and design suggestions
   ([`agent/prompts.py`](agent/prompts.py)).
8. **review_draft**: a second Claude call checks every sentence against the
   evidence pack and removes or fixes anything the pack does not support.
9. **check_citations** (code, [`agent/citations.py`](agent/citations.py)):
   every NCT id in the report must be a past trial in the index, in the
   evidence list and not the trial itself; every quote must be an exact part
   of that trial's recorded `why_stopped`; every likely reason must cite a
   trial. If the check fails, the writer runs once more with the list of
   problems. If it fails again, unverified citations are removed, so a
   report never shows a citation that did not pass.
10. **render_report** writes Markdown and HTML.

### The trial index

Built by [`agent/index.py`](agent/index.py) from the data version:
`studies.txt`, `sponsors.txt`, `conditions.txt` (AACT), the structured
features, the trial slices, the cleaned text (`text_all.jsonl`) and the
BioBERT vectors. All 24,235 trials are stored (any of them can be
explained); the 13,446 finished trials of the train and validation splits
(2,475 stopped) are the searchable past. The split is the model pipeline's
time split (oldest 60% train, next 20% validation, newest 20% test, by
registration date), so the test trials used in the evaluation are never in
the index.

Raw BioBERT vectors are nearly parallel (cosine about 0.9 between any two
trials), so the index subtracts the mean vector of the index before cosine
similarity: two unrelated trials then score about 0 and the 99th percentile
of random pairs is about 0.45.

One detail of data version `20261115`: `data/processed/text_all.jsonl` is
listed twice in its `dvc.lock`, as the `text` stage output (a 358 KB sample
from an earlier run) and as the input of the `embeddings` stage (the full
149 MB file the vectors were computed from). The agent takes the full one
([`agent/data.py`](agent/data.py)).

The index is about 180 MB and is cached in `Agent/.cache/` (not
committed). It is rebuilt from the data version in a few seconds once the
files are downloaded.

## Quick start

Python 3.11, Google application-default credentials with read access to the
bucket, and a Claude Code login on the machine (for the writer).

```bash
cd Agent
uv venv --python 3.11 .venv && source .venv/bin/activate
uv pip install -r requirements-dev.txt
```

```bash
python -m agent.index
```

Downloads data version `20261115` and the champion model into
`Agent/.cache/` (about 400 MB) and builds the index.

```bash
python -m agent.explain NCT04137159
```

Writes `reports/NCT04137159.md` and `.html` and prints the Markdown. Options:
`--out <folder>`, `--json` (also the report as JSON), `--show-outcome` (adds
the trial's recorded outcome at the end, for past and test trials only; the
agent never sees it). `AGENT_LLM=off` gives a code-only report without
Claude (top themes with their closest examples).

Settings are environment variables with an `AGENT_` prefix
([`agent/config.py`](agent/config.py)): `AGENT_DATA_VERSION`,
`AGENT_MODEL_URI`, `AGENT_CACHE_DIR`, `AGENT_CLAUDE_MODEL`,
`AGENT_MIN_SIMILARITY`, `AGENT_MIN_EVIDENCE`, `AGENT_LLM`, `AGENT_REVIEW`.

## Example reports

Real test-split trials (registered late in 2019, never in the index), with
their recorded outcome added at the end for comparison:

| Trial | Outcome (hidden from the agent) | Risk | What the report shows |
|---|---|---|---|
| [NCT04199754](reports/examples/NCT04199754.md) ([HTML](reports/examples/NCT04199754.html)) | terminated: "Slow accrual rate due to national contrast shortage" | 64%, high | early phase 1 academic imaging pilot; likely reasons enrollment, investigator or site issues, funding, each with quoted past trials; 8/8 citations verified |
| [NCT04144426](reports/examples/NCT04144426.md) ([HTML](reports/examples/NCT04144426.html)) | completed | 2%, low | low risk, not flagged; shown as watch-outs (COVID-19, enrollment, investigator changes) from similar trials; 11/11 citations verified |
| [NCT04163679](reports/examples/NCT04163679.md) ([HTML](reports/examples/NCT04163679.html)) | withdrawn: "Enrollment issues" | 9%, low | the agent declines: too few close past stopped trials, so it gives the score and no reasons |

Each folder also has the report as JSON. The 46 reports written during the
evaluation are in [`eval/results/reports/`](eval/results/reports).

## Evaluation

```bash
python -m agent.evaluate --n-stopped 40 --n-completed 10 --workers 4
```

[`agent/evaluate.py`](agent/evaluate.py) samples a gold set from the test
split (the newest 20% of finished trials, never in the index): 40 stopped
trials with a recorded reason and 10 completed trials (seed 7). The stopped
trials' `why_stopped` is hidden from the agent and used only for scoring.
The 8 trials used while tuning the prompts (seed 2026, in
[`eval/dev/`](eval/dev)) are left out. Writer and judges are
`claude-opus-5-5`.

Results ([`eval/results/summary.md`](eval/results/summary.md), per trial in
[`results.jsonl`](eval/results/results.jsonl)):

| Metric (scoping target) | Result | 95% interval | Met |
|---|---|---|---|
| Citation validity, code check (98%) | **100.0%** (393 citations in 46 reports) | 99% to 100% | yes |
| Grounding, Claude judge (90%) | **100.0%** of reports have every claim supported (46 reports) | 92% to 100% | yes |
| Reason match, Claude judge (70%) | **70.3%** (37 stopped trials; top-1 35.1%) | 54% to 82% | yes, just |

- **Declines**: 4 of 50 trials (8%), 3 stopped and 1 completed.
  Counting the declined stopped trials as misses, reason match is
  65.0%.
- **Citations** passed on the writer's first attempt in every report; the
  retry and repair paths were not needed (they are covered by the tests).
- **Grounding** before the `review_draft` step was added: on the 8 tuning
  trials, claim-level support was about 96% but only 29% of reports had
  every claim supported (typical slips: a detail about a cited trial that
  its fields do not show, a misread theme ranking). The review step fixed
  this on the tuning trials and on the gold set.
- **Reason match**: a first judge prompt was lenient (it accepted, for
  example, "budget issues" as a sponsor decision) and gave
  81.1%. The reported number uses a
  stricter prompt (`match-v2-strict`: the predicted reason must name the
  same kind of cause), re-run on the same reports with
  `python -m agent.evaluate --rejudge`. It sits right at the target with a
  wide interval, so it should be read as "about 70%", not as a clear pass.
- **Is retrieval better than guessing the common reasons?** A code-only
  check on all 622 stopped test trials with a recorded reason (no
  Claude): the top 3 themes of a trial's similar past stopped trials (the
  ranking the writer gets) include a theme of its recorded reason
  73.5% of the time (70%
  to 77%), against 59.2%
  for always predicting the 3 most common themes (top 1:
  40.8% vs 29.1%). On the
  40-trial gold sample the baseline happens to do better
  (70.3% vs the agent's
  64.9%), which shows how noisy a 40-trial
  sample is.
- Time: about one minute per report (writer and review), four Claude calls
  per evaluated trial with the two judges.

## Serving: API, Docker and tests

### API

[`agent/service.py`](agent/service.py) (FastAPI):

- `GET /health`: data version, model run, index size, whether Claude is on.
- `POST /explain` with `{"nct_id": "NCT04137159", "format": "json"}`;
  `format` is `json` (report, Markdown and HTML), `markdown` or `html`.
  Unknown ids give 404, malformed ids 422, and 503 if Claude is not
  reachable.

- Any NCT number works. A trial that is not in the data version is fetched
  from the ClinicalTrials.gov API v2 ([`agent/ctgov.py`](agent/ctgov.py)):
  its JSON is mapped onto one-row AACT tables, and the data pipeline's own
  code (`src/features/structured_features.py`, `text_cleaning.py`) builds
  the 155 design features and the six cleaned text fields. BioBERT runs on
  the CPU in a worker process ([`agent/textvec.py`](agent/textvec.py), same
  model and windows as the embeddings stage). The model saw only 2019
  registrations, so a trial's registration year is set to 2019 and its
  start keeps its distance from registration. `score.feature_source` says
  where the inputs came from.
- Checked on trials of the data version fetched from the API: the 155
  features are identical on 250 of 250, the text vectors have cosine 1.000
  (outcomes 0.995 at worst, because the API lists outcomes in another
  order), and the probability differs by at most 0.014. BioBERT takes about
  1 s a trial on 2 CPU threads.
- `GET /api/browse?q=`, `GET /api/live/{nct_id}`: search the trials of the
  data version (NCT number, NCT range such as `NCT04100000-NCT04100500`, or
  keywords), score any trial now.
- A trial that is not registered: `GET /api/draft/form` (the form: every
  model input, with the real category values), `GET
  /api/draft/prefill/{nct_id}` (a registered trial's values, from the same
  API record the NCT lookup uses), `POST /api/draft/score` (score the form)
  and `POST /api/draft/pdf` (a protocol PDF as the request body; Claude
  fills only what the document states, every value checked against a
  verbatim quote; 10 a day per account, 5 MB, 40 pages, not stored). The
  form is reshaped into the same AACT-style tables as an API record
  ([`agent/draft.py`](agent/draft.py)) and goes through the same feature
  code, so a registered trial typed in scores exactly as its NCT lookup
  (checked on 246 trials: identical features and text). The agent can
  explain a typed-in trial too (the draft travels with the request); its
  report is not saved.
- `GET /api/join?cond=&loc=&status=&page=`: trials taking participants,
  from the ClinicalTrials.gov API (cached for five minutes).
- `POST /api/auth/signup`, `/signin`, `/signout`, `/password` and
  `GET /api/auth/me`: email and password accounts for the web page.

```bash
uvicorn agent.service:app --port 8080
```

### Accounts

The web page has sign-up, sign-in and sign-out (`/signup`, `/signin`,
`/account`), with no email sending and no third-party login. Signed-out
visitors see only the landing page and `/about`; every data endpoint needs
a session. `/health` stays public, and `/api/score`, `/api/trials`,
`/predict` and `/api/meta` also accept the access code in `X-Access-Code`
(the deploy check uses it). A live Claude run needs a session and the
access code.

- [`agent/users.py`](agent/users.py): one JSON file per account in
  `AGENT_USERS_DIR` (on Cloud Run the bucket folder `agent/users/`, mounted
  at `/users`), passwords hashed with scrypt and a per-account salt, and a
  signed session cookie (HttpOnly, Secure, SameSite=Lax) keyed by
  `AGENT_SESSION_SECRET` (Secret Manager `agent-session-key`; local runs
  without it use a random key per process).
- Sign-in is rate limited per address and per email; sign-up per address.
- A forgotten password is reset by the team, who then send the new
  password to the person directly:

```bash
AGENT_USERS_DIR=gs://ctt-mlops-project-data/agent/users python -m agent.users reset someone@example.org
```

  (`list` and `delete <email>` also work.) A reset signs out the account's
  old sessions.

```bash
curl -s localhost:8080/explain -H 'content-type: application/json' -d '{"nct_id": "NCT04137159", "format": "markdown"}'
```

### Tests

```bash
python -m pytest -q tests
```

The tests use a tiny hand-made index in a temporary folder and a stubbed
Claude, so they need no network and no login: theme rules, citation checks,
the design comparison, every path of the graph (pass, retry, repair, review,
decline, code-only, outcome hidden from the writer) and the API. Three more
tests run on the real data version when the local cache exists (splits
match the model pipeline, the champion reproduces its test PR-AUC, the graph
on a real trial).

### Docker

```bash
Agent/build_image.sh
```

Run from the repository root. The script copies only `Agent/agent/`,
`Agent/requirements.txt` and the model pipeline's package loader
(`Model-Pipeline/model_pipeline/`, used read-only) into a temporary build
context, so the 400 MB data cache never goes to Docker. With BuildKit,
`docker build -f Agent/Dockerfile -t ctt-agent .` does the same through
`Agent/Dockerfile.dockerignore`.

```bash
docker run --rm -p 8080:8080 -v "$PWD/Agent/.cache:/data" -e CLAUDE_CODE_OAUTH_TOKEN ctt-agent
```

The container reads the data version, index and model from `/data`.
Without a mounted cache it downloads them from the bucket at start-up
(needs Google credentials) and builds the index.

Checked locally once (image `ctt-agent`, 1.8 GB, Python 3.11 slim):
`/health` answers, `POST /explain` returns a code-only report in about
0.2 s with `AGENT_LLM=off`, unknown ids give 404, and without a Claude
token `/explain` returns 503 right away (the engine reports "Not logged
in"). The full Claude path was run through the CLI and the evaluation on
the Mac; inside the container it needs the token described below.

### How Claude logs in

The Claude Agent SDK runs the Claude Code engine that ships inside the
Python package. It uses whatever login it finds:

- **On a developer Mac**: the Claude Code login of the user (kept in the
  macOS keychain). Nothing to configure; this is how the CLI and the
  evaluation ran.
- **In a container**: the keychain is not there, so give it a token through
  an environment variable:
  - `CLAUDE_CODE_OAUTH_TOKEN`: a long-lived token for a Claude subscription,
    made once with `claude setup-token` on a machine where you are logged
    in. Usage counts against that subscription's limits.
  - or `ANTHROPIC_API_KEY`: an API key from the Claude Console (billed per
    token). This is the better choice for a shared production service.
- `HOME` must be writable (the engine keeps session files there); the image
  sets `HOME=/home/app`.
- With neither variable set, `/health` still works and `/explain` returns
  503; `AGENT_LLM=off` serves code-only reports instead.

## Deploying on Google Cloud

Deployed on Cloud Run: https://ctt-agent-431597074609.us-central1.run.app.
`Agent/deploy.sh all` deploys the registry's champion model with the agent
(cache, image, Cloud Run, verification); CI redeploys on agent changes and
new champions, and `agent/monitor.py` checks the deployed model for decay
and data shift every week. The full guide, with setup from a fresh machine,
CI/CD, monitoring, alerts and rollback: [DEPLOYMENT.md](../DEPLOYMENT.md).

Gemini on Vertex AI is the scoping document's planned model; this build
uses Claude as asked. Only [`agent/llm.py`](agent/llm.py) talks to the
model, so changing the provider means changing that one file.

## Files

| Path | What it does |
|---|---|
| [`agent/config.py`](agent/config.py) | settings (data version, model, cache, thresholds) |
| [`agent/data.py`](agent/data.py) | downloads the data version by md5 from the DVC store, and the model |
| [`agent/index.py`](agent/index.py) | builds and searches the trial index |
| [`agent/themes.py`](agent/themes.py) | stop-reason themes (keyword rules) |
| [`agent/scoring.py`](agent/scoring.py) | champion model score, band and drivers |
| [`agent/compare.py`](agent/compare.py) | design comparison with similar trials |
| [`agent/prompts.py`](agent/prompts.py) | writer, reviewer and judge prompts and schemas |
| [`agent/llm.py`](agent/llm.py) | Claude calls through the Agent SDK |
| [`agent/citations.py`](agent/citations.py) | citation check in code |
| [`agent/graph.py`](agent/graph.py) | the LangGraph graph |
| [`agent/report.py`](agent/report.py) | Markdown and HTML rendering |
| [`agent/runner.py`](agent/runner.py), [`agent/explain.py`](agent/explain.py) | running the graph, the CLI |
| [`agent/evaluate.py`](agent/evaluate.py) | evaluation against the scoping targets |
| [`agent/service.py`](agent/service.py) | FastAPI service |
| [`agent/users.py`](agent/users.py), [`agent/accounts.py`](agent/accounts.py) | accounts, session cookie, admin CLI; the sign-in routes and the login gate |
| [`agent/draft.py`](agent/draft.py), [`agent/pdfread.py`](agent/pdfread.py) | trials typed in on the page; prefill from a protocol PDF |
| [`agent/ctgov.py`](agent/ctgov.py), [`agent/textvec.py`](agent/textvec.py) | any trial from the ClinicalTrials.gov API: features with the pipeline's code, BioBERT on the CPU; the "Find a trial" search |
| [`tests/`](tests) | pytest suite (Claude stubbed) |
| [`eval/`](eval) | gold sets, per-trial results, summaries and the evaluated reports |
| [`reports/examples/`](reports/examples) | example reports (Markdown and HTML) |

## Limits

- **Recorded reasons are short and often vague** ("sponsor decision",
  "administrative reasons"). Many 2019 trials stopped because of COVID-19,
  which no design change prevents. The agent can only point to what similar
  trials recorded; it does not diagnose the trial.
- **Similarity is text similarity** of title, summary and inclusion
  criteria (BioBERT, not fine-tuned), with small structured bonuses. Some
  neighbours share wording more than design.
- **Design comparison groups are small** (tens of trials), so risk factors
  are signals to discuss, not proven causes.
- **The judges are Claude too** (the same model family as the writer and
  reviewer), which can be lenient on its own style of reasoning. The
  citation check, the theme-level check and the baseline in the evaluation
  are code and do not have this problem.
- **The evaluation sample is 40 stopped and 10 completed trials** because
  each trial needs four Claude calls on a subscription login; the
  intervals in the evaluation table show how much the numbers could move.
  Reason match in particular is at the target, not clearly above it.
