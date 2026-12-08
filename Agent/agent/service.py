"""HTTP service for the explainer agent, with its web page.

Public:
    GET  /                       the landing page (signed out) or the app
    GET  /about, /signin, ...    the About and account pages
    GET  /health                 data version, model run, index size, Claude on
    POST /api/auth/...           sign-up, sign-in, sign-out (agent/accounts)

Signed in, or with the access code in X-Access-Code (machines: deploy
checks, scripts):
    GET  /api/meta               service info and the agent's evaluation
    GET  /api/trials?q=&limit=   finished trials with saved reports first
    GET  /api/score/{nct_id}     the model's stop-risk score only (no Claude)
    POST /predict                {"instances": ["NCT04137159", ...]} -> scores

Signed in:
    GET  /api/report/{nct_id}    a saved report, if there is one
    GET  /api/browse?q=          trials of the data version, searched by NCT
                                 number, keyword or NCT range, scored now
    GET  /api/live/{nct_id}      score any trial now, with its details
    GET  /api/outcome/{nct_id}, /api/enrollment/{nct_id}
    GET  /api/join?cond=&loc=    recruiting trials (ClinicalTrials.gov API)
    POST /api/explain/stream     run the agent, streamed as server-sent events
                                 (also needs the access code)

Access code only:
    POST /explain                {"nct_id": "NCT04137159", "format": "json"}
                                 format "json" (default): report, markdown
                                 and html; "markdown" or "html": text only

Any NCT number works: a trial that is not in the data version is fetched
from the ClinicalTrials.gov API v2 and its model inputs are rebuilt with the
data pipeline's own feature code (agent/ctgov.py), with BioBERT text
vectors computed on the CPU (agent/textvec.py). The JSON says where the
inputs came from in score.feature_source.

Reports are saved once written (Agent/library/ holds the ones shipped with
the image, AGENT_REPORTS_DIR the ones written since), so opening a trial a
second time costs no Claude call. If AGENT_PASSCODE is set, writing a new
report needs that code in the X-Access-Code header. Everything but the
landing, About and account pages needs a signed-in account
(agent/users.py); signing in does not unlock Claude.

Every score the service returns is logged for model monitoring
(agent/monitor.py): one JSON line on stdout (Cloud Logging) and, if
AGENT_PREDICTIONS_DIR is set, one JSON file per prediction in that folder
(on Cloud Run, a bucket folder: gs://<bucket>/agent/predictions/).

Run locally:

    uvicorn agent.service:app --port 8080

The index and the model are loaded once at start-up (downloaded from the
bucket first if the cache is empty). PORT is read by `python -m
agent.service` (Cloud Run sets it).
"""

import asyncio
import json
import logging
import os
import re
import threading
import time
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import (FileResponse, HTMLResponse, PlainTextResponse,
                               StreamingResponse)
from fastapi.staticfiles import StaticFiles
import pandas as pd
from pydantic import BaseModel, Field

from agent import (accounts, config, ctgov, draft as drafts, llm, pdfread,
                   textvec, users)

logger = logging.getLogger("service")
NCT_RE = re.compile(r"^NCT\d{8}$")
# An NCT range for /api/browse: "NCT04100000-NCT04110000" or "04100000 to
# 04110000".
RANGE_RE = re.compile(r"^(?:NCT)?(\d{1,8})\s*(?:-|–|to|\.\.)\s*(?:NCT)?(\d{1,8})$",
                      re.I)
# A trial fetched from the registry is fetched again after this long.
LIVE_TTL = 3600
# Most trials /predict looks up in the registry in one request.
PREDICT_LOOKUPS = 10
JOIN_STATUSES = {"recruiting": ("RECRUITING",),
                 "open": ("RECRUITING", "NOT_YET_RECRUITING",
                          "ENROLLING_BY_INVITATION"),
                 "not_yet": ("NOT_YET_RECRUITING",)}
# Design fields shown with a live score.
DETAIL_FIELDS = ("n_arms", "allocation_randomized", "masking_none",
                 "n_masked_roles", "primary_purpose_treatment", "has_dmc",
                 "min_age_years", "max_age_years", "healthy_volunteers",
                 "n_inclusion", "n_exclusion", "n_primary_outcomes",
                 "n_secondary_outcomes", "n_conditions", "n_interventions",
                 "n_arms_missing", "masking_missing", "min_age_years_missing",
                 "max_age_years_missing")
# Statuses under which ClinicalTrials.gov lists a study as taking people.
OPEN_STATUSES = {"RECRUITING", "NOT_YET_RECRUITING",
                 "ENROLLING_BY_INVITATION", "AVAILABLE"}
WEB_DIR = config.AGENT_ROOT / "web"
LIBRARY_DIR = Path(os.environ.get("AGENT_LIBRARY_DIR",
                                  config.AGENT_ROOT / "library"))
EVAL_SUMMARY = config.AGENT_ROOT / "eval" / "results" / "summary.json"

# What each graph node is called on the page while it runs.
STEPS = {
    "load_trial": "Reading the trial design",
    "score_trial": "Scoring the stop risk",
    "retrieve": "Finding similar past trials",
    "group_reasons": "Grouping their stop reasons",
    "compare_design": "Comparing the designs",
    "decline": "Too little close evidence",
    "write_report": "Writing the explanation",
    "code_writer": "Writing the explanation",
    "review_draft": "Checking it against the evidence",
    "check_citations": "Checking every citation",
    "repair": "Removing unsupported claims",
    "render_report": "Finishing the report",
}


class ExplainRequest(BaseModel):
    """Body of POST /explain: the trial and the format of the answer."""
    nct_id: str = Field(..., examples=["NCT04137159"])
    format: Literal["json", "markdown", "html"] = "json"


class StreamRequest(BaseModel):
    """Body of POST /api/explain/stream: the trial to explain; for a trial
    typed in on the page, its id (DRAFT...) and the draft itself."""
    nct_id: str = Field(..., examples=["NCT04137159"])
    draft: dict | None = None


class DraftRequest(BaseModel):
    """Body of POST /api/draft/score: the form's values and where they
    came from (typed in, an example or NCT number, or a PDF)."""
    draft: dict
    source: Literal["manual", "example", "pdf"] = "manual"


# Trials the "Enter trial details" picker can fill the form with: the
# examples with a saved analysis and a few recent registered trials.
DRAFT_EXAMPLES = [
    ("NCT04209790", "Neoadjuvant chemoradiation for resectable glioblastoma"),
    ("NCT04169360", "ANS-6637 for drug craving in opioid use disorder"),
    ("NCT04197219", "Pembrolizumab with axitinib in endometrial cancer"),
    ("NCT04195321", "Norepinephrine vs phenylephrine for spinal hypotension"),
    ("NCT06706336", "Radon mitigation for children with asthma (2024)"),
    ("NCT05522959", "Cardio-oncology rehabilitation exercise (2022)"),
    ("NCT06008197", "Finerenone in hospitalized heart failure (2023)"),
]
PDF_PER_DAY = int(os.environ.get("AGENT_PDF_PER_DAY", "10"))


class PredictRequest(BaseModel):
    """Body of POST /predict: up to 100 NCT numbers to score."""
    instances: list[str] = Field(..., min_length=1, max_length=100,
                                 examples=[["NCT04137159", "NCT04199754"]])


PREDICTION_FIELDS = ("model_run", "feature_source", "raw_score",
                     "threshold", "flagged", "probability", "band")


def log_prediction(nct, score, source):
    """Record one served prediction for monitoring (never fails a
    request)."""
    now = datetime.now(timezone.utc)
    rec = {"nct_id": nct, "time": now.isoformat(timespec="seconds"),
           "source": source, "data_version": config.DATA_VERSION,
           "model_version": os.environ.get("AGENT_MODEL_VERSION"),
           **{k: score.get(k) for k in PREDICTION_FIELDS}}
    # one JSON line on stdout: Cloud Logging stores it as jsonPayload
    print(json.dumps({"severity": "INFO", "message": "prediction", **rec}),
          flush=True)
    folder = os.environ.get("AGENT_PREDICTIONS_DIR")
    if not folder:
        return
    try:
        out = Path(folder) / now.strftime("%Y-%m-%d")
        out.mkdir(parents=True, exist_ok=True)
        name = f"{now:%H%M%S}-{nct}-{uuid.uuid4().hex[:6]}.json"
        (out / name).write_text(json.dumps(rec))
    except OSError as exc:
        logger.warning("prediction not logged: %s", exc)


def _clean_id(raw):
    """The NCT number in upper case, or a 422 error if it does not look like
    one.
    """
    nct = (raw or "").strip().upper()
    if not NCT_RE.match(nct):
        raise HTTPException(422, "nct_id must look like NCT01234567")
    return nct


def saved_report(nct):
    """A report written before: shipped with the image or saved since."""
    for folder in (config.REPORTS_DIR, LIBRARY_DIR):
        path = Path(folder) / f"{nct}.json"
        if path.exists():
            try:
                return json.loads(path.read_text())
            except (OSError, ValueError):
                logger.warning("unreadable saved report %s", path)
    return None


def save_report(report):
    """Save a newly written report to AGENT_REPORTS_DIR so the next visitor
    gets it without a Claude call. A failed save is logged, not raised.
    """
    out = Path(config.REPORTS_DIR)
    try:
        out.mkdir(parents=True, exist_ok=True)
        (out / f"{report['nct_id']}.json").write_text(
            json.dumps(report, indent=2, default=str))
    except OSError as exc:
        logger.warning("could not save report: %s", exc)


def with_outcome(report, index):
    """Add what really happened to the trial (shown on request only)."""
    rec = index.record(report["nct_id"])
    status = rec.get("overall_status")
    report = dict(report)
    report["actual_outcome"] = {
        "overall_status": status if isinstance(status, str) else None,
        "why_stopped": rec.get("why_stopped") or ""}
    return report


def _plain(value):
    """A JSON-safe value: NaN and missing become None, numpy numbers
    Python numbers."""
    if value is None:
        return None
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value != value:
        return None
    return value


def browse_mask(table, hay, q, split):
    """Rows of the trial table that match a browse query: an NCT range, an
    NCT number or its start, or words that must all appear in the title,
    conditions or sponsor."""
    mask = pd.Series(True, index=table.index)
    if split == "test":
        mask &= table["split"] == "test"
    elif split == "training":
        mask &= table["split"].isin(["train", "val"])
    elif split == "unfinished":
        mask &= table["split"] == "unfinished"
    q = (q or "").strip()
    if not q:
        return mask
    m = RANGE_RE.match(q)
    if m:
        lo, hi = sorted((int(m.group(1)), int(m.group(2))))
        num = pd.to_numeric(table["nct_id"].str[3:], errors="coerce")
        return mask & num.between(lo, hi)
    up = q.upper().replace(" ", "")
    if re.fullmatch(r"NCT\d{0,8}", up):
        return mask & table["nct_id"].str.startswith(up)
    if re.fullmatch(r"\d{3,8}", up):
        return mask & table["nct_id"].str.contains(up, regex=False)
    for word in q.lower().split()[:8]:
        mask &= hay.str.contains(word, regex=False)
    return mask


def create_app(explainer_factory=None):
    """The FastAPI app; tests pass a factory that returns a stub."""

    @asynccontextmanager
    async def lifespan(app):
        """Load the explainer (index, model and graph) once at start-up, and
        limit how many reports are written at the same time
        (AGENT_MAX_RUNS).
        """
        if explainer_factory is not None:
            app.state.explainer = explainer_factory()
        else:
            from agent.runner import Explainer
            app.state.explainer = Explainer()
        app.state.busy = asyncio.Semaphore(
            int(os.environ.get("AGENT_MAX_RUNS", "2")))
        app.state.users = users.Store()
        app.state.hay = None
        app.state.live_at = {}
        app.state.build_lock = threading.Lock()
        if explainer_factory is None:
            textvec.encoder().start()   # BioBERT loads in the background
        yield

    app = FastAPI(title="Clinical trial stop-risk explainer",
                  version="1.2", lifespan=lifespan)
    app.include_router(accounts.router)

    def info():
        """What the service runs: data version, model run, registry version,
        index size and whether Claude is on.
        """
        ex = app.state.explainer
        index = ex.resources.index
        card = getattr(ex.resources.scorer, "card", {}) or {}
        return {"status": "ok",
                "data_version": config.DATA_VERSION,
                "model_run": card.get("run_id"),
                "model_version": os.environ.get("AGENT_MODEL_VERSION"),
                "model_uri": config.MODEL_URI,
                "index_trials": index.meta.get("n_index"),
                "text_model": textvec.encoder().status,
                "llm": "on" if ex.resources.use_llm else "off",
                "writer_model": config.CLAUDE_MODEL}

    @app.get("/health")
    def health():
        """Health check for Cloud Run and the uptime check."""
        return info()

    @app.get("/api/meta")
    def meta(user=Depends(accounts.require_user_or_code)):
        """What the web page shows in its footer and About section: the service
        info, the model's test metrics, the agent's evaluation results, and
        whether writing a report needs an access code.
        """
        out = info()
        out["passcode_required"] = bool(os.environ.get("AGENT_PASSCODE"))
        try:
            ev = json.loads(EVAL_SUMMARY.read_text())
            out["evaluation"] = {k: ev.get(k) for k in (
                "n_trials", "n_declined", "citation_validity", "grounding",
                "reason_match", "targets", "mean_seconds_per_trial")}
        except (OSError, ValueError):
            out["evaluation"] = None
        card = getattr(app.state.explainer.resources.scorer, "card",
                       {}) or {}
        out["model"] = {"name": (card.get("candidate") or {}).get("name"),
                        "test_metrics": {k: (card.get("test_metrics") or {})
                                         .get(k) for k in ("pr_auc",
                                                           "roc_auc")}}
        return out

    @app.get("/api/trials")
    def trials(q: str = "", limit: int = 60,
               user=Depends(accounts.require_user_or_code)):
        """Finished trials of the test split (never seen in training),
        optionally filtered by a search text; trials with a saved report
        come first.
        """
        index = app.state.explainer.resources.index
        t = index.table
        rows = t[(t["split"] == "test") & t["label"].notna()]
        q = q.strip().lower()
        if q:
            hay = (rows["nct_id"].str.lower() + " "
                   + rows["brief_title"].fillna("").str.lower() + " "
                   + rows["conditions"].fillna("").str.lower() + " "
                   + rows["lead_sponsor"].fillna("").str.lower())
            rows = rows[hay.str.contains(re.escape(q), regex=True)]
        saved = {p.stem for d in (LIBRARY_DIR, Path(config.REPORTS_DIR))
                 if Path(d).exists() for p in Path(d).glob("NCT*.json")}
        rows = rows.assign(saved=rows["nct_id"].isin(saved))
        rows = rows.sort_values(["saved", "registered"],
                                ascending=[False, False])
        limit = max(1, min(int(limit), 200))
        out = []
        for _, r in rows.head(limit).iterrows():
            out.append({"nct_id": r["nct_id"],
                        "title": r.get("brief_title") or "",
                        "phase": r.get("phase") or "NA",
                        "sponsor": r.get("lead_sponsor") or "",
                        "conditions": r.get("conditions") or "",
                        "registered": str(r.get("registered") or ""),
                        "saved": bool(r["saved"])})
        return {"total": int(len(rows)), "trials": out}

    @app.get("/api/report/{nct_id}")
    def get_report(nct_id: str, outcome: bool = False,
                   user=Depends(accounts.require_user)):
        """A saved report, with the trial's real outcome only when asked for;
        404 if no report was written yet.
        """
        nct = _clean_id(nct_id)
        rep = saved_report(nct)
        if rep is None:
            raise HTTPException(404, "no saved report")
        index = app.state.explainer.resources.index
        rep.pop("actual_outcome", None)
        if outcome:
            load(rep["nct_id"])
        return with_outcome(rep, index) if outcome else rep

    def ensure(nct):
        """Make sure the scorer and the index have this trial: it is in the
        data version, or it is fetched from ClinicalTrials.gov and its model
        inputs are rebuilt (cached for LIVE_TTL). Raises ctgov.NotFound or
        ctgov.Unavailable."""
        res = app.state.explainer.resources
        if res.index.has(nct):
            return
        with app.state.build_lock:
            at = app.state.live_at.get(nct)
            if at and time.time() - at < LIVE_TTL and res.index.known(nct):
                return
            built = ctgov.build(ctgov.fetch(nct))
            built.record["nct_id"] = nct
            vecs = textvec.encoder().encode(built.texts)
            res.scorer.add_external(nct, built.features, vecs)
            res.index.add_external(built.record, vecs)
            app.state.live_at[nct] = time.time()

    def load(nct):
        """ensure() with HTTP errors: 404 if the registry has no such study,
        503 if the registry does not answer."""
        try:
            ensure(nct)
        except ctgov.NotFound:
            raise HTTPException(404, f"ClinicalTrials.gov has no study "
                                     f"{nct}")
        except ctgov.Unavailable as exc:
            logger.warning("registry lookup failed for %s: %s", nct, exc)
            raise HTTPException(503, "ClinicalTrials.gov is not answering "
                                     "right now. Try again in a minute.")

    def score_one(nct, source):
        """Score one trial (any NCT number) and log the prediction for
        monitoring."""
        load(nct)
        score = app.state.explainer.resources.scorer.score(nct)
        log_prediction(nct, score, source)
        return score

    @app.get("/api/score/{nct_id}")
    def score(nct_id: str, user=Depends(accounts.require_user_or_code)):
        """The model's score for one trial, without Claude."""
        nct = _clean_id(nct_id)
        return {"nct_id": nct, **score_one(nct, "score")}

    @app.post("/predict")
    def predict(req: PredictRequest,
                user=Depends(accounts.require_user_or_code)):
        """Scores for several trials at once; an invalid or unknown NCT number
        gets an error entry instead of failing the whole request. At most
        PREDICT_LOOKUPS trials outside the data version are fetched from the
        registry per request.
        """
        out, lookups = [], 0
        index = app.state.explainer.resources.index
        for raw in req.instances:
            nct = (raw or "").strip().upper()
            if not NCT_RE.match(nct):
                out.append({"nct_id": raw, "error": "not an NCT number"})
                continue
            if not index.known(nct):
                lookups += 1
                if lookups > PREDICT_LOOKUPS:
                    out.append({"nct_id": nct, "error": "too many registry "
                                "lookups in one request; use /api/score"})
                    continue
            try:
                out.append({"nct_id": nct, **score_one(nct, "predict")})
            except HTTPException as exc:
                out.append({"nct_id": nct, "error": exc.detail})
        return {"predictions": out}

    def saved_ids():
        """NCT numbers that have a saved report."""
        return {p.stem for d in (LIBRARY_DIR, Path(config.REPORTS_DIR))
                if Path(d).exists() for p in Path(d).glob("NCT*.json")}

    @app.get("/api/browse")
    def browse(q: str = "", split: str = "", limit: int = 20,
               offset: int = 0, user=Depends(accounts.require_user)):
        """Every trial of the data version (all splits), filtered by a query
        (NCT number, NCT range or keywords) and scored now by the serving
        model. These list scores are not logged as predictions; opening a
        trial (/api/live) is.
        """
        if len(q) > 200 or split not in ("", "test", "training",
                                         "unfinished"):
            raise HTTPException(422, "bad query")
        ex = app.state.explainer
        t = ex.resources.index.table
        if app.state.hay is None:
            app.state.hay = (t["nct_id"].str.lower() + " "
                             + t["brief_title"].fillna("").str.lower() + " "
                             + t["conditions"].fillna("").str.lower() + " "
                             + t["lead_sponsor"].fillna("").str.lower())
        rows = t[browse_mask(t, app.state.hay, q, split)]
        rows = rows.sort_values(["registered", "nct_id"],
                                ascending=[False, False])
        limit = max(1, min(int(limit), 50))
        offset = max(0, int(offset))
        saved = saved_ids()
        out = []
        for _, r in rows.iloc[offset:offset + limit].iterrows():
            try:
                s = ex.resources.scorer.score(r["nct_id"])
                score = {k: s.get(k) for k in ("probability", "band",
                                               "flagged")}
            except KeyError:
                score = None
            out.append({"nct_id": r["nct_id"],
                        "title": _plain(r.get("brief_title")) or "",
                        "phase": _plain(r.get("phase")) or "NA",
                        "sponsor": _plain(r.get("lead_sponsor")) or "",
                        "conditions": _plain(r.get("conditions")) or "",
                        "registered": str(r.get("registered") or ""),
                        "split": r["split"],
                        "saved": r["nct_id"] in saved, "score": score})
        return {"total": int(len(rows)), "offset": offset,
                "trials": out, "data_version": config.DATA_VERSION,
                "model_version": os.environ.get("AGENT_MODEL_VERSION")}

    @app.get("/api/live/{nct_id}")
    def live(nct_id: str, user=Depends(accounts.require_user)):
        """Score one trial now with the serving model, and the trial's
        details from the data version (the outcome stays hidden until the
        page asks /api/outcome).
        """
        nct = _clean_id(nct_id)
        ex = app.state.explainer
        index = ex.resources.index
        score = score_one(nct, "live")
        rec = index.record(nct)
        summary = _plain(rec.get("brief_summary")) or ""
        return {
            "nct_id": nct,
            "title": _plain(rec.get("brief_title")) or "",
            "official_title": _plain(rec.get("official_title")) or "",
            "phase": _plain(rec.get("phase")) or "NA",
            "lead_sponsor": _plain(rec.get("lead_sponsor")) or "",
            "sponsor_class": _plain(rec.get("sponsor_class")) or "",
            "conditions": _plain(rec.get("conditions")) or "",
            "therapeutic_area": _plain(rec.get("therapeutic_area")) or "",
            "region": _plain(rec.get("region")) or "",
            "registered": str(rec.get("registered") or ""),
            "start_date": str(_plain(rec.get("start_date")) or ""),
            "summary": summary[:1200] + ("…" if len(summary) > 1200 else ""),
            "design": {k: _plain(rec.get(k)) for k in DETAIL_FIELDS},
            "split": rec.get("split"),
            "saved": nct in saved_ids(),
            "score": score,
            "index_stop_rate": index.meta.get("index_stop_rate"),
            "scored_at": datetime.now(timezone.utc)
            .isoformat(timespec="seconds"),
            "data_version": config.DATA_VERSION,
            "model_version": os.environ.get("AGENT_MODEL_VERSION"),
        }

    @app.get("/api/outcome/{nct_id}")
    def outcome(nct_id: str, user=Depends(accounts.require_user)):
        """What really happened to the trial (status and recorded reason),
        shown on the page only when the visitor asks. For a trial from the
        registry API this is its current status.
        """
        nct = _clean_id(nct_id)
        index = app.state.explainer.resources.index
        load(nct)
        return with_outcome({"nct_id": nct}, index)["actual_outcome"]

    @app.get("/api/enrollment/{nct_id}")
    def enrollment(nct_id: str, user=Depends(accounts.require_user)):
        """Whether the trial is open to new participants, for the page's
        "How to join this trial" link. The status is given only for open
        trials, so the real outcome of a finished trial stays hidden until
        the visitor asks for it (/api/outcome).
        """
        nct = _clean_id(nct_id)
        index = app.state.explainer.resources.index
        load(nct)
        rec = index.record(nct)
        status = rec.get("overall_status")
        is_open = isinstance(status, str) and status in OPEN_STATUSES
        conditions = rec.get("conditions")
        return {"nct_id": nct, "recruiting": is_open,
                "status": status if is_open else None,
                "conditions": conditions if isinstance(conditions, str)
                else ""}

    # ---------- trials typed in on the page (agent/draft.py) ----------

    def register_draft(raw):
        """Validate a draft and give the scorer and the index its inputs,
        built by the same code as a registry trial; returns (id, draft,
        built). ValueError for a bad draft."""
        d = drafts.clean(raw)
        did = drafts.draft_id(d)
        built = ctgov.build_tables(drafts.tables(d, did))
        res = app.state.explainer.resources
        with app.state.build_lock:
            vecs = textvec.encoder().encode(built.texts)
            res.scorer.add_external(did, built.features, vecs)
            res.index.add_external(built.record, vecs)
        return did, d, built

    @app.get("/api/draft/form")
    def draft_form(user=Depends(accounts.require_user)):
        """The form's fields (labels, options, defaults, help), the example
        trials it can be filled with, and the PDF limits."""
        return {"groups": drafts.form(), "defaults": drafts.defaults(),
                "examples": [{"nct_id": n, "title": t}
                             for n, t in DRAFT_EXAMPLES],
                "pdf": {"enabled": llm.enabled(), "per_day": PDF_PER_DAY,
                        "max_mb": pdfread.MAX_BYTES // 2**20,
                        "max_pages": pdfread.MAX_PAGES}}

    @app.get("/api/draft/prefill/{nct_id}")
    def draft_prefill(nct_id: str, user=Depends(accounts.require_user)):
        """The form's values for a registered trial, from its
        ClinicalTrials.gov record (the data the NCT lookup uses)."""
        nct = _clean_id(nct_id)
        try:
            study = ctgov.fetch(nct)
        except ctgov.NotFound:
            raise HTTPException(404, f"ClinicalTrials.gov has no study {nct}")
        except ctgov.Unavailable:
            raise HTTPException(503, "ClinicalTrials.gov is not answering "
                                     "right now. Try again in a minute.")
        try:
            return {"nct_id": nct,
                    "draft": drafts.clean(drafts.from_study(study))}
        except ValueError as exc:
            raise HTTPException(422, f"{nct} cannot be put in the form: "
                                     f"{exc}")

    @app.post("/api/draft/score")
    def draft_score(req: DraftRequest, user=Depends(accounts.require_user)):
        """Score a trial typed in on the page, the same way as a registered
        trial; the answer has the shape of /api/live plus the draft's id and
        source."""
        try:
            did, d, built = register_draft(req.draft)
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        res = app.state.explainer.resources
        score = res.scorer.score(did)
        log_prediction(did, score, "draft")
        rec = built.record
        return {
            "nct_id": did, "draft_id": did, "source": req.source,
            "title": rec.get("brief_title") or "",
            "phase": rec.get("phase") or "NA",
            "lead_sponsor": rec.get("lead_sponsor") or "",
            "sponsor_class": rec.get("sponsor_class") or "",
            "conditions": rec.get("conditions") or "",
            "registered": rec.get("registered") or "",
            "summary": d["brief_summary"][:1200],
            "design": {k: _plain(built.features.get(k))
                       for k in DETAIL_FIELDS},
            "score": score,
            "index_stop_rate": res.index.meta.get("index_stop_rate"),
            "scored_at": datetime.now(timezone.utc)
            .isoformat(timespec="seconds"),
            "model_version": os.environ.get("AGENT_MODEL_VERSION"),
            "draft": d,
        }

    @app.post("/api/draft/pdf")
    async def draft_pdf(request: Request,
                        user=Depends(accounts.require_user)):
        """Read a protocol or synopsis PDF (sent as the request body,
        Content-Type application/pdf) and return the form values it states,
        each checked against the document (agent/pdfread.py). Uses Claude,
        so it is limited per account per day. The file is not kept."""
        if not llm.enabled():
            raise HTTPException(503, "Reading PDFs needs Claude, which is "
                                     "off on this server.")
        if request.headers.get("content-type", "").split(";")[0] \
                != "application/pdf":
            raise HTTPException(415, "Upload a PDF file.")
        size = int(request.headers.get("content-length") or 0)
        if size > pdfread.MAX_BYTES:
            raise HTTPException(413, "The PDF is larger than "
                                     f"{pdfread.MAX_BYTES // 2**20} MB.")
        data = bytearray()
        async for chunk in request.stream():
            data += chunk
            if len(data) > pdfread.MAX_BYTES:
                raise HTTPException(413, "The PDF is larger than "
                                         f"{pdfread.MAX_BYTES // 2**20} MB.")
        try:
            text = await asyncio.to_thread(pdfread.pdf_text, bytes(data))
        except pdfread.PdfError as exc:
            raise HTTPException(422, str(exc))
        finally:
            data.clear()
        try:
            left = users.use_quota(app.state.users, user["email"], "pdf",
                                   PDF_PER_DAY)
        except users.AuthError as exc:
            raise HTTPException(429, str(exc))
        try:
            values = await pdfread.extract(text)
        except llm.LLMError as exc:
            logger.error("PDF extraction failed: %s", exc)
            raise HTTPException(503, "Claude is not available right now. "
                                     "Try again later.")
        return {"values": values, "filled": sorted(values),
                "uses_left_today": left}

    @app.get("/api/join")
    def join(cond: str, loc: str = "", status: str = "open",
             page: str | None = None, user=Depends(accounts.require_user)):
        """Trials taking participants for a condition (and a place), from
        the ClinicalTrials.gov API v2, ten per page; `page` is the token the
        previous page returned as `next`. Answers are cached for a few
        minutes."""
        cond, loc = cond.strip(), loc.strip()
        if not cond or len(cond) > 200 or len(loc) > 200 \
                or status not in JOIN_STATUSES \
                or (page and not re.fullmatch(r"[A-Za-z0-9_\-=]{1,200}",
                                              page)):
            raise HTTPException(422, "enter a condition (and, if you like, "
                                     "a place)")
        try:
            return ctgov.search(cond, loc, JOIN_STATUSES[status], page)
        except ctgov.Unavailable as exc:
            logger.warning("registry search failed: %s", exc)
            raise HTTPException(503, "ClinicalTrials.gov is not answering "
                                     "right now. Try again in a minute.")
        except ctgov.NotFound:
            return {"total": 0, "next": None, "studies": []}

    @app.post("/api/explain/stream")
    async def explain_stream(req: StreamRequest, request: Request,
                             user=Depends(accounts.require_user)):
        """Write a new report and stream the progress as server-sent events:
        start, one step event per graph node (the score arrives early), then
        report or error. Needs a signed-in account and, when AGENT_PASSCODE
        is set, the access code.
        """
        is_draft = bool(drafts.DRAFT_RE.match((req.nct_id or "").strip()))
        nct = req.nct_id.strip() if is_draft else _clean_id(req.nct_id)
        ex = app.state.explainer
        if os.environ.get("AGENT_PASSCODE") and not accounts.has_code(request):
            raise HTTPException(401, "an access code is needed to write a "
                                     "new report")
        if is_draft:
            # the draft travels with the request (any instance can run it);
            # its id must match its content
            try:
                did = drafts.draft_id(drafts.clean(req.draft or {}))
            except ValueError as exc:
                raise HTTPException(422, str(exc))
            if did != nct:
                raise HTTPException(422, "the draft does not match its id")
            await asyncio.to_thread(register_draft, req.draft)
        else:
            await asyncio.to_thread(load, nct)

        async def events():
            """The event stream itself; at most AGENT_MAX_RUNS runs write
            reports at the same time.
            """
            def sse(kind, payload):
                """One server-sent event."""
                return f"event: {kind}\ndata: {json.dumps(payload)}\n\n"

            yield sse("start", {"nct_id": nct})
            async with app.state.busy:
                try:
                    async for kind, node, data in ex.stream(nct):
                        if kind == "step":
                            msg = {"node": node,
                                   "label": STEPS.get(node, node)}
                            if node == "score_trial" and "score" in data:
                                msg["score"] = data["score"]
                                log_prediction(nct, data["score"],
                                               "explain")
                            yield sse("step", msg)
                        else:
                            rep = data.get("report")
                            if rep and not is_draft:   # drafts stay private
                                save_report(rep)
                            yield sse("report", rep or {})
                except llm.LLMError as exc:
                    logger.error("writer failed for %s: %s", nct, exc)
                    yield sse("error", {"detail": "The report writer "
                                        "(Claude) is not available right "
                                        "now. Try again later."})
                except Exception as exc:  # report the failure to the page
                    logger.exception("run failed for %s", nct)
                    yield sse("error", {"detail": f"The run failed: {exc}"})

        return StreamingResponse(events(), media_type="text/event-stream",
                                 headers={"Cache-Control": "no-cache",
                                          "X-Accel-Buffering": "no"})

    @app.post("/explain")
    async def explain(req: ExplainRequest, request: Request):
        """Write a report and return it in one response (JSON, Markdown or
        HTML). Needs the access code (it is a machine endpoint).
        """
        nct = _clean_id(req.nct_id)
        ex = app.state.explainer
        if not accounts.has_code(request):
            raise HTTPException(401, "send the access code in X-Access-Code")
        await asyncio.to_thread(load, nct)
        try:
            state = await ex.explain(nct)
        except llm.LLMError as exc:
            logger.error("writer failed for %s: %s", nct, exc)
            raise HTTPException(503, "the report writer (Claude) is not "
                                     "available; try again later")
        if state.get("score"):
            log_prediction(nct, state["score"], "explain")
        if req.format == "markdown":
            return PlainTextResponse(state["markdown"],
                                     media_type="text/markdown")
        if req.format == "html":
            return HTMLResponse(state["html"])
        return {"nct_id": nct, "report": state["report"],
                "markdown": state["markdown"], "html": state["html"]}

    if WEB_DIR.exists():
        app.mount("/static", StaticFiles(directory=WEB_DIR), name="static")

        @app.get("/", include_in_schema=False)
        def page(request: Request):
            """The app for a signed-in visitor, else the landing page (no
            trial data)."""
            name = "index.html" if accounts.current_user(request) \
                else "landing.html"
            return FileResponse(WEB_DIR / name,
                                headers={"Cache-Control": "no-store",
                                         "Vary": "Cookie"})

        @app.get("/about", include_in_schema=False)
        def about_page():
            """The About page."""
            return FileResponse(WEB_DIR / "about.html")

        @app.get("/signin", include_in_schema=False)
        @app.get("/signup", include_in_schema=False)
        @app.get("/forgot", include_in_schema=False)
        @app.get("/account", include_in_schema=False)
        def account_page():
            """Sign-in, sign-up, forgotten password and account (one page,
            the path picks the form)."""
            return FileResponse(WEB_DIR / "account.html")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
