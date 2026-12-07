"""HTTP service for the explainer agent, with its web page.

    GET  /                       the web page (Agent/web/)
    GET  /health                 data version, model run, index size, Claude on
    GET  /api/meta               the same, plus the agent's evaluation results
    GET  /api/trials?q=&limit=   test-split trials to explain (no outcomes)
    GET  /api/report/{nct_id}    a saved report, if there is one
    GET  /api/score/{nct_id}     the model's stop-risk score only (no Claude)
    POST /predict                {"instances": ["NCT04137159", ...]} -> scores
    POST /api/explain/stream     run the agent, streamed as server-sent events
    POST /explain                {"nct_id": "NCT04137159", "format": "json"}
                                 format "json" (default): report, markdown
                                 and html; "markdown" or "html": text only

Reports are saved once written (Agent/library/ holds the ones shipped with
the image, AGENT_REPORTS_DIR the ones written since), so opening a trial a
second time costs no Claude call. If AGENT_PASSCODE is set, writing a new
report needs that code in the X-Access-Code header; saved reports stay open
to everyone.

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
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, Header, HTTPException
from fastapi.responses import (FileResponse, HTMLResponse, PlainTextResponse,
                               StreamingResponse)
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from agent import config, llm

logger = logging.getLogger("service")
NCT_RE = re.compile(r"^NCT\d{8}$")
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
    """Body of POST /api/explain/stream: the trial to explain."""
    nct_id: str = Field(..., examples=["NCT04137159"])


class PredictRequest(BaseModel):
    """Body of POST /predict: up to 100 NCT numbers to score."""
    instances: list[str] = Field(..., min_length=1, max_length=100,
                                 examples=[["NCT04137159", "NCT04199754"]])


PREDICTION_FIELDS = ("model_run", "raw_score", "threshold", "flagged",
                     "probability", "band")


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
        yield

    app = FastAPI(title="Clinical trial stop-risk explainer",
                  version="1.1", lifespan=lifespan)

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
                "llm": "on" if ex.resources.use_llm else "off",
                "writer_model": config.CLAUDE_MODEL}

    @app.get("/health")
    def health():
        """Health check for Cloud Run and the uptime check."""
        return info()

    @app.get("/api/meta")
    def meta():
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
    def trials(q: str = "", limit: int = 60):
        """Finished trials of the test split (registered October to December
        2019, never seen in training), optionally filtered by a search text;
        trials with a saved report come first.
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
    def get_report(nct_id: str, outcome: bool = False):
        """A saved report, with the trial's real outcome only when asked for;
        404 if no report was written yet.
        """
        nct = _clean_id(nct_id)
        rep = saved_report(nct)
        if rep is None:
            raise HTTPException(404, "no saved report")
        index = app.state.explainer.resources.index
        rep.pop("actual_outcome", None)
        return with_outcome(rep, index) if outcome else rep

    def score_one(nct, source):
        """Score one trial and log the prediction for monitoring; KeyError if
        the trial is not in the data version.
        """
        ex = app.state.explainer
        if not ex.resources.index.has(nct):
            raise KeyError(nct)
        score = ex.resources.scorer.score(nct)
        log_prediction(nct, score, source)
        return score

    @app.get("/api/score/{nct_id}")
    def score(nct_id: str):
        """The model's score for one trial, without Claude."""
        nct = _clean_id(nct_id)
        try:
            return {"nct_id": nct, **score_one(nct, "score")}
        except KeyError:
            raise HTTPException(404, f"{nct} is not in data version "
                                     f"{config.DATA_VERSION}")

    @app.post("/predict")
    def predict(req: PredictRequest):
        """Scores for several trials at once; an invalid or unknown NCT number
        gets an error entry instead of failing the whole request.
        """
        out = []
        for raw in req.instances:
            nct = (raw or "").strip().upper()
            if not NCT_RE.match(nct):
                out.append({"nct_id": raw, "error": "not an NCT number"})
                continue
            try:
                out.append({"nct_id": nct, **score_one(nct, "predict")})
            except KeyError:
                out.append({"nct_id": nct, "error": "unknown trial"})
        return {"predictions": out}

    @app.get("/api/outcome/{nct_id}")
    def outcome(nct_id: str):
        """What really happened to the trial (status and recorded reason),
        shown on the page only when the visitor asks.
        """
        nct = _clean_id(nct_id)
        index = app.state.explainer.resources.index
        if not index.has(nct):
            raise HTTPException(404, "unknown trial")
        return with_outcome({"nct_id": nct}, index)["actual_outcome"]

    @app.get("/api/enrollment/{nct_id}")
    def enrollment(nct_id: str):
        """Whether the trial is open to new participants, for the page's
        "How to join this trial" link. The status is given only for open
        trials, so the real outcome of a finished trial stays hidden until
        the visitor asks for it (/api/outcome).
        """
        nct = _clean_id(nct_id)
        index = app.state.explainer.resources.index
        if not index.has(nct):
            raise HTTPException(404, "unknown trial")
        rec = index.record(nct)
        status = rec.get("overall_status")
        is_open = isinstance(status, str) and status in OPEN_STATUSES
        conditions = rec.get("conditions")
        return {"nct_id": nct, "recruiting": is_open,
                "status": status if is_open else None,
                "conditions": conditions if isinstance(conditions, str)
                else ""}

    @app.post("/api/explain/stream")
    async def explain_stream(req: StreamRequest,
                             x_access_code: str | None = Header(None)):
        """Write a new report and stream the progress as server-sent events:
        start, one step event per graph node (the score arrives early), then
        report or error. Needs the access code when AGENT_PASSCODE is set.
        """
        nct = _clean_id(req.nct_id)
        ex = app.state.explainer
        if not ex.resources.index.has(nct):
            raise HTTPException(404, f"{nct} is not in data version "
                                     f"{config.DATA_VERSION}")
        code = os.environ.get("AGENT_PASSCODE")
        if code and x_access_code != code:
            raise HTTPException(401, "an access code is needed to write a "
                                     "new report")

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
                            if rep:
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
    async def explain(req: ExplainRequest):
        """Write a report and return it in one response (JSON, Markdown or
        HTML).
        """
        nct = _clean_id(req.nct_id)
        ex = app.state.explainer
        if not ex.resources.index.has(nct):
            raise HTTPException(404, f"{nct} is not in data version "
                                     f"{config.DATA_VERSION}")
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
        def page():
            """The web page."""
            return FileResponse(WEB_DIR / "index.html")

        @app.get("/about", include_in_schema=False)
        def about_page():
            """The About page."""
            return FileResponse(WEB_DIR / "about.html")

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
