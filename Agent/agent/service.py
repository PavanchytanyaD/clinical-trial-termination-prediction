"""HTTP service for the explainer agent.

    GET  /health    data version, model run, index size, whether Claude is on
    POST /explain   {"nct_id": "NCT04137159", "format": "json"}
                    format "json" (default): report, markdown and html
                    format "markdown" or "html": the report as text

Run locally:

    uvicorn agent.service:app --port 8080

The index and the model are loaded once at start-up (downloaded from the
bucket first if the cache is empty). PORT is read by `python -m
agent.service` (Cloud Run sets it).
"""

import logging
import os
import re
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, PlainTextResponse
from pydantic import BaseModel, Field

from agent import config, llm

logger = logging.getLogger("service")
NCT_RE = re.compile(r"^NCT\d{8}$")


class ExplainRequest(BaseModel):
    nct_id: str = Field(..., examples=["NCT04137159"])
    format: Literal["json", "markdown", "html"] = "json"


def create_app(explainer_factory=None):
    """The FastAPI app; tests pass a factory that returns a stub."""

    @asynccontextmanager
    async def lifespan(app):
        if explainer_factory is not None:
            app.state.explainer = explainer_factory()
        else:
            from agent.runner import Explainer
            app.state.explainer = Explainer()
        yield

    app = FastAPI(title="Clinical trial stop-risk explainer",
                  version="1.0", lifespan=lifespan)

    @app.get("/health")
    def health():
        ex = app.state.explainer
        index = ex.resources.index
        card = getattr(ex.resources.scorer, "card", {}) or {}
        return {"status": "ok",
                "data_version": config.DATA_VERSION,
                "model_run": card.get("run_id"),
                "index_trials": index.meta.get("n_index"),
                "llm": "on" if ex.resources.use_llm else "off",
                "writer_model": config.CLAUDE_MODEL}

    @app.post("/explain")
    async def explain(req: ExplainRequest):
        nct = req.nct_id.strip().upper()
        if not NCT_RE.match(nct):
            raise HTTPException(422, "nct_id must look like NCT01234567")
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
        if req.format == "markdown":
            return PlainTextResponse(state["markdown"],
                                     media_type="text/markdown")
        if req.format == "html":
            return HTMLResponse(state["html"])
        return {"nct_id": nct, "report": state["report"],
                "markdown": state["markdown"], "html": state["html"]}

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn
    logging.basicConfig(level=logging.INFO)
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8080)))
