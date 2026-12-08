"""The explainer agent as a LangGraph graph, one node per step:

    load_trial -> score_trial -> retrieve -> group_reasons -> compare_design
        -> (weak evidence)  ---------------------------------> render_report
        -> (writer off)     -> code_writer ------------------> render_report
        -> write_report -> review_draft -> check_citations
                               -> (ok) ---------------------> render_report
                               -> (failed, first try) -> write_report
                               -> (failed again) -> repair -> render_report

The state is a plain dict passed from node to node. The trial's recorded
outcome (status, why_stopped) is never put in the state: load_trial keeps
only what is known when a trial is registered.
"""

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, TypedDict

import numpy as np

from agent import citations, compare, config, llm, prompts, report
from agent.themes import THEMES, label

logger = logging.getLogger(__name__)

# Never passed to the writer (outcome of the trial, or written after it).
OUTCOME_FIELDS = {"overall_status", "why_stopped", "themes", "stopped",
                  "label", "in_index"}
NEIGHBOR_FIELDS = ["nct_id", "brief_title", "overall_status", "why_stopped",
                   "themes", "phase", "sponsor_class", "therapeutic_area",
                   "lead_sponsor", "registered", *compare.NUMERIC,
                   *compare.BINARY]
N_THEME_POOL = 30


class State(TypedDict, total=False):
    """What the nodes pass along. Each node returns only the keys it sets;
    LangGraph merges them into this dict.
    """
    nct_id: str
    trial: dict
    score: dict
    neighbors: dict
    themes: list
    evidence: list
    evidence_strength: dict
    risk_factors: list
    design_table: list
    pack: dict
    draft: dict
    attempts: int
    checks: list
    writer: str
    reviewed: bool
    declined: bool
    decline_reason: str
    report: dict
    markdown: str
    html: str


@dataclass
class Resources:
    """What the graph needs from outside: the trial index, the champion model's
    scorer, the Claude call (swappable in tests), whether Claude is used at
    all, the Claude model, and whether a second Claude pass reviews each
    draft.
    """
    index: Any
    scorer: Any
    llm_json: Callable = llm.complete_json
    use_llm: bool = field(default_factory=llm.enabled)
    model: Optional[str] = None
    review: bool = field(default_factory=lambda: os.environ.get(
        "AGENT_REVIEW", "on").lower() not in ("off", "0", "false"))


def _clean(value):
    """Turn numpy numbers into plain JSON values: NaN becomes None, floats are
    rounded to 4 decimals.
    """
    if isinstance(value, (np.floating, float)):
        return None if np.isnan(value) else round(float(value), 4)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _row(index, j, text_sim=None):
    """One past trial of the index (row j) as a small dict with the fields the
    later steps use, plus its text similarity to the trial being explained.
    """
    rec = index.table.iloc[j]
    out = {k: _clean(rec[k]) for k in NEIGHBOR_FIELDS if k in rec}
    if text_sim is not None:
        out["similarity"] = round(float(text_sim), 3)
    return out


def build_graph(res: Resources):
    """Build and compile the graph. The nodes are closures over the index and
    the scorer, so the graph is built once and reused for every trial.
    """
    from langgraph.graph import END, START, StateGraph

    index, scorer = res.index, res.scorer

    # ---------- 1. load the trial ----------
    def load_trial(state):
        """Look up the trial and keep only what is known at registration; its
        outcome fields are dropped so the writer can never see them.
        """
        nct = state["nct_id"].strip().upper()
        if not index.known(nct):
            raise KeyError(f"{nct} is not loaded (data version "
                           f"{config.DATA_VERSION} or the registry)")
        rec = index.record(nct)
        trial = {k: _clean(v) for k, v in rec.items()
                 if k not in OUTCOME_FIELDS}
        return {"nct_id": nct, "trial": trial, "attempts": 0, "checks": []}

    # ---------- 2. score it with the champion model ----------
    def score_trial(state):
        """Score the trial with the champion model: probability of stopping,
        risk band, and the design features that push the score up or down.
        """
        return {"score": scorer.score(state["nct_id"])}

    # ---------- 3. retrieve similar past trials ----------
    def retrieve(state):
        """Find the most similar finished past trials (stopped and completed),
        and the stop rate among the 100 most similar.
        """
        found = index.search(state["nct_id"], k_stopped=config.TOP_K,
                             k_completed=60, pool=100)
        return {"neighbors": {
            "stopped": [_row(index, j, t) for j, t, _ in found["stopped"]],
            "completed": [_row(index, j, t)
                          for j, t, _ in found["completed"]],
            "pool_stop_rate": round(found["pool_stop_rate"], 3),
            "pool_size": found["pool_size"],
            "index_stop_rate": round(index.meta["index_stop_rate"], 3),
        }}

    # ---------- 4. read their stop reasons and group them into themes ----
    def group_reasons(state):
        """Group the recorded stop reasons of the most similar stopped trials
        into themes, weighting each trial by its similarity. Also choose the
        evidence trials the writer may cite, and decide whether the evidence
        is too thin to explain anything.
        """
        stopped = state["neighbors"]["stopped"]
        pool = stopped[:N_THEME_POOL]
        base = index.meta["theme_rates"]
        weights, examples = {}, {}
        total = 0.0
        for r in pool:
            w = max(r["similarity"], 0.05)
            total += w
            for t in (r["themes"] or "other").split("|"):
                weights[t] = weights.get(t, 0.0) + w
                examples.setdefault(t, []).append(r["nct_id"])
        themes = []
        for t, w in sorted(weights.items(), key=lambda kv: -kv[1]):
            share = w / total if total else 0.0
            themes.append({
                "theme": t, "label": label(t),
                "share_similar": round(share, 3),
                "share_all_stopped": base.get(t, 0.0),
                "n_trials": len(examples[t]),
                "examples": examples[t][:4]})
        # evidence: the closest stopped trials, plus examples of the main
        # themes so that each can be cited
        chosen = [r["nct_id"] for r in stopped[:config.N_EVIDENCE]]
        for t in themes[:4]:
            for n in t["examples"][:2]:
                if n not in chosen:
                    chosen.append(n)
        by_id = {r["nct_id"]: r for r in stopped}
        evidence = [by_id[n] for n in chosen[:config.N_EVIDENCE + 6]]
        close = [r for r in stopped if r["similarity"] >= config.MIN_SIMILARITY]
        strength = {
            "n_close_stopped": len(close),
            "min_similarity": config.MIN_SIMILARITY,
            "min_evidence": config.MIN_EVIDENCE,
            "best_similarity": stopped[0]["similarity"] if stopped else 0.0,
            "weak": len(close) < config.MIN_EVIDENCE,
        }
        return {"themes": themes, "evidence": evidence,
                "evidence_strength": strength}

    # ---------- 5. compare the design with the similar trials ----------
    def compare_design(state):
        """Compare the trial's design with similar stopped and completed
        trials, and build the evidence pack the writer reads.
        """
        n = state["neighbors"]
        factors, table = compare.compare(state["trial"], n["stopped"],
                                         n["completed"])
        return {"risk_factors": factors, "design_table": table,
                "pack": evidence_pack(state, factors)}

    def route_after_compare(state):
        """Next step: decline when the evidence is weak, otherwise Claude's
        writer, or the code-only writer when Claude is switched off.
        """
        if state["evidence_strength"]["weak"]:
            return "decline"
        return "write" if res.use_llm else "code"

    def decline(state):
        """Say why no explanation is given (too few close stopped trials). The
        risk score is still shown.
        """
        s = state["evidence_strength"]
        return {"declined": True, "writer": "rule",
                "decline_reason": (
                    f"Only {s['n_close_stopped']} past stopped trials are "
                    f"close enough to this trial (text similarity of at "
                    f"least {s['min_similarity']}; {s['min_evidence']} are "
                    f"needed), so there is not enough evidence to say why "
                    f"it might stop. The risk score above still applies.")}

    # ---------- 6. write the report (Claude) ----------
    async def write_report(state):
        """Ask Claude for the explanation, built only from the evidence pack.
        On a retry, the problems the citation check found are listed in the
        prompt so Claude can fix them.
        """
        attempts = state.get("attempts", 0)
        prompt = ("Evidence pack (JSON):\n"
                  + json.dumps(state["pack"], indent=1, ensure_ascii=False))
        if attempts and state.get("checks"):
            prompt += prompts.RETRY_NOTE.format(problems="\n".join(
                f"- {p}" for p in state["checks"][-1]["problems"]))
        draft = await res.llm_json(prompts.WRITER_SYSTEM, prompt,
                                   prompts.WRITER_SCHEMA,
                                   model=res.model or config.CLAUDE_MODEL)
        out = {"draft": draft, "attempts": attempts + 1,
               "writer": res.model or config.CLAUDE_MODEL}
        if draft.get("declined"):
            out.update(declined=True, decline_reason=draft.get(
                "decline_reason") or "The writer found the evidence too weak.")
        return out

    def code_writer(state):
        """Write the report without Claude (AGENT_LLM=off): the top themes with
        quotes from their closest examples.
        """
        return {"draft": code_only_draft(state), "attempts": 1,
                "writer": "code-only (AGENT_LLM=off)"}

    # ---------- 6b. review the draft against the evidence (Claude) -------
    async def review_draft(state):
        """Have Claude check the draft against the evidence pack and return a
        corrected version. If the review call fails, the first draft is
        kept.
        """
        draft = state["draft"]
        if not res.review or draft.get("declined"):
            return {}
        prompt = ("Evidence pack (JSON):\n"
                  + json.dumps(state["pack"], indent=1, ensure_ascii=False)
                  + "\n\nDraft explanation (JSON):\n"
                  + json.dumps(draft, indent=1, ensure_ascii=False))
        try:
            revised = await res.llm_json(prompts.REVIEW_SYSTEM, prompt,
                                         prompts.WRITER_SCHEMA,
                                         model=res.model or config.CLAUDE_MODEL)
        except llm.LLMError as exc:
            logger.warning("review skipped: %s", exc)
            return {}
        revised["declined"] = False
        return {"draft": revised, "reviewed": True}

    # ---------- 7. check the citations in code ----------
    def check_citations(state):
        """Check every cited trial and quoted reason against the registry data
        in code, and record the result of this attempt.
        """
        ids = [r["nct_id"] for r in state["evidence"]]
        result = citations.check(state["draft"], index, ids, state["nct_id"])
        result["attempt"] = state["attempts"]
        return {"checks": state.get("checks", []) + [result]}

    def route_after_check(state):
        """Next step after the citation check: render when it passed, write
        again once if it failed, and after a second failure remove the
        citations that do not check out.
        """
        if state["checks"][-1]["ok"] or state.get("declined"):
            return "render"
        return "retry" if state["attempts"] < 2 else "repair"

    def repair(state):
        """Remove the citations that failed the check, and any reason left with
        none.
        """
        return {"draft": citations.strip_invalid(state["draft"],
                                                 state["checks"][-1])}

    # ---------- 8. render ----------
    def render_report(state):
        """Assemble the final report and render it as Markdown and HTML."""
        rep = final_report(state, index)
        return {"report": rep, "markdown": report.to_markdown(rep),
                "html": report.to_html(rep)}

    g = StateGraph(State)
    for name, fn in [("load_trial", load_trial), ("score_trial", score_trial),
                     ("retrieve", retrieve), ("group_reasons", group_reasons),
                     ("compare_design", compare_design), ("decline", decline),
                     ("write_report", write_report),
                     ("review_draft", review_draft),
                     ("code_writer", code_writer),
                     ("check_citations", check_citations),
                     ("repair", repair), ("render_report", render_report)]:
        g.add_node(name, fn)
    g.add_edge(START, "load_trial")
    g.add_edge("load_trial", "score_trial")
    g.add_edge("score_trial", "retrieve")
    g.add_edge("retrieve", "group_reasons")
    g.add_edge("group_reasons", "compare_design")
    g.add_conditional_edges("compare_design", route_after_compare,
                            {"decline": "decline", "write": "write_report",
                             "code": "code_writer"})
    g.add_edge("decline", "render_report")
    g.add_edge("write_report", "review_draft")
    g.add_edge("review_draft", "check_citations")
    g.add_edge("code_writer", "check_citations")
    g.add_conditional_edges("check_citations", route_after_check,
                            {"render": "render_report",
                             "retry": "write_report", "repair": "repair"})
    g.add_edge("repair", "render_report")
    g.add_edge("render_report", END)
    return g.compile()


# ---------- helpers ----------

def evidence_pack(state, factors):
    """What the writer sees (and what the grounding judge checks against)."""
    t, s, n = state["trial"], state["score"], state["neighbors"]
    design = _design_names(t)
    return {
        "trial": {
            "nct_id": t["nct_id"],
            "title": t.get("brief_title"),
            "official_title": t.get("official_title"),
            "phase": t.get("phase") or "NA",
            "sponsor_class": t.get("sponsor_class"),
            "lead_sponsor": t.get("lead_sponsor"),
            "conditions": t.get("conditions"),
            "therapeutic_area": t.get("therapeutic_area"),
            "region": t.get("region"),
            "registered": t.get("registered"),
            "planned_start": t.get("start_date"),
            "design": design,
            "brief_summary": (t.get("brief_summary") or "")[:1500],
        },
        "risk_score": {
            "probability_of_stopping": s["probability"],
            "risk_band": s["band"],
            "flagged_by_model": s["flagged"],
            "average_stop_rate": n["index_stop_rate"],
            "model_drivers_raising_risk": [d["element"]
                                           for d in s["drivers"]["up"]],
            "model_drivers_lowering_risk": [d["element"]
                                            for d in s["drivers"]["down"]],
        },
        "similar_trials": {
            "stop_rate_among_most_similar": n["pool_stop_rate"],
            "n_most_similar": n["pool_size"],
            "n_close_stopped": state["evidence_strength"]["n_close_stopped"],
        },
        "stop_reason_themes_of_similar_stopped_trials": [
            {"theme": x["theme"], "label": x["label"],
             "share_among_similar_stopped": x["share_similar"],
             "share_among_all_stopped": x["share_all_stopped"],
             "example_nct_ids": x["examples"]}
            for x in state["themes"][:6]],
        "design_comparison": [f["text"] for f in factors],
        "context_notes": CONTEXT_NOTES,
        "allowed_themes": THEMES,
        "evidence": [
            {"nct_id": r["nct_id"], "title": r["brief_title"],
             "status": r["overall_status"], "phase": r["phase"] or "NA",
             "sponsor_class": r["sponsor_class"],
             "similarity": r["similarity"],
             "recorded_reason": r["why_stopped"],
             "themes": r["themes"],
             "design": _design_names(r)}
            for r in state["evidence"]],
    }


def _design_names(record):
    """A trial's design fields under their readable names (for example 'number
    of sites').
    """
    return {compare.NUMERIC.get(k) or compare.BINARY.get(k): v
            for k, v in compare.design_of(record).items()}


CONTEXT_NOTES = [
    "All trials in this data were registered in 2019. The COVID-19 "
    "pandemic started in early 2020 and disrupted many trials that were "
    "running or about to start then; recorded stop reasons that mention "
    "COVID-19 come from this period.",
    "The model's planned start year driver reflects this timing, not a "
    "design choice.",
    "Similarity is the BioBERT text similarity of title, summary and "
    "inclusion criteria (centred cosine, 0 for unrelated trials).",
]

SUGGESTIONS = {
    "enrollment": "Run a recruitment feasibility check per site and plan "
                  "more sites or broader eligibility before launch.",
    "funding": "Secure funding for the full planned enrollment period "
               "before the first site opens.",
    "sponsor_decision": "Agree on go or no-go criteria with the sponsor "
                        "before launch so a portfolio change does not "
                        "strand the trial.",
    "safety": "Plan a data monitoring committee and early safety reviews.",
    "efficacy": "Pre-specify an interim futility analysis.",
    "covid": "Plan for disruptions to in-person visits (remote visits, "
             "flexible windows).",
    "operations": "Name a back-up investigator and confirm approvals, "
                  "supply and staffing before opening sites.",
}


def code_only_draft(state):
    """A report without the LLM: top themes with their closest examples."""
    ev = {r["nct_id"]: r for r in state["evidence"]}
    reasons = []
    for t in state["themes"][:3]:
        cites = [{"nct_id": n, "quote": ev[n]["why_stopped"]}
                 for n in t["examples"] if n in ev][:2]
        if cites:
            reasons.append({
                "theme": t["theme"],
                "explanation": (
                    f"{t['share_similar']:.0%} of the weight of similar "
                    f"stopped trials (vs {t['share_all_stopped']:.0%} of all "
                    f"stopped trials) recorded this kind of reason."),
                "citations": cites})
    return {
        "declined": False,
        "summary": (f"Model risk {state['score']['probability']:.0%} "
                    f"({state['score']['band']}). Reasons below are the most "
                    f"common recorded reasons of similar stopped trials."),
        "likely_reasons": reasons,
        "risk_factors": [{"factor": f["name"].capitalize(),
                          "explanation": f["text"].split(": ", 1)[-1]}
                         for f in state["risk_factors"][:4]],
        "design_suggestions": [SUGGESTIONS[r["theme"]] for r in reasons
                               if r["theme"] in SUGGESTIONS],
    }


def final_report(state, index):
    """The report the service returns and saves: the trial, its score, the
    evidence actually cited, the explanation (empty when declined) and the
    citation check.
    """
    t, s, n = state["trial"], state["score"], state["neighbors"]
    draft = state.get("draft") or {}
    declined = bool(state.get("declined"))
    checks = state.get("checks") or []
    last = checks[-1] if checks else None
    cited = []
    for r in draft.get("likely_reasons") or []:
        for c in r.get("citations") or []:
            cited.append((c.get("nct_id") or "").upper())
    for f in draft.get("risk_factors") or []:
        cited.extend((x or "").upper() for x in f.get("nct_ids") or [])
    by_id = {r["nct_id"]: r for r in n["stopped"]}
    evidence = [by_id[x] for x in dict.fromkeys(cited) if x in by_id]
    return {
        "nct_id": t["nct_id"],
        "title": t.get("brief_title"),
        "phase": t.get("phase") or "NA",
        "sponsor_class": t.get("sponsor_class"),
        "lead_sponsor": t.get("lead_sponsor"),
        "conditions": t.get("conditions"),
        "registered": t.get("registered"),
        "planned_start": t.get("start_date"),
        "generated_at": datetime.now(timezone.utc).isoformat(
            timespec="seconds"),
        "data_version": config.DATA_VERSION,
        "score": s,
        "similar": {"pool_stop_rate": n["pool_stop_rate"],
                    "pool_size": n["pool_size"],
                    "index_stop_rate": n["index_stop_rate"],
                    **state["evidence_strength"]},
        "themes": state["themes"][:6],
        "declined": declined,
        "decline_reason": state.get("decline_reason"),
        "summary": None if declined else draft.get("summary"),
        "likely_reasons": [] if declined else [
            {**r, "label": label(r.get("theme"))}
            for r in draft.get("likely_reasons") or []],
        "risk_factors": [] if declined else draft.get("risk_factors") or [],
        "design_suggestions": [] if declined
        else draft.get("design_suggestions") or [],
        "evidence": [] if declined else evidence,
        "citation_check": None if last is None else {
            "ok": last["ok"], "n_citations": last["n_citations"],
            "n_valid": last["n_valid"], "attempts": state.get("attempts"),
            "problems": last["problems"],
            "first_attempt_ok": checks[0]["ok"],
            "repaired": not last["ok"]},
        "writer": state.get("writer"),
        "reviewed": bool(state.get("reviewed")),
        "prompt_version": prompts.PROMPT_VERSION,
    }
