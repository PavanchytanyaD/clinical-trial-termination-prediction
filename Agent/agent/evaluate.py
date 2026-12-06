"""Evaluate the agent on real test-split trials against the scoping targets.

    python -m agent.evaluate --n-stopped 40 --n-completed 10 --workers 4

Gold set: stopped trials of the test split (the newest 20% of finished
trials, never in the index) that have a recorded reason, sampled with a
fixed seed. Their `why_stopped` is hidden from the agent (graph.load_trial
drops it) and used only here. A few completed test trials are added to
check citations and grounding on trials that did not stop.

Metrics (scoping document, section 7.1):
  citation validity  code check: cited trials exist in the index and every
                     quoted reason is part of the trial's record (>= 98%)
  grounding          Claude as judge: every claim of the report follows from
                     the evidence pack the writer saw (>= 90%)
  reason match       Claude as judge: one of the predicted likely reasons
                     covers the recorded reason (>= 70%); a theme-level code
                     check and a "most common themes" baseline are reported
                     beside it

Results go to eval/results/ (summary.json, results.jsonl, summary.md).
The trials in eval/dev/ were used to tune the prompts (seed 2026) and are
left out of the gold set.
Runs can be resumed: trials already in results.jsonl are skipped.
"""

import argparse
import asyncio
import json
import logging
import re
import time
from collections import Counter

import numpy as np

from agent import config, llm, prompts
from agent.runner import Explainer
from agent.themes import classify, label

logger = logging.getLogger("evaluate")
OUT = config.AGENT_ROOT / "eval" / "results"
DEV = config.AGENT_ROOT / "eval" / "dev" / "gold_set.json"
TARGETS = {"citation_validity": 0.98, "grounding": 0.90, "reason_match": 0.70}


def gold_set(index, n_stopped, n_completed, seed, exclude=()):
    """Draw the evaluation trials from the test split with a fixed seed:
    stopped trials with a recorded reason (and the themes of that reason)
    and completed trials. Trials used while tuning the prompts are excluded.
    """
    t = index.table
    test = t[(t["split"] == "test") & ~t["nct_id"].isin(set(exclude))]
    stopped = test[test["stopped"] & (test["why_stopped"] != "")]
    completed = test[test["overall_status"] == "COMPLETED"]
    rng = np.random.default_rng(seed)
    s = stopped.iloc[rng.choice(len(stopped), n_stopped, replace=False)]
    c = completed.iloc[rng.choice(len(completed), n_completed,
                                  replace=False)]
    rows = []
    for _, r in s.iterrows():
        rows.append({"nct_id": r["nct_id"], "kind": "stopped",
                     "overall_status": r["overall_status"],
                     "why_stopped": r["why_stopped"],
                     "gold_themes": classify(r["why_stopped"])})
    for _, r in c.iterrows():
        rows.append({"nct_id": r["nct_id"], "kind": "completed",
                     "overall_status": r["overall_status"],
                     "why_stopped": "", "gold_themes": []})
    return rows


def _report_text(rep):
    """The written parts of a report (summary, reasons, risk factors,
    suggestions) as JSON for the judges.
    """
    keep = {k: rep.get(k) for k in ("summary", "likely_reasons",
                                    "risk_factors", "design_suggestions")}
    return json.dumps(keep, indent=1, ensure_ascii=False)


async def judge_grounding(state, model):
    """Ask a Claude judge whether every factual claim of the report is
    supported by the evidence pack the agent was given.
    """
    prompt = ("Evidence pack the agent was given (JSON):\n"
              + json.dumps(state["pack"], indent=1, ensure_ascii=False)
              + "\n\nThe agent's explanation (JSON):\n"
              + _report_text(state["report"])
              + "\n\nList each factual claim of the explanation (summary, "
                "each likely reason, each risk factor, each suggestion's "
                "premise) and say whether the evidence pack supports it.")
    return await llm.complete_json(prompts.GROUNDING_SYSTEM, prompt,
                                   prompts.GROUNDING_SCHEMA, model=model,
                                   effort="low")


async def judge_match(state, recorded, model):
    """Ask a Claude judge whether one of the report's likely reasons matches
    the reason the trial really recorded when it stopped.
    """
    predicted = [{"rank": i + 1, "theme": r["label"],
                  "explanation": r["explanation"]}
                 for i, r in enumerate(state["report"]["likely_reasons"])]
    prompt = (f"Recorded stop reason: \"{recorded}\"\n\nPredicted likely "
              f"reasons (JSON):\n{json.dumps(predicted, indent=1)}")
    return await llm.complete_json(prompts.MATCH_SYSTEM, prompt,
                                   prompts.MATCH_SCHEMA, model=model,
                                   effort="low")


async def evaluate_one(explainer, item, model, sem):
    """Explain one evaluation trial and run the judges on the report; a failure
    is recorded as an error, not raised.
    """
    async with sem:
        t0 = time.time()
        out = {**item}
        try:
            state = await explainer.explain(item["nct_id"])
        except Exception as exc:                       # noqa: BLE001
            logger.exception("%s failed", item["nct_id"])
            return {**out, "error": str(exc)}
        rep = state["report"]
        out.update({
            "declined": rep["declined"],
            "probability": rep["score"]["probability"],
            "flagged": rep["score"]["flagged"],
            "band": rep["score"]["band"],
            "predicted_themes": [r["theme"] for r in rep["likely_reasons"]],
            "n_close_stopped": rep["similar"]["n_close_stopped"],
            "citation_check": rep["citation_check"],
            "first_check": (state["checks"][0] if state.get("checks")
                            else None),
            "writer": rep["writer"],
        })
        if not rep["declined"]:
            try:
                g = await judge_grounding(state, model)
                claims = g.get("claims") or []
                out["grounding"] = {
                    "grounded": bool(g.get("grounded")) and all(
                        c.get("supported") for c in claims),
                    "n_claims": len(claims),
                    "n_supported": sum(bool(c.get("supported"))
                                       for c in claims),
                    "unsupported": [c for c in claims
                                    if not c.get("supported")]}
                if item["kind"] == "stopped":
                    m = await judge_match(state, item["why_stopped"], model)
                    out["reason_match"] = m
            except Exception as exc:                   # noqa: BLE001
                logger.exception("judge failed for %s", item["nct_id"])
                out["judge_error"] = str(exc)
        out["seconds"] = round(time.time() - t0, 1)
        state["report"]["actual_outcome"] = {
            "overall_status": item["overall_status"],
            "why_stopped": item["why_stopped"]}
        reports = OUT / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        from agent import report
        (reports / f"{item['nct_id']}.md").write_text(
            report.to_markdown(state["report"]))
        (reports / f"{item['nct_id']}.json").write_text(
            json.dumps(state["report"], indent=1, default=str))
        logger.info("%s done in %.0fs (declined=%s)", item["nct_id"],
                    out["seconds"], rep["declined"])
        return out


def _rate(num, den):
    """num / den rounded to 4 decimals, or None when there is nothing to divide
    by.
    """
    return None if den == 0 else round(num / den, 4)


def wilson(k, n, z=1.96):
    """95% Wilson interval of a proportion k/n."""
    if n == 0:
        return None
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) \
        / (1 + z * z / n)
    low, high = centre - half, centre + half
    return [round(max(0.0, low), 3), round(min(1.0, high), 3)]


def theme_check_all(index):
    """Code-only check on every stopped test trial with a recorded reason
    (no Claude): do the top themes of its similar past stopped trials (the
    ranking the writer is given) include a theme of its recorded reason?
    Compared with always predicting the most common themes."""
    t = index.table
    test = t[(t["split"] == "test") & t["stopped"] & (t["why_stopped"] != "")]
    common = list(index.meta["theme_rates"])
    hits = {"retrieval_top3": 0, "retrieval_top1": 0, "baseline_top3": 0,
            "baseline_top1": 0}
    for nct, themes in zip(test["nct_id"], test["themes"]):
        gold = set(themes.split("|"))
        found = index.search(nct, k_stopped=30)
        weights = {}
        for j, sim, _ in found["stopped"]:
            for th in t.iloc[j]["themes"].split("|"):
                weights[th] = weights.get(th, 0.0) + max(sim, 0.05)
        ranked = [k for k, _ in sorted(weights.items(), key=lambda kv: -kv[1])]
        hits["retrieval_top3"] += bool(gold & set(ranked[:3]))
        hits["retrieval_top1"] += bool(ranked) and ranked[0] in gold
        hits["baseline_top3"] += bool(gold & set(common[:3]))
        hits["baseline_top1"] += common[0] in gold
    n = len(test)
    out = {k: _rate(v, n) for k, v in hits.items()}
    out.update({k + "_ci95": wilson(v, n) for k, v in hits.items()})
    out["n"] = n
    return out


def summarize(results, index):
    """The evaluation numbers: citation validity (final and first attempt),
    grounding, reason match, decline rate and time per trial, each with a
    95% interval, and whether each scoping target is met.
    """
    ok = [r for r in results if "error" not in r]
    answered = [r for r in ok if not r["declined"]]
    stopped = [r for r in ok if r["kind"] == "stopped"]
    stopped_answered = [r for r in stopped if not r["declined"]]

    # citation validity (code), final reports and first writer attempts
    n_cit = sum(r["citation_check"]["n_citations"] for r in answered
                if r["citation_check"])
    n_val = sum(r["citation_check"]["n_valid"] for r in answered
                if r["citation_check"])
    first = [r["first_check"] for r in answered if r.get("first_check")]
    n_cit1 = sum(c["n_citations"] for c in first)
    n_val1 = sum(c["n_valid"] for c in first)

    graded = [r for r in answered if "grounding" in r]
    n_claims = sum(r["grounding"]["n_claims"] for r in graded)
    n_sup = sum(r["grounding"]["n_supported"] for r in graded)

    matched = [r for r in stopped_answered if "reason_match" in r]
    n_match = sum(bool(r["reason_match"]["match"]) for r in matched)
    n_match1 = sum(r["reason_match"].get("matched_rank") == 1
                   for r in matched)

    # theme-level code check and a baseline that always predicts the most
    # common themes of past stopped trials
    common = list(index.meta["theme_rates"])[:3]
    theme_hit = sum(bool(set(r["predicted_themes"]) & set(r["gold_themes"]))
                    for r in stopped_answered)
    theme_hit1 = sum(bool(r["predicted_themes"][:1]) and
                     r["predicted_themes"][0] in r["gold_themes"]
                     for r in stopped_answered)
    base3 = sum(bool(set(common) & set(r["gold_themes"]))
                for r in stopped_answered)
    base1 = sum(common[0] in r["gold_themes"] for r in stopped_answered)
    gold_counts = Counter(t for r in stopped for t in r["gold_themes"])

    summary = {
        "data_version": config.DATA_VERSION,
        "writer_model": config.CLAUDE_MODEL,
        "judge_model": config.CLAUDE_MODEL,
        "prompt_version": prompts.PROMPT_VERSION,
        "n_trials": len(results), "n_errors": len(results) - len(ok),
        "n_stopped": len(stopped), "n_completed": len(ok) - len(stopped),
        "n_declined": len(ok) - len(answered),
        "decline_rate": _rate(len(ok) - len(answered), len(ok)),
        "citation_validity": _rate(n_val, n_cit),
        "citation_validity_ci95": wilson(n_val, n_cit),
        "citation_validity_first_attempt": _rate(n_val1, n_cit1),
        "reports_all_citations_valid_first_attempt": _rate(
            sum(c["ok"] for c in first), len(first)),
        "n_citations": n_cit,
        "grounding": _rate(sum(r["grounding"]["grounded"] for r in graded),
                           len(graded)),
        "grounding_ci95": wilson(sum(r["grounding"]["grounded"]
                                     for r in graded), len(graded)),
        "grounding_claim_level": _rate(n_sup, n_claims),
        "n_graded": len(graded),
        "reason_match": _rate(n_match, len(matched)),
        "reason_match_ci95": wilson(n_match, len(matched)),
        "reason_match_judge": (matched[0]["reason_match"].get("judge",
                               "match-v1") if matched else None),
        "reason_match_first_judge_lenient": _rate(
            sum(bool((r.get("reason_match_first_judge") or {}).get("match"))
                for r in matched),
            len(matched)) if any("reason_match_first_judge" in r
                                 for r in matched) else None,
        "reason_match_top1": _rate(n_match1, len(matched)),
        "reason_match_counting_declines_as_misses": _rate(
            n_match, len([r for r in stopped])),
        "n_matched_graded": len(matched),
        "theme_match_top3_code": _rate(theme_hit, len(stopped_answered)),
        "theme_match_top1_code": _rate(theme_hit1, len(stopped_answered)),
        "baseline_common_themes": [label(t) for t in common],
        "baseline_theme_match_top3": _rate(base3, len(stopped_answered)),
        "baseline_theme_match_top1": _rate(base1, len(stopped_answered)),
        "theme_check_all_test": theme_check_all(index),
        "gold_theme_counts": {label(k): v for k, v in
                              gold_counts.most_common()},
        "mean_seconds_per_trial": round(float(np.mean(
            [r["seconds"] for r in ok])), 1) if ok else None,
        "targets": TARGETS,
    }
    summary["meets_targets"] = {
        k: (summary[k] is not None and summary[k] >= v)
        for k, v in TARGETS.items()}
    return summary


def to_markdown(s, results):
    """The evaluation summary as a Markdown report (eval/results/summary.md).
    """
    def pct(x):
        """A share as a percentage with one decimal, or n/a."""
        return "n/a" if x is None else f"{x:.1%}"

    def ci(key):
        """The 95% interval of a summary number, as text."""
        c = s.get(key + "_ci95")
        return "" if not c else f" ({c[0]:.0%} to {c[1]:.0%})"

    def ci2(key):
        """The 95% interval of a number of the code-only theme check, as text.
        """
        c = s["theme_check_all_test"].get(key + "_ci95")
        return "" if not c else f" ({c[0]:.0%} to {c[1]:.0%})"

    rows = [
        ("Citation validity (code)", s["citation_validity"], "98%",
         f"{s['n_citations']} citations in {s['n_trials'] - s['n_declined']}"
         f" reports; first writer attempt "
         f"{pct(s['citation_validity_first_attempt'])}"),
        ("Grounding (Claude judge)", s["grounding"], "90%",
         f"report-level, {s['n_graded']} reports; claim-level "
         f"{pct(s['grounding_claim_level'])}"),
        ("Reason match (Claude judge)", s["reason_match"], "70%",
         f"any of the top 3 reasons, {s['n_matched_graded']} stopped trials;"
         f" top-1 {pct(s['reason_match_top1'])}; strict judge "
         f"`{s['reason_match_judge']}`"
         + ("" if s.get("reason_match_first_judge_lenient") is None else
            f" (first, more lenient judge prompt: "
            f"{pct(s['reason_match_first_judge_lenient'])})")),
    ]
    out = ["# Agent evaluation", "",
           f"Data version {s['data_version']}, writer and judge "
           f"`{s['writer_model']}`, prompt `{s['prompt_version']}`. "
           f"{s['n_trials']} test-split trials ({s['n_stopped']} stopped, "
           f"{s['n_completed']} completed), {s['n_declined']} declined "
           f"({pct(s['decline_rate'])}), {s['n_errors']} errors.", "",
           "| Metric | Result (95% interval) | Target | Met | Notes |",
           "|---|---|---|---|---|"]
    met = s["meets_targets"]
    for (name, value, target, note), key in zip(rows, TARGETS):
        out.append(f"| {name} | {pct(value)}{ci(key)} | {target} | "
                   f"{'yes' if met[key] else 'no'} | {note} |")
    out += ["",
            "Theme-level check in code (predicted themes vs the themes of "
            "the recorded reason, same keyword rules as the agent):", "",
            f"- agent: top 3 {pct(s['theme_match_top3_code'])}, top 1 "
            f"{pct(s['theme_match_top1_code'])}",
            f"- baseline that always predicts the most common themes "
            f"({', '.join(s['baseline_common_themes'])}): top 3 "
            f"{pct(s['baseline_theme_match_top3'])}, top 1 "
            f"{pct(s['baseline_theme_match_top1'])}",
            "",
            f"The same theme check without Claude on all "
            f"{s['theme_check_all_test']['n']} stopped test trials with a "
            f"recorded reason (top themes of the similar past stopped trials,"
            f" which is the ranking the writer gets):", "",
            f"- retrieval: top 3 {pct(s['theme_check_all_test']['retrieval_top3'])}"
            f"{ci2('retrieval_top3')}, top 1 "
            f"{pct(s['theme_check_all_test']['retrieval_top1'])}",
            f"- most common themes baseline: top 3 "
            f"{pct(s['theme_check_all_test']['baseline_top3'])}"
            f"{ci2('baseline_top3')}, top 1 "
            f"{pct(s['theme_check_all_test']['baseline_top1'])}", "",
            f"- reason match counting declined stopped trials as misses: "
            f"{pct(s['reason_match_counting_declines_as_misses'])}", "",
            f"Gold reasons by theme: {s['gold_theme_counts']}", "",
            "## Per trial", "",
            "| NCT id | Kind | Risk | Declined | Citations valid | Grounded "
            "| Match | Recorded reason | Predicted |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        if "error" in r:
            out.append(f"| {r['nct_id']} | {r['kind']} | error | | | | | | |")
            continue
        cc = r.get("citation_check") or {}
        g = r.get("grounding", {})
        m = r.get("reason_match", {})
        out.append(
            f"| {r['nct_id']} | {r['kind']} | {r['probability']:.0%} | "
            f"{'yes' if r['declined'] else ''} | "
            f"{cc.get('n_valid', '')}/{cc.get('n_citations', '')} | "
            f"{'' if not g else ('yes' if g['grounded'] else 'no')} | "
            f"{'' if not m else ('yes' if m.get('match') else 'no')} | "
            f"{(r['why_stopped'] or '').replace('|', '/')[:90]} | "
            f"{', '.join(label(t) for t in r.get('predicted_themes', []))} |")
    return "\n".join(out) + "\n"


_REASON_LINE = re.compile(r"^(\d)\. \*\*(.+?)\.\*\* (.*)$")


def likely_reasons_of(nct):
    """Likely reasons of a saved report (JSON if saved, else parsed from the
    Markdown)."""
    folder = OUT / "reports"
    js = folder / f"{nct}.json"
    if js.exists():
        return json.loads(js.read_text())["likely_reasons"]
    out, section = [], False
    for line in (folder / f"{nct}.md").read_text().splitlines():
        if line.startswith("## "):
            section = line.startswith(("## Likely reasons",
                                       "## Watch-outs"))
            continue
        m = _REASON_LINE.match(line) if section else None
        if m:
            out.append({"label": m.group(2), "explanation": m.group(3)})
    return out


async def rejudge(model, workers):
    """Run the reason-match judge again on the saved reports (keeps the
    earlier verdict as reason_match_first_judge)."""
    path = OUT / "results.jsonl"
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    sem = asyncio.Semaphore(workers)

    async def one(r):
        """Judge the reason match of one stopped trial again."""
        if r["kind"] != "stopped" or r.get("declined") or "error" in r:
            return
        reasons = likely_reasons_of(r["nct_id"])
        state = {"report": {"likely_reasons": reasons}}
        async with sem:
            m = await judge_match(state, r["why_stopped"], model)
        r.setdefault("reason_match_first_judge", r.get("reason_match"))
        r["reason_match"] = {**m, "judge": prompts.MATCH_VERSION}
        logger.info("%s match=%s", r["nct_id"], m.get("match"))

    await asyncio.gather(*(one(r) for r in rows))
    path.write_text("".join(json.dumps(r, default=str) + "\n"
                            for r in rows))


def summarize_only():
    """Recompute the summary from saved results without running the agent
    again.
    """
    from agent.index import TrialIndex
    index = TrialIndex.load()
    gold = json.loads((OUT / "gold_set.json").read_text())
    done = {}
    for line in (OUT / "results.jsonl").read_text().splitlines():
        r = json.loads(line)
        done[r["nct_id"]] = r
    results = [done[g["nct_id"]] for g in gold if g["nct_id"] in done]
    summary = summarize(results, index)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "summary.md").write_text(to_markdown(summary, results))
    print(json.dumps(summary, indent=2))


async def run(args):
    """Run the evaluation: draw the trials, explain and judge each (resuming
    from saved results unless --fresh), then write the results and the
    summary.
    """
    explainer = Explainer()
    index = explainer.resources.index
    OUT.mkdir(parents=True, exist_ok=True)
    exclude = []
    if DEV.exists():                    # trials used to tune the prompts
        exclude = [g["nct_id"] for g in json.loads(DEV.read_text())]
    gold = gold_set(index, args.n_stopped, args.n_completed, args.seed,
                    exclude)
    (OUT / "gold_set.json").write_text(json.dumps(gold, indent=1))
    path = OUT / "results.jsonl"
    done = {}
    if path.exists() and not args.fresh:
        for line in path.read_text().splitlines():
            r = json.loads(line)
            if "error" not in r and "judge_error" not in r:
                done[r["nct_id"]] = r
    todo = [g for g in gold if g["nct_id"] not in done]
    logger.info("%d trials, %d already done", len(gold), len(done))
    sem = asyncio.Semaphore(args.workers)
    tasks = [asyncio.create_task(evaluate_one(explainer, g, args.model, sem))
             for g in todo]
    for fut in asyncio.as_completed(tasks):
        r = await fut
        done[r["nct_id"]] = r
        path.write_text("".join(json.dumps(done[g["nct_id"]], default=str)
                                + "\n" for g in gold
                                if g["nct_id"] in done))
    results = [done[g["nct_id"]] for g in gold if g["nct_id"] in done]
    summary = summarize(results, index)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    (OUT / "summary.md").write_text(to_markdown(summary, results))
    print(json.dumps(summary, indent=2))


def main():
    """Command line of the evaluation."""
    p = argparse.ArgumentParser(description="Evaluate the explainer agent.")
    p.add_argument("--n-stopped", type=int, default=40)
    p.add_argument("--n-completed", type=int, default=10)
    p.add_argument("--seed", type=int, default=7)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--model", default=config.CLAUDE_MODEL,
                   help="judge model")
    p.add_argument("--fresh", action="store_true",
                   help="ignore earlier results")
    p.add_argument("--summarize-only", action="store_true",
                   help="recompute the summary from results.jsonl")
    p.add_argument("--rejudge", action="store_true",
                   help="rerun the reason-match judge on saved reports, "
                        "then summarize")
    args = p.parse_args()
    if args.rejudge:
        logging.basicConfig(level=logging.INFO,
                            format="%(asctime)s %(name)s %(message)s")
        asyncio.run(rejudge(args.model, args.workers))
        summarize_only()
        return
    if args.summarize_only:
        summarize_only()
        return
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")
    for noisy in ("httpx", "claude_agent_sdk"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
