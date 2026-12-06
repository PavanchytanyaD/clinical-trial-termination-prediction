"""Render a report dict (graph.final_report) as Markdown and HTML."""

import html as _html

from agent.themes import label

BAND_TEXT = {"high": "High", "moderate": "Moderate", "low": "Low"}


def _pct(x):
    """A share as a whole percentage, or n/a."""
    return "n/a" if x is None else f"{x:.0%}"


def _md_escape(text):
    """Text that is safe inside a Markdown table cell."""
    return (text or "").replace("|", "\\|").replace("\n", " ").strip()


def to_markdown(r):
    """The report as Markdown (what the command line prints and saves)."""
    s = r["score"]
    out = [f"# Stop-risk explanation: {r['nct_id']}", "",
           f"**{r['title']}**", "",
           f"Phase {r['phase']} · sponsor class {r['sponsor_class']}"
           + (f" · lead sponsor {r['lead_sponsor']}"
              if r.get("lead_sponsor") else ""),
           f"Conditions: {r.get('conditions') or 'not listed'}",
           f"Registered {r.get('registered') or 'n/a'} · planned start "
           f"{r.get('planned_start') or 'n/a'}", "",
           "## Risk score", "",
           f"- Probability of stopping early: **{_pct(s['probability'])}** "
           f"({BAND_TEXT.get(s['band'], s['band'])} risk; the average past "
           f"trial stopped {_pct(r['similar']['index_stop_rate'])} of the "
           f"time)",
           f"- Flagged by the model: **{'yes' if s['flagged'] else 'no'}** "
           f"(model score {s['raw_score']:.2f}, threshold "
           f"{s['threshold']:.2f}; model `{s['model']}`, run "
           f"`{s.get('model_run')}`)",
           f"- Stop rate among the {r['similar']['pool_size']} most similar "
           f"past trials: {_pct(r['similar']['pool_stop_rate'])}"]
    if s["drivers"]["up"]:
        out.append("- What raises the model score: " + ", ".join(
            d["element"] for d in s["drivers"]["up"]))
    if s["drivers"]["down"]:
        out.append("- What lowers it: " + ", ".join(
            d["element"] for d in s["drivers"]["down"]))
    out.append("")

    if r["declined"]:
        out += ["## Explanation", "",
                "The agent declined to explain this trial.", "",
                f"> {r['decline_reason']}", ""]
    else:
        low = s["band"] == "low" and not s["flagged"]
        out += ["## Summary", "", r.get("summary") or "", ""]
        out += (["## Watch-outs: why similar trials stopped", "",
                 "This trial is low risk. If it does stop, these are the "
                 "reasons similar past trials recorded.", ""] if low
                else ["## Likely reasons", ""])
        for i, reason in enumerate(r["likely_reasons"], 1):
            out.append(f"{i}. **{reason['label']}.** {reason['explanation']}")
            for c in reason.get("citations") or []:
                out.append(f"   - {c['nct_id']}: \"{c['quote']}\"")
        out.append("")
        if r["risk_factors"]:
            out += ["## Design risk factors", ""]
            for f in r["risk_factors"]:
                ids = ", ".join(f.get("nct_ids") or [])
                out.append(f"- **{f['factor']}.** {f['explanation']}"
                           + (f" (see {ids})" if ids else ""))
            out.append("")
        if r["design_suggestions"]:
            out += ["## Design suggestions", ""]
            out += [f"- {x}" for x in r["design_suggestions"]]
            out.append("")
        if r["evidence"]:
            out += ["## Evidence: cited past trials", "",
                    "| NCT id | Title | Status | Similarity | Recorded "
                    "reason | Theme |", "|---|---|---|---|---|---|"]
            for e in r["evidence"]:
                themes = ", ".join(label(t) for t in
                                   (e.get("themes") or "").split("|") if t)
                out.append(
                    f"| [{e['nct_id']}](https://clinicaltrials.gov/study/"
                    f"{e['nct_id']}) | {_md_escape(e['brief_title'])} | "
                    f"{e['overall_status']} | {e['similarity']:.2f} | "
                    f"{_md_escape(e['why_stopped'])} | {themes} |")
            out.append("")
    out += ["## Stop reasons of similar stopped trials", "",
            "| Theme | Share among similar stopped trials | Share among all "
            "stopped trials |", "|---|---|---|"]
    for t in r["themes"]:
        out.append(f"| {t['label']} | {_pct(t['share_similar'])} | "
                   f"{_pct(t['share_all_stopped'])} |")
    out.append("")
    cc = r.get("citation_check")
    check = ("not run (declined)" if cc is None else
             f"{cc['n_valid']}/{cc['n_citations']} citations verified "
             f"against the records"
             + ("" if cc["ok"] else
                "; citations that failed twice were removed"))
    out += ["## How this report was made", "",
            f"Data version {r['data_version']}. Writer: {r['writer']} "
            f"(prompt {r['prompt_version']}). Citation check: {check}. "
            f"Similar trials are past (train and validation split) trials "
            f"found by BioBERT text similarity plus phase, area and sponsor "
            f"class. Reasons are what similar trials recorded, not a "
            f"diagnosis of this trial. Generated {r['generated_at']}.", ""]
    if r.get("actual_outcome"):
        a = r["actual_outcome"]
        out += ["## For evaluation only: what actually happened", "",
                "Not shown to the agent. Status "
                f"{a['overall_status']}"
                + (f"; recorded reason: \"{a['why_stopped']}\""
                   if a.get("why_stopped") else "") + ".", ""]
    return "\n".join(out)


CSS = """
body{font-family:-apple-system,Segoe UI,Helvetica,Arial,sans-serif;
max-width:900px;margin:2rem auto;padding:0 1rem;color:#1f2328;
line-height:1.5}
h1{font-size:1.6rem;border-bottom:1px solid #d0d7de;padding-bottom:.3rem}
h2{font-size:1.2rem;margin-top:1.8rem}
table{border-collapse:collapse;width:100%;font-size:.9rem}
th,td{border:1px solid #d0d7de;padding:.35rem .5rem;text-align:left;
vertical-align:top}
th{background:#f6f8fa}
blockquote{border-left:4px solid #d0d7de;margin:0;padding:0 1rem;
color:#57606a}
code{background:#f6f8fa;padding:0 .25rem;border-radius:4px}
"""


def to_html(r):
    """The report as a standalone HTML page."""
    try:
        import markdown
        # registry text may contain "<" or "&": escape it, then render
        text = to_markdown(r).replace("&", "&amp;").replace("<", "&lt;")
        body = markdown.markdown(text, extensions=["tables"])
    except ImportError:
        body = f"<pre>{_html.escape(to_markdown(r))}</pre>"
    return (f"<!DOCTYPE html><html lang=\"en\"><head><meta charset=\"utf-8\">"
            f"<title>{_html.escape(r['nct_id'])} stop-risk explanation"
            f"</title><style>{CSS}</style></head><body>{body}</body></html>")
