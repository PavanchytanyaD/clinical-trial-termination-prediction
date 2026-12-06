"""Check the writer's citations in code.

Rules for every report:
  * every NCT id mentioned anywhere in the report is a past trial in the
    index (not the trial being explained, not a test-split trial) and was
    in the evidence given to the writer;
  * every quoted stop reason is an exact, contiguous part of that trial's
    recorded `why_stopped` (compared after lower-casing and collapsing
    spaces, quotes and backslash escapes);
  * every likely reason cites at least one past trial.
"""

import re

NCT = re.compile(r"\bNCT\d{8}\b")
MIN_QUOTE = 4  # shortest accepted quote, in characters after normalize()


def normalize(text):
    """Text for comparing a quote with a recorded reason: no backslashes, one
    kind of quote mark, single spaces, lower case, no surrounding
    punctuation.
    """
    t = (text or "").replace("\\", "")
    t = re.sub(r"[‘’“”\"`]", "'", t)
    t = re.sub(r"\s+", " ", t).strip().lower()
    return t.strip(" .,;:'")


def _strings(obj):
    """Every string inside a nested dict or list."""
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)


def check(draft, index, evidence_ids, query_id):
    """Verify every citation in a writer draft.

    draft: the writer's report dict; index: the trial index (has,
    is_indexed, record); evidence_ids: NCT ids given to the writer;
    query_id: the trial being explained.

    Returns a dict: ok, n_citations, n_valid, problems (list of str) and
    per-citation details.
    """
    problems, details = [], []
    evidence_ids = set(evidence_ids)

    def check_id(nct):
        """Why this cited trial is not allowed, or None if it is."""
        if nct == query_id:
            return "cites the trial being explained"
        if not index.has(nct):
            return "not in the data version"
        if not index.is_indexed(nct):
            return "not a past trial in the index"
        if nct not in evidence_ids:
            return "not in the evidence given"
        return None

    for i, reason in enumerate(draft.get("likely_reasons") or []):
        cites = reason.get("citations") or []
        if not cites:
            problems.append(f"likely reason {i + 1} ({reason.get('theme')})"
                            " cites no past trial")
        for c in cites:
            nct = (c.get("nct_id") or "").strip().upper()
            quote = c.get("quote") or ""
            err = check_id(nct)
            if err is None:
                recorded = index.record(nct)["why_stopped"]
                q = normalize(quote)
                if len(q) < MIN_QUOTE:
                    err = "quote is empty or too short"
                elif q not in normalize(recorded):
                    err = (f"quote does not match the record (recorded: "
                           f"\"{recorded}\")")
            details.append({"nct_id": nct, "quote": quote, "valid": err is None,
                            "problem": err})
            if err:
                problems.append(f"{nct} quote \"{quote}\": {err}")

    # NCT ids mentioned anywhere else (risk factors, summary, suggestions)
    quoted = {d["nct_id"] for d in details}
    mentioned = set()
    for s in _strings({k: v for k, v in draft.items()
                       if k != "likely_reasons"}):
        mentioned.update(NCT.findall(s))
    for r in draft.get("likely_reasons") or []:
        mentioned.update(NCT.findall(r.get("explanation") or ""))
    for nct in sorted(mentioned - quoted):
        err = check_id(nct)
        details.append({"nct_id": nct, "quote": None, "valid": err is None,
                        "problem": err})
        if err:
            problems.append(f"{nct}: {err}")

    n_valid = sum(d["valid"] for d in details)
    return {"ok": not problems, "n_citations": len(details),
            "n_valid": n_valid, "problems": problems, "details": details}


def strip_invalid(draft, result):
    """A copy of the draft without the citations that failed (used only if
    the retry also fails, so the final report shows verified evidence)."""
    bad = {(d["nct_id"], d["quote"]) for d in result["details"]
           if not d["valid"]}
    bad_ids = {d["nct_id"] for d in result["details"] if not d["valid"]}
    out = dict(draft)
    reasons = []
    for r in draft.get("likely_reasons") or []:
        cites = [c for c in r.get("citations") or []
                 if ((c.get("nct_id") or "").upper(), c.get("quote"))
                 not in bad]
        if cites:
            reasons.append({**r, "citations": cites})
    out["likely_reasons"] = reasons
    out["risk_factors"] = [
        {**f, "nct_ids": [n for n in f.get("nct_ids") or []
                          if n not in bad_ids]}
        for f in draft.get("risk_factors") or []]
    return out
