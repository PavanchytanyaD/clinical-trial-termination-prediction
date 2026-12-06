"""Compare a trial's design with its similar past trials.

For each design field, the trial's value is compared with the similar
trials that stopped and the similar trials that completed. A field is a
likely risk factor when the stopped and completed groups differ clearly
and the trial sits on the stopped side. The groups are small (tens of
trials), so these are signals to discuss, not proven causes.
"""

import math

import numpy as np

NUMERIC = {
    "n_arms": "number of arms",
    "n_inclusion": "number of inclusion criteria",
    "n_exclusion": "number of exclusion criteria",
    "criteria_words": "length of the eligibility criteria (words)",
    "min_age_years": "minimum age (years)",
    "max_age_years": "maximum age (years)",
    "n_primary_outcomes": "number of primary outcomes",
    "n_secondary_outcomes": "number of secondary outcomes",
    "n_collaborators": "number of collaborators",
    "n_conditions": "number of conditions",
    "n_interventions": "number of interventions",
}
BINARY = {
    "has_dmc": "has a data monitoring committee",
    "allocation_randomized": "randomized",
    "intervention_model_single_group": "single-group design",
    "masking_none": "open label (no masking)",
    "healthy_volunteers": "accepts healthy volunteers",
    "lead_sponsor_industry": "industry lead sponsor",
    "lead_sponsor_other": "academic or other lead sponsor",
    "has_industry_collaborator": "has an industry collaborator",
    "is_fda_regulated_drug": "FDA-regulated drug",
    "has_device_intervention": "device intervention",
    "has_behavioral_intervention": "behavioral intervention",
}
MIN_RATE_GAP = 0.12
MIN_REL_GAP = 0.15
MIN_GROUP = 5      # fewest stopped / completed trials needed to compare a field
MAX_FACTORS = 6    # risk factors returned, strongest first
BINARY_CUT = 0.5   # a binary field counts as "yes" at or above this value


def _num(v):
    """v as a float, or None if it is missing, NaN or not a number."""
    try:
        v = float(v)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(v) else v


def _values(rows, field):
    """Numeric values of one field across rows, skipping missing ones."""
    return [x for x in (_num(r.get(field)) for r in rows) if x is not None]


def design_of(record):
    """The design fields (NUMERIC and BINARY) of a record that have a value."""
    out = {}
    for f in [*NUMERIC, *BINARY]:
        v = _num(record.get(f))
        if v is not None:
            out[f] = v
    return out


def compare(trial, stopped_rows, completed_rows):
    """Risk factors (strongest first) and the full comparison table."""
    factors, table = [], []
    for field, name in NUMERIC.items():
        v = _num(trial.get(field))
        s = _values(stopped_rows, field)
        c = _values(completed_rows, field)
        if v is None or len(s) < MIN_GROUP or len(c) < MIN_GROUP:
            continue
        ms, mc = float(np.median(s)), float(np.median(c))
        row = {"field": field, "name": name, "trial": v,
               "stopped_median": ms, "completed_median": mc,
               "n_stopped": len(s), "n_completed": len(c)}
        table.append(row)
        gap = ms - mc
        scale = max(abs(ms), abs(mc), 1.0)
        if abs(gap) / scale < MIN_REL_GAP:
            continue
        if (v - mc) * gap > 0 and abs(v - mc) >= abs(gap) / 2:
            factors.append({
                **row, "kind": "numeric", "strength": abs(gap) / scale,
                "text": (f"{name}: this trial {v:g}; similar stopped trials "
                         f"median {ms:g}, similar completed trials median "
                         f"{mc:g}")})
    for field, name in BINARY.items():
        v = _num(trial.get(field))
        s = _values(stopped_rows, field)
        c = _values(completed_rows, field)
        if v is None or len(s) < MIN_GROUP or len(c) < MIN_GROUP:
            continue
        rs, rc = float(np.mean(s)), float(np.mean(c))
        row = {"field": field, "name": name, "trial": v,
               "stopped_rate": round(rs, 3), "completed_rate": round(rc, 3),
               "n_stopped": len(s), "n_completed": len(c)}
        table.append(row)
        gap = rs - rc
        if abs(gap) < MIN_RATE_GAP:
            continue
        if (v >= BINARY_CUT and gap > 0) or (v < BINARY_CUT and gap < 0):
            has = "yes" if v >= BINARY_CUT else "no"
            factors.append({
                **row, "kind": "binary", "strength": abs(gap),
                "text": (f"{name}: this trial {has}; {rs:.0%} of similar "
                         f"stopped trials vs {rc:.0%} of similar completed "
                         f"trials")})
    factors.sort(key=lambda f: -f["strength"])
    return factors[:MAX_FACTORS], table
