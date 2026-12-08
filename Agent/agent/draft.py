"""A trial typed in on the page ("draft"), for trials that are not
registered on ClinicalTrials.gov.

The form has one field for every input the champion model uses. A draft is
reshaped into the same one-row AACT tables that agent/ctgov.py builds from
an API record (draft_tables), and then the same pipeline code builds the
features and the text (ctgov.build_tables -> src/features/...). Prefilling
goes the other way (draft_from_tables), so a registered trial's draft scores
exactly as the trial fetched by its NCT number.

    FORM                  the field definitions the page renders
    from_study(study)     a draft from an API record (prefill)
    tables(draft)         the AACT-style tables of a draft
    clean(raw)            a validated draft (ValueError with the problem)
    draft_id(draft)       DRAFT + 8 hex digits, stable for the same draft
"""

import hashlib
import json
import re
from datetime import date

import pandas as pd

from agent import ctgov
from agent.ctgov import sf, split_eligibility

DRAFT_RE = re.compile(r"^DRAFT[0-9A-F]{8}$")
DATE_RE = re.compile(r"^\d{4}(-\d{2}(-\d{2})?)?$")
AGE_UNITS = ["Years", "Months", "Weeks", "Days", "Hours", "Minutes"]
TRI = [["", "Not stated"], ["yes", "Yes"], ["no", "No"]]
MASK_ROLES = [["PARTICIPANT", "Participant"], ["CARE_PROVIDER", "Care provider"],
              ["INVESTIGATOR", "Investigator"],
              ["OUTCOMES_ASSESSOR", "Outcomes assessor"]]
AGE_GROUPS = [["CHILD", "Children (under 18)"], ["ADULT", "Adults (18 to 64)"],
              ["OLDER_ADULT", "Older adults (65+)"]]
LABELS = {
    "INTERVENTIONAL": "Interventional", "OBSERVATIONAL": "Observational",
    "EXPANDED_ACCESS": "Expanded access", "NA": "Not applicable",
    "EARLY_PHASE1": "Early phase 1", "PHASE1": "Phase 1",
    "PHASE1/PHASE2": "Phase 1 / phase 2", "PHASE2": "Phase 2",
    "PHASE2/PHASE3": "Phase 2 / phase 3", "PHASE3": "Phase 3",
    "PHASE4": "Phase 4", "RANDOMIZED": "Randomized",
    "NON_RANDOMIZED": "Non-randomized", "NIH": "NIH", "FED": "Other U.S. federal",
    "OTHER_GOV": "Other government", "INDIV": "Individual",
    "OTHER": "Other", "UNKNOWN": "Unknown",
    "ALL": "All", "FEMALE": "Female", "MALE": "Male",
    "DIETARY_SUPPLEMENT": "Dietary supplement",
    "DIAGNOSTIC_TEST": "Diagnostic test",
    "COMBINATION_PRODUCT": "Combination product",
    "HEALTH_SERVICES_RESEARCH": "Health services research",
    "SUPPORTIVE_CARE": "Supportive care", "BASIC_SCIENCE": "Basic science",
    "DEVICE_FEASIBILITY": "Device feasibility",
    "SINGLE_GROUP": "Single group", "CASE_ONLY": "Case only",
    "CASE_CONTROL": "Case control", "CASE_CROSSOVER": "Case crossover",
    "ECOLOGIC_OR_COMMUNITY": "Ecologic or community",
    "DEFINED_POPULATION": "Defined population", "FAMILY_BASED": "Family based",
    "CROSS_SECTIONAL": "Cross-sectional", "NONE": "None (open label)",
    "SINGLE": "Single", "DOUBLE": "Double", "TRIPLE": "Triple",
    "QUADRUPLE": "Quadruple",
}


def _label(v):
    return LABELS.get(v, v.replace("_", " ").capitalize())


# A value the registry uses that is not in the model's category list; the
# pipeline gives it the <field>_unlisted column.
UNLISTED = "_unlisted"


def _opts(values, blank="Not stated", other=True):
    out = [["", blank]] if blank else []
    out += [[v, _label(v)] for v in values]
    return out + ([[UNLISTED, "Other"]] if other else [])


C = sf.CATEGORIES
# (key, label, kind, options, default, help). kind: text, textarea, select,
# multi (checkboxes), number, date, lines (one item per line).
FORM = [
    {"group": "Basics", "fields": [
        ("brief_title", "Short title", "text", None, "",
         "The title people will see."),
        ("official_title", "Official title", "text", None, "",
         "The full scientific title. The model reads this text (or the "
         "short title if it is empty)."),
        ("study_type", "Study type", "select",
         _opts(C["study_type"]), "INTERVENTIONAL",
         "Interventional: participants get a treatment the study assigns."),
        ("phase", "Phase", "select", _opts(C["phase"]), "PHASE2",
         "Drug and biologic trials have a phase; others are Not applicable."),
    ]},
    {"group": "Design", "fields": [
        ("n_arms", "Number of arms or groups", "number", None, 2,
         "Treatment arms, or groups for an observational study."),
        ("allocation", "Allocation", "select", _opts(C["allocation"]),
         "RANDOMIZED", "How participants are assigned to arms."),
        ("intervention_model", "Intervention model", "select",
         _opts(C["intervention_model"]), "PARALLEL",
         "Interventional studies only."),
        ("observational_model", "Observational model", "select",
         _opts(C["observational_model"]), "",
         "Observational studies only."),
        ("time_perspective", "Time perspective", "select",
         _opts(C["time_perspective"]), "", "Observational studies only."),
        ("primary_purpose", "Primary purpose", "select",
         _opts(C["primary_purpose"]), "TREATMENT", ""),
        ("masking", "Masking (blinding)", "select", _opts(C["masking"]),
         "NONE", "How many roles do not know the assigned arm."),
        ("masked_roles", "Masked roles", "multi", MASK_ROLES, [],
         "Who is blinded."),
        ("n_primary_outcomes", "Primary outcomes", "number", None, 1,
         "How many primary outcome measures."),
        ("n_secondary_outcomes", "Secondary outcomes", "number", None, 0, ""),
        ("n_other_outcomes", "Other outcomes", "number", None, 0, ""),
    ]},
    {"group": "Sponsor & oversight", "fields": [
        ("lead_sponsor", "Lead sponsor", "text", None, "",
         "Shown with the result; not a model input."),
        ("sponsor_class", "Lead sponsor type", "select",
         [o if o[0] != "OTHER" else ["OTHER", "Other (university, hospital"
                                     "...)"] for o in _opts(C["lead_sponsor"])],
         "OTHER", "Industry is a company; Other covers universities and "
         "hospitals."),
        ("n_collaborators", "Number of collaborators", "number", None, 0,
         "Organizations other than the lead sponsor."),
        ("industry_collaborator", "Industry collaborator", "check", None,
         False, "At least one collaborator is a company."),
        ("nih_collaborator", "NIH collaborator", "check", None, False, ""),
        ("fda_drug", "FDA-regulated drug", "select", TRI, "",
         "Studies a drug regulated by the U.S. FDA."),
        ("fda_device", "FDA-regulated device", "select", TRI, "", ""),
        ("dmc", "Data monitoring committee", "select", TRI, "",
         "An independent committee reviews safety data."),
        ("n_sites", "Number of sites", "number", None, 1,
         "Hospitals or clinics where people take part (0 if not known)."),
        ("us_site", "A site in the United States", "select", TRI, "", ""),
        ("countries", "Countries", "lines", None, [],
         "One per line, as named on ClinicalTrials.gov (United States, "
         "Germany...)."),
    ]},
    {"group": "Participants", "fields": [
        ("min_age", "Minimum age", "number", None, 18, "Blank if none."),
        ("min_age_unit", "Unit", "select", _opts(AGE_UNITS, None, False),
         "Years",
         ""),
        ("max_age", "Maximum age", "number", None, "", "Blank if none."),
        ("max_age_unit", "Unit", "select", _opts(AGE_UNITS, None, False),
         "Years",
         ""),
        ("gender", "Sex", "select", _opts(C["gender"]), "ALL",
         "Who can take part."),
        ("age_groups", "Age groups", "multi", AGE_GROUPS, ["ADULT",
                                                           "OLDER_ADULT"],
         "The groups the age range covers."),
        ("healthy_volunteers", "Healthy volunteers", "select", TRI, "no",
         "Does the study take people without the condition?"),
    ]},
    {"group": "Interventions & conditions", "fields": [
        ("intervention_types", "Intervention types", "multi",
         [[v, _label(v)] for v in sf.INTERVENTION_TYPES], ["DRUG"], ""),
        ("n_interventions", "Number of interventions", "number", None, 1,
         "Including placebo or comparators listed as interventions."),
        ("conditions", "Conditions", "lines", None, [],
         "One per line, for example Glioblastoma."),
        ("areas", "Disease areas", "multi",
         [[a, a.capitalize()] for a in sf.THERAPEUTIC_AREAS], [],
         "The MeSH disease categories of the conditions."),
    ]},
    {"group": "Dates", "fields": [
        ("start_date", "Planned start", "date", None, "",
         "YYYY-MM-DD or YYYY-MM."),
        ("registration_date", "Registration date", "date", None, "",
         "When it was (or will be) registered. Today if blank."),
    ]},
    {"group": "Text", "fields": [
        ("brief_summary", "Brief summary", "textarea", None, "",
         "A short plain-language description."),
        ("detailed_description", "Detailed description", "textarea", None,
         "", "Optional; the longer description."),
        ("inclusion", "Inclusion criteria", "textarea", None, "",
         "One criterion per line. The count is taken from the lines."),
        ("exclusion", "Exclusion criteria", "textarea", None, "",
         "One criterion per line."),
        ("outcomes", "Outcome measures", "textarea", None, "",
         "One per line, primary first (measure: description)."),
    ]},
]
FIELDS = {f[0]: f for g in FORM for f in g["fields"]}
TEXT_LIMIT = 40000
# category selects: a registry value outside the list becomes UNLISTED
CATEGORY_KEYS = {"study_type": "study_type", "phase": "phase",
                 "allocation": "allocation",
                 "intervention_model": "intervention_model",
                 "observational_model": "observational_model",
                 "time_perspective": "time_perspective",
                 "primary_purpose": "primary_purpose", "masking": "masking",
                 "gender": "gender", "sponsor_class": "lead_sponsor"}


def form():
    """The form definition as JSON for the page."""
    return [{"group": g["group"], "fields": [
        {"key": k, "label": lab, "kind": kind, "options": opts,
         "default": default, "help": help_}
        for k, lab, kind, opts, default, help_ in g["fields"]]}
        for g in FORM]


def defaults():
    """A draft with every field at its default."""
    return {k: f[4] for k, f in FIELDS.items()} | {"criteria_split": True}


# ---------------------------------------------------------------------------
# API record -> draft (prefill)
# ---------------------------------------------------------------------------

def _tri(v):
    return "yes" if v == "t" else "no" if v == "f" else ""


def _num(v):
    try:
        return int(v) if float(v) == int(float(v)) else float(v)
    except (TypeError, ValueError):
        return ""


def from_tables(t):
    """The draft of a trial's AACT-style tables (what the form shows)."""
    s, d = t["studies"].iloc[0], t["designs"].iloc[0]
    c, e = t["calculated_values"].iloc[0], t["eligibilities"].iloc[0]
    sp = t["sponsors"]
    lead, collab = sp.iloc[0], sp[sp.lead_or_collaborator == "collaborator"]
    txt = ctgov.texts(t)
    elig = split_eligibility(e.criteria)
    roles = {"subject_masked": "PARTICIPANT",
             "caregiver_masked": "CARE_PROVIDER",
             "investigator_masked": "INVESTIGATOR",
             "outcomes_assessor_masked": "OUTCOMES_ASSESSOR"}
    groups = [g for g, col in (("CHILD", "child"), ("ADULT", "adult"),
                               ("OLDER_ADULT", "older_adult"))
              if e[col] == "t"]
    areas = sorted(set(t["browse_conditions"].downcase_mesh_term)
                   & set(sf.THERAPEUTIC_AREAS),
                   key=sf.THERAPEUTIC_AREAS.index)
    types = list(dict.fromkeys(x for x in t["interventions"].intervention_type
                               if x))
    return {
        "brief_title": t["brief_title"], "official_title": t["official_title"],
        "study_type": s.study_type, "phase": s.phase,
        "n_arms": _num(s.number_of_arms or s.number_of_groups),
        "allocation": d.allocation, "intervention_model": d.intervention_model,
        "observational_model": d.observational_model,
        "time_perspective": d.time_perspective,
        "primary_purpose": d.primary_purpose, "masking": d.masking,
        "masked_roles": [r for col, r in roles.items() if d[col] == "t"],
        **{f"n_{k}_outcomes": _num(c[f"number_of_{k}_outcomes_to_measure"])
           or 0 for k in ("primary", "secondary", "other")},
        "lead_sponsor": lead["name"], "sponsor_class": lead.agency_class,
        "n_collaborators": len(collab),
        "industry_collaborator": bool((collab.agency_class == "INDUSTRY")
                                      .any()),
        "nih_collaborator": bool((collab.agency_class == "NIH").any()),
        "fda_drug": _tri(s.is_fda_regulated_drug),
        "fda_device": _tri(s.is_fda_regulated_device),
        "dmc": _tri(s.has_dmc),
        "n_sites": _num(c.number_of_facilities) or 0,
        "us_site": _tri(c.has_us_facility),
        "countries": list(t["countries"].name),
        "min_age": _num(c.minimum_age_num),
        "min_age_unit": c.minimum_age_unit or "Years",
        "max_age": _num(c.maximum_age_num),
        "max_age_unit": c.maximum_age_unit or "Years",
        "gender": e.gender, "age_groups": groups,
        "healthy_volunteers": _tri(e.healthy_volunteers),
        "intervention_types": types,
        "n_interventions": len(t["interventions"]),
        "conditions": list(t["conditions"].name), "areas": areas,
        "start_date": s.start_date,
        "registration_date": s.study_first_submitted_date,
        "brief_summary": txt["brief_summary"],
        "detailed_description": txt["detailed_description"],
        "inclusion": elig.inclusion_text, "exclusion": elig.exclusion_text,
        "criteria_split": bool(elig.split_found),
        "outcomes": txt["outcomes"],
    }


def _fit(draft):
    """Values the form cannot show as they are: registry categories outside
    the model's lists become Other, age units are named in the plural."""
    for key, cat in CATEGORY_KEYS.items():
        v = draft[key] or ""
        if v and v not in C[cat]:
            draft[key] = UNLISTED
    for key in ("min_age_unit", "max_age_unit"):
        u = str(draft[key] or "Years").strip().rstrip("s").capitalize() + "s"
        draft[key] = u if u in AGE_UNITS else "Years"
    allowed = set(sf.INTERVENTION_TYPES)
    draft["intervention_types"] = [x for x in draft["intervention_types"]
                                   if x in allowed]
    return draft


def from_study(study):
    """The draft of an API record."""
    return _fit(from_tables(ctgov.aact_tables(study)))


# ---------------------------------------------------------------------------
# draft -> AACT-style tables (the same shape ctgov.aact_tables makes)
# ---------------------------------------------------------------------------

def _tf(v):
    return {"yes": "t", "no": "f"}.get(v, "")


def _s(v):
    return "" if v in ("", None) else str(int(v)) if float(v) == int(
        float(v)) else str(v)


def _lines(text):
    return [x.strip() for x in str(text or "").split("\n") if x.strip()]


def criteria(draft):
    """Eligibility text the pipeline splits back into the same items."""
    inc, exc = _lines(draft["inclusion"]), _lines(draft["exclusion"])
    bullet = lambda items: "\n".join(f"- {x}" for x in items)  # noqa: E731
    if not draft.get("criteria_split", True) and not exc:
        return bullet(inc)
    if not inc and not exc:
        return ""
    return (f"Inclusion Criteria:\n{bullet(inc)}\n\n"
            f"Exclusion Criteria:\n{bullet(exc)}")


def tables(draft, nct):
    """The AACT-style tables of a validated draft."""
    d = {k: ("UNLISTED" if v == UNLISTED else v) for k, v in draft.items()}
    interventional = d["study_type"] == "INTERVENTIONAL"
    n_sites = int(d["n_sites"] or 0)
    studies = {
        "nct_id": nct, "overall_status": "", "study_type": d["study_type"],
        "phase": d["phase"],
        "number_of_arms": _s(d["n_arms"]) if interventional else "",
        "number_of_groups": "" if interventional else _s(d["n_arms"]),
        "has_dmc": _tf(d["dmc"]),
        "is_fda_regulated_drug": _tf(d["fda_drug"]),
        "is_fda_regulated_device": _tf(d["fda_device"]),
        "start_date": d["start_date"],
        "study_first_submitted_date": d["registration_date"],
    }
    roles = set(d["masked_roles"])
    designs = {"nct_id": nct, **{k: d[k] for k in (
        "allocation", "intervention_model", "observational_model",
        "primary_purpose", "time_perspective", "masking")},
        **{col: "t" if role in roles else "f"
           for role, col in ctgov.MASK_ROLES.items()}}
    calculated = {
        "nct_id": nct, "number_of_facilities": str(n_sites),
        "has_us_facility": _tf(d["us_site"]) if n_sites else "",
        "has_single_facility": ("t" if n_sites == 1 else "f") if n_sites
        else "",
        "minimum_age_num": _s(d["min_age"]),
        "minimum_age_unit": d["min_age_unit"] if d["min_age"] != "" else "",
        "maximum_age_num": _s(d["max_age"]),
        "maximum_age_unit": d["max_age_unit"] if d["max_age"] != "" else "",
        **{f"number_of_{k}_outcomes_to_measure": _s(d[f"n_{k}_outcomes"])
           for k in ("primary", "secondary", "other")},
    }
    groups = set(d["age_groups"])
    eligibilities = {
        "nct_id": nct, "gender": d["gender"],
        "healthy_volunteers": _tf(d["healthy_volunteers"]),
        **{col: ("t" if g in groups else "f") if groups else ""
           for g, col in (("ADULT", "adult"), ("CHILD", "child"),
                          ("OLDER_ADULT", "older_adult"))},
        "criteria": criteria(d),
    }
    sponsors = [{"nct_id": nct, "agency_class": d["sponsor_class"],
                 "lead_or_collaborator": "lead", "name": d["lead_sponsor"]}]
    classes = (["INDUSTRY"] if d["industry_collaborator"] else []) \
        + (["NIH"] if d["nih_collaborator"] else [])
    classes += ["OTHER"] * max(0, int(d["n_collaborators"] or 0)
                               - len(classes))
    sponsors += [{"nct_id": nct, "agency_class": c, "name": "",
                  "lead_or_collaborator": "collaborator"} for c in classes]
    types = list(d["intervention_types"])
    n_int = max(int(d["n_interventions"] or 0), len(types))
    rows = types + [types[0] if types else ""] * (n_int - len(types))
    return {
        "studies": pd.DataFrame([studies]),
        "designs": pd.DataFrame([designs]),
        "calculated_values": pd.DataFrame([calculated]),
        "eligibilities": pd.DataFrame([eligibilities]),
        "sponsors": pd.DataFrame(sponsors),
        "countries": pd.DataFrame([{"nct_id": nct, "name": n}
                                   for n in d["countries"]],
                                  columns=["nct_id", "name"]),
        "interventions": pd.DataFrame(
            [{"nct_id": nct, "intervention_type": x} for x in rows],
            columns=["nct_id", "intervention_type"]),
        "conditions": pd.DataFrame([{"nct_id": nct, "name": n}
                                    for n in d["conditions"]],
                                   columns=["nct_id", "name"]),
        "browse_conditions": pd.DataFrame(
            [{"nct_id": nct, "downcase_mesh_term": a} for a in d["areas"]],
            columns=["nct_id", "downcase_mesh_term"]),
        # the counts come from calculated_values; this row carries the text
        "design_outcomes": pd.DataFrame(
            [{"nct_id": nct, "outcome_type": "primary",
              "measure": d["outcomes"], "description": ""}]
            if d["outcomes"] else [],
            columns=["nct_id", "outcome_type", "measure", "description"]),
        "official_title": d["official_title"],
        "brief_title": d["brief_title"],
        "brief_summary": d["brief_summary"],
        "detailed_description": d["detailed_description"],
        "why_stopped": "",
    }


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def clean(raw):
    """A complete, validated draft from what the page sent: every field
    present, values from the real category lists, numbers in range, text
    within limits. Raises ValueError naming the field."""
    if not isinstance(raw, dict):
        raise ValueError("the form data is not an object")
    out = defaults()
    for key, (k, label, kind, opts, default, _) in FIELDS.items():
        v = raw.get(key, default)
        allowed = [o[0] for o in opts] if opts else None
        if kind in ("text", "textarea"):
            v = "" if v is None else str(v).strip()
            if len(v) > (1000 if kind == "text" else TEXT_LIMIT):
                raise ValueError(f"{label} is too long")
        elif kind == "select":
            v = "" if v is None else str(v)
            if v not in allowed:
                raise ValueError(f"{label}: choose one of the options")
        elif kind == "multi":
            v = [str(x) for x in (v or [])]
            if any(x not in allowed for x in v):
                raise ValueError(f"{label}: choose from the options")
            v = list(dict.fromkeys(v))
        elif kind == "check":
            v = bool(v)
        elif kind == "lines":
            v = _lines("\n".join(v) if isinstance(v, list) else v)
            if len(v) > 300 or any(len(x) > 300 for x in v):
                raise ValueError(f"{label}: too many or too long lines")
        elif kind == "number":
            if v in ("", None):
                v = ""
            else:
                try:
                    v = float(v)
                except (TypeError, ValueError):
                    raise ValueError(f"{label} must be a number")
                hi = 10000 if key == "n_sites" else 1000
                if not 0 <= v <= hi:
                    raise ValueError(f"{label} must be between 0 and {hi}")
                v = int(v) if v == int(v) else v
        elif kind == "date":
            v = "" if v is None else str(v).strip()
            if v and not DATE_RE.match(v):
                raise ValueError(f"{label}: use YYYY-MM-DD or YYYY-MM")
        out[key] = v
    out["criteria_split"] = bool(raw.get("criteria_split", True))
    if not (out["brief_title"] or out["official_title"]):
        raise ValueError("Give the trial a title")
    for k in ("n_arms", "n_primary_outcomes", "n_secondary_outcomes",
              "n_other_outcomes", "n_collaborators", "n_interventions",
              "n_sites"):
        if out[k] != "" and out[k] != int(out[k]):
            raise ValueError(f"{FIELDS[k][1]} must be a whole number")
    if not out["registration_date"]:
        out["registration_date"] = date.today().isoformat()
    return out


def draft_id(draft):
    """A stable id for a draft: DRAFT and 8 hex digits."""
    blob = json.dumps(draft, sort_keys=True, default=str).encode()
    return "DRAFT" + hashlib.sha256(blob).hexdigest()[:8].upper()
