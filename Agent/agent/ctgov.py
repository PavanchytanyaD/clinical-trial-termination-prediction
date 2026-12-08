"""Trials from the ClinicalTrials.gov API v2, turned into the champion
model's inputs.

A study's JSON is mapped onto one-row versions of the AACT tables the data
pipeline reads (studies, designs, calculated_values, eligibilities,
sponsors, countries, interventions, conditions, browse_conditions,
design_outcomes), and then the pipeline's own feature code
(src/features/structured_features.py and text_cleaning.py) builds the 155
structured features and the six cleaned text fields from them. So a trial
from the API gets exactly the feature definitions the model was trained on;
what can differ is the registry content itself (the API serves today's
record, the data version a snapshot).

The text fields are turned into BioBERT vectors by agent/textvec.py.

    fetch(nct)             the study JSON (cached for a few minutes)
    build(study)           Built: features, texts, record, outcome
    search(...)            recruiting studies for the "Find a trial" list
"""

import json
import logging
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import OrderedDict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from agent import config

if str(config.REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(config.REPO_ROOT))

from src.bias.slicing import age_group_slice, region_slice  # noqa: E402
from src.features import structured_features as sf  # noqa: E402
from src.features.text_cleaning import (clean_text,  # noqa: E402
                                        split_eligibility)

logger = logging.getLogger(__name__)

API = "https://clinicaltrials.gov/api/v2"
TIMEOUT = 20
USER_AGENT = "TrialSight/1.0 (clinical trial stop-risk research tool)"
# v2 masking roles -> AACT designs columns
MASK_ROLES = {"PARTICIPANT": "subject_masked",
              "CARE_PROVIDER": "caregiver_masked",
              "INVESTIGATOR": "investigator_masked",
              "OUTCOMES_ASSESSOR": "outcomes_assessor_masked"}
STOPPED = ("TERMINATED", "WITHDRAWN", "SUSPENDED")


class NotFound(LookupError):
    """ClinicalTrials.gov has no study with this NCT number."""


class Unavailable(RuntimeError):
    """ClinicalTrials.gov did not answer (network, timeout, 5xx)."""


# ---------------------------------------------------------------------------
# HTTP with a small time-limited cache
# ---------------------------------------------------------------------------

class TTLCache:
    """At most `size` entries, each kept for `ttl` seconds."""

    def __init__(self, size=256, ttl=300):
        self.size, self.ttl = size, ttl
        self.data = OrderedDict()
        self.lock = threading.Lock()

    def get(self, key):
        with self.lock:
            hit = self.data.get(key)
            if hit is None or time.monotonic() - hit[0] > self.ttl:
                self.data.pop(key, None)
                return None
            self.data.move_to_end(key)
            return hit[1]

    def put(self, key, value):
        with self.lock:
            self.data[key] = (time.monotonic(), value)
            self.data.move_to_end(key)
            while len(self.data) > self.size:
                self.data.popitem(last=False)


_CACHE = TTLCache()


def get_json(path, params=None, opener=None):
    """GET API + path (cached); NotFound on 404, Unavailable otherwise."""
    url = f"{API}{path}"
    if params:
        url += "?" + urllib.parse.urlencode(params)
    hit = _CACHE.get(url)
    if hit is not None:
        return hit
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT,
                                               "Accept": "application/json"})
    try:
        with (opener or urllib.request.urlopen)(req, timeout=TIMEOUT) as r:
            body = json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise NotFound(path) from exc
        raise Unavailable(f"ClinicalTrials.gov answered {exc.code}") from exc
    except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
        raise Unavailable(f"ClinicalTrials.gov is not reachable: {exc}") \
            from exc
    _CACHE.put(url, body)
    return body


def fetch(nct):
    """The study JSON of one NCT number."""
    return get_json(f"/studies/{nct}")


# ---------------------------------------------------------------------------
# v2 JSON -> one-row AACT tables
# ---------------------------------------------------------------------------

def _tf(value):
    """A JSON boolean as an AACT flat-file flag ('t', 'f' or '')."""
    return "t" if value is True else "f" if value is False else ""


def _age(text):
    """'18 Years' -> ('18', 'Years'); missing -> ('', '')."""
    parts = (text or "").split()
    return (parts[0], parts[1]) if len(parts) >= 2 else ("", "")


def aact_tables(study):
    """The AACT tables of one study, as the pipeline reads them (strings,
    't'/'f' flags, '' for missing)."""
    ps = study.get("protocolSection", {})
    ident = ps.get("identificationModule", {})
    status = ps.get("statusModule", {})
    design = ps.get("designModule", {})
    info = design.get("designInfo", {})
    oversight = ps.get("oversightModule", {})
    elig = ps.get("eligibilityModule", {})
    spons = ps.get("sponsorCollaboratorsModule", {})
    arms = ps.get("armsInterventionsModule", {})
    outcomes = ps.get("outcomesModule", {})
    conds = ps.get("conditionsModule", {})
    locs = ps.get("contactsLocationsModule", {}).get("locations") or []
    derived = study.get("derivedSection", {})
    nct = ident.get("nctId", "")

    phases = design.get("phases") or []
    n_groups = len(arms.get("armGroups") or [])
    interventional = design.get("studyType") == "INTERVENTIONAL"
    studies = {
        "nct_id": nct, "overall_status": status.get("overallStatus", ""),
        "study_type": design.get("studyType", ""),
        "phase": "/".join(phases),
        "number_of_arms": str(n_groups) if interventional and n_groups
        else "",
        "number_of_groups": str(n_groups) if not interventional and n_groups
        else "",
        "has_dmc": _tf(oversight.get("oversightHasDmc")),
        "is_fda_regulated_drug": _tf(oversight.get("isFdaRegulatedDrug")),
        "is_fda_regulated_device": _tf(oversight.get("isFdaRegulatedDevice")),
        "start_date": (status.get("startDateStruct") or {}).get("date", ""),
        "study_first_submitted_date": status.get("studyFirstSubmitDate", ""),
    }
    masked = set((info.get("maskingInfo") or {}).get("whoMasked") or [])
    designs = {
        "nct_id": nct,
        "allocation": info.get("allocation", ""),
        "intervention_model": info.get("interventionModel", ""),
        "observational_model": info.get("observationalModel", ""),
        "primary_purpose": info.get("primaryPurpose", ""),
        "time_perspective": info.get("timePerspective", ""),
        "masking": (info.get("maskingInfo") or {}).get("masking", ""),
        **{col: _tf(role in masked) for role, col in MASK_ROLES.items()},
    }
    lo, lo_u = _age(elig.get("minimumAge"))
    hi, hi_u = _age(elig.get("maximumAge"))
    countries = [x.get("country") for x in locs if x.get("country")]
    calculated = {
        "nct_id": nct,
        # AACT counts 0 facilities (not missing) when no site is listed
        "number_of_facilities": str(len(locs)),
        "has_us_facility": _tf("United States" in countries) if locs else "",
        "has_single_facility": _tf(len(locs) == 1) if locs else "",
        "minimum_age_num": lo, "minimum_age_unit": lo_u,
        "maximum_age_num": hi, "maximum_age_unit": hi_u,
        **{f"number_of_{k}_outcomes_to_measure":
           str(len(outcomes.get(f"{k}Outcomes") or []))
           for k in ("primary", "secondary", "other")},
    }
    ages = set(elig.get("stdAges") or [])
    eligibilities = {
        "nct_id": nct, "gender": elig.get("sex", ""),
        "healthy_volunteers": _tf(elig.get("healthyVolunteers")),
        "adult": _tf("ADULT" in ages) if ages else "",
        "child": _tf("CHILD" in ages) if ages else "",
        "older_adult": _tf("OLDER_ADULT" in ages) if ages else "",
        "criteria": elig.get("eligibilityCriteria", ""),
    }
    lead = spons.get("leadSponsor") or {}
    sponsors = [{"nct_id": nct, "agency_class": lead.get("class", ""),
                 "lead_or_collaborator": "lead", "name": lead.get("name", "")}]
    sponsors += [{"nct_id": nct, "agency_class": c.get("class", ""),
                  "lead_or_collaborator": "collaborator",
                  "name": c.get("name", "")}
                 for c in spons.get("collaborators") or []]
    removed = (derived.get("miscInfoModule") or {}).get("removedCountries") \
        or []
    country_rows = [{"nct_id": nct, "name": n}
                    for n in dict.fromkeys(countries + list(removed))]
    interventions = [{"nct_id": nct, "intervention_type": i.get("type", "")}
                     for i in arms.get("interventions") or []]
    conditions = [{"nct_id": nct, "name": c}
                  for c in conds.get("conditions") or []]
    browse = derived.get("conditionBrowseModule") or {}
    mesh = [m.get("term", "") for m in (browse.get("meshes") or [])
            + (browse.get("ancestors") or [])]
    browse_rows = [{"nct_id": nct, "downcase_mesh_term": t.lower()}
                   for t in dict.fromkeys(mesh) if t]
    design_outcomes = [{"nct_id": nct, "outcome_type": kind,
                        "measure": o.get("measure", ""),
                        "description": o.get("description", "")}
                       for kind in ("primary", "secondary", "other")
                       for o in outcomes.get(f"{kind}Outcomes") or []]
    return {
        "studies": pd.DataFrame([studies]),
        "designs": pd.DataFrame([designs]),
        "calculated_values": pd.DataFrame([calculated]),
        "eligibilities": pd.DataFrame([eligibilities]),
        "sponsors": pd.DataFrame(sponsors),
        "countries": pd.DataFrame(country_rows, columns=["nct_id", "name"]),
        "interventions": pd.DataFrame(interventions,
                                      columns=["nct_id", "intervention_type"]),
        "conditions": pd.DataFrame(conditions, columns=["nct_id", "name"]),
        "browse_conditions": pd.DataFrame(
            browse_rows, columns=["nct_id", "downcase_mesh_term"]),
        "design_outcomes": pd.DataFrame(
            design_outcomes,
            columns=["nct_id", "outcome_type", "measure", "description"]),
        "official_title": ident.get("officialTitle", ""),
        "brief_title": ident.get("briefTitle", ""),
        "brief_summary": (ps.get("descriptionModule") or {})
        .get("briefSummary", ""),
        "detailed_description": (ps.get("descriptionModule") or {})
        .get("detailedDescription", ""),
        "why_stopped": status.get("whyStopped", ""),
    }


# ---------------------------------------------------------------------------
# AACT tables -> features, text, record (the pipeline's own code)
# ---------------------------------------------------------------------------

def structured(t):
    """The 155 structured features, built as build_features() builds them
    (src/features/structured_features.py), for one trial."""
    index = pd.Index(t["studies"].nct_id, name="nct_id")
    counts = sf.criteria_counts(t["eligibilities"][["nct_id", "criteria"]])
    area_rows = t["browse_conditions"][
        t["browse_conditions"].downcase_mesh_term.isin(sf.THERAPEUTIC_AREAS)]
    features = pd.concat([
        sf.study_features(t["studies"], index),
        sf.design_features(t["designs"], index),
        sf.calculated_features(t["calculated_values"], index),
        sf.eligibility_features(t["eligibilities"], counts, index),
        sf.sponsor_features(t["sponsors"], index),
        sf.country_features(t["countries"], index),
        sf.intervention_features(t["interventions"], index),
        sf.condition_features(t["conditions"], area_rows, index),
    ], axis=1)
    features = sf.fill_missing(features)
    return {k: float(v) for k, v in features.iloc[0].items()}


def texts(t):
    """The six text fields, cleaned as the pipeline's text stage cleans them
    (src/features/build_text_sample.py)."""
    e = split_eligibility(t["eligibilities"].criteria.iloc[0])
    outs = []
    order = {"primary": 0, "secondary": 1}
    for kind, measure, desc in t["design_outcomes"][
            ["outcome_type", "measure", "description"]].itertuples(
                index=False):
        text = clean_text(measure)
        if desc:
            d = clean_text(desc)
            text = f"{text}: {d}" if text else d
        if text:
            outs.append((order.get(kind, 2), text))
    title = t["official_title"] or t["brief_title"]
    return {"title": clean_text(title),
            "brief_summary": clean_text(t["brief_summary"]),
            "detailed_description": clean_text(t["detailed_description"]),
            "inclusion": e.inclusion_text, "exclusion": e.exclusion_text,
            "outcomes": "\n".join(x for _, x in sorted(outs,
                                                       key=lambda p: p[0]))}


def slices(t):
    """The index's slice fields (src/bias/slicing.py): phase, sponsor class,
    region, therapeutic areas, age group."""
    s, e = t["studies"].iloc[0], t["eligibilities"]
    countries = "|".join(sorted(set(t["countries"].name)))
    areas = "|".join(sorted(set(t["browse_conditions"].downcase_mesh_term)
                            & set(sf.THERAPEUTIC_AREAS)))
    frame = pd.DataFrame([{"countries": countries}])
    return {
        "phase": s.phase or "UNKNOWN",
        "sponsor_class": t["sponsors"].agency_class.iloc[0] or "UNKNOWN",
        "region": region_slice(frame).iloc[0],
        "therapeutic_area": areas or "UNKNOWN",
        "age_group": age_group_slice(e).iloc[0],
    }


@dataclass
class Built:
    """One trial from the API, ready for the scorer, the index and the
    page."""
    nct_id: str
    features: dict
    texts: dict
    record: dict
    status: str
    why_stopped: str
    locations: list


def build(study):
    """Features, text, an index-style record and the outcome of a study."""
    locs = (study.get("protocolSection", {}).get("contactsLocationsModule")
            or {}).get("locations") or []
    return build_tables(aact_tables(study), locs)


def build_tables(t, locations=()):
    """Features, text, an index-style record and the outcome from the
    AACT-style tables of one trial (from the API, or from a trial typed in
    on the page, agent/draft.py)."""
    feats = structured(t)
    txt = texts(t)
    s = t["studies"].iloc[0]
    nct = s.nct_id
    status = s.overall_status or ""
    why = (t["why_stopped"] or "").strip()
    conds = list(dict.fromkeys(t["conditions"].name))
    lead = t["sponsors"].iloc[0]
    from agent.index import DESIGN_FIELDS
    record = {
        "nct_id": nct, "label": None, "split": "live",
        **{f: feats.get(f, np.nan) for f in DESIGN_FIELDS},
        "registered": s.study_first_submitted_date,
        "start_date": s.start_date,
        "brief_title": t["brief_title"] or t["official_title"],
        "official_title": t["official_title"],
        "overall_status": status, "phase_raw": s.phase,
        "why_stopped": why,
        **slices(t),
        "lead_sponsor": lead["name"],
        "conditions": "; ".join(conds[:6]),
        **txt,
        "stopped": status in STOPPED, "themes": "", "in_index": False,
    }
    return Built(nct, feats, txt, record, status, why, list(locations))


# ---------------------------------------------------------------------------
# Recruiting studies for "Find a trial to join"
# ---------------------------------------------------------------------------

OPEN = ("RECRUITING", "NOT_YET_RECRUITING", "ENROLLING_BY_INVITATION")
SEARCH_FIELDS = ",".join([
    "NCTId", "BriefTitle", "OverallStatus", "Phase", "LeadSponsorName",
    "LocationFacility", "LocationCity", "LocationState", "LocationCountry",
    "LocationStatus", "Condition"])


def _place(loc):
    return ", ".join(x for x in (loc.get("city"), loc.get("state"),
                                 loc.get("country")) if x)


def nearest(locations, where, n=3):
    """Up to n sites, those matching the place typed first, recruiting
    sites before others."""
    where = (where or "").strip().lower()
    words = [w for w in where.replace(",", " ").split() if len(w) > 1]

    def rank(loc):
        place = " ".join(str(loc.get(k, "")) for k in
                         ("facility", "city", "state", "country")).lower()
        hit = sum(w in place for w in words)
        return (-hit, loc.get("status") != "RECRUITING")
    out = []
    for loc in sorted(locations, key=rank)[:n]:
        out.append({"facility": loc.get("facility", ""),
                    "place": _place(loc),
                    "recruiting": loc.get("status") == "RECRUITING"})
    return out


def search(cond, where="", statuses=OPEN, page_token=None, page_size=10,
           opener=None):
    """One page of studies for a condition (and a place), with the given
    statuses: {total, next, studies: [{nct_id, title, status, phases,
    sponsor, conditions, locations, n_locations}]}."""
    params = {"query.cond": cond, "filter.overallStatus": "|".join(statuses),
              "pageSize": page_size, "countTotal": "true",
              "fields": SEARCH_FIELDS, "sort": "@relevance"}
    if where:
        params["query.locn"] = where
    if page_token:
        params["pageToken"] = page_token
    body = get_json("/studies", params, opener=opener)
    rows = []
    for st in body.get("studies") or []:
        ps = st.get("protocolSection", {})
        locs = (ps.get("contactsLocationsModule") or {}).get("locations") \
            or []
        rows.append({
            "nct_id": ps.get("identificationModule", {}).get("nctId", ""),
            "title": ps.get("identificationModule", {}).get("briefTitle", ""),
            "status": ps.get("statusModule", {}).get("overallStatus", ""),
            "phases": (ps.get("designModule") or {}).get("phases") or [],
            "sponsor": ((ps.get("sponsorCollaboratorsModule") or {})
                        .get("leadSponsor") or {}).get("name", ""),
            "conditions": (ps.get("conditionsModule") or {})
            .get("conditions") or [],
            "locations": nearest(locs, where),
            "n_locations": len(locs),
        })
    return {"total": body.get("totalCount"), "next": body.get("nextPageToken"),
            "studies": rows}
