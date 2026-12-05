"""Group recorded stop reasons (`why_stopped`) into themes.

Simple keyword rules, so the grouping is transparent and testable. A reason
can have several themes ("slow accrual due to COVID-19" is both enrollment
and covid). The task's six themes are kept, and two more that are very
common for trials registered in 2019 are split out of "other": COVID-19
disruption and investigator, site or regulatory problems.
"""

import re

THEMES = {
    "enrollment": "Enrollment or recruitment",
    "funding": "Funding",
    "sponsor_decision": "Sponsor or business decision",
    "safety": "Safety",
    "efficacy": "Efficacy or futility",
    "covid": "COVID-19 disruption",
    "operations": "Investigator, site or regulatory issues",
    "other": "Other",
}

_PATTERNS = {
    "enrollment": r"recruit|enrol|accru|accrual|inclusion rate|"
                  r"(no|few|insufficient|lack of|not enough|low number of|"
                  r"limited)\s+(eligible\s+)?(patients|subjects|participants|"
                  r"volunteers|cases)|sample size|patient pool|"
                  r"(patients|subjects|participants) (were )?(not )?"
                  r"(enrolled|recruited|included|available)|"
                  r"no (one|participants?|subjects?|patients?) (was |were )?"
                  r"(enrolled|recruited)|unable to (find|identify) "
                  r"(eligible )?(patients|subjects|participants)|"
                  r"screen fail|(challenges|difficult\w*) in inclusion|"
                  r"end of inclusion|eligible (patients|subjects|participants)",
    "funding": r"fund|financ|budget|grant|money|insolven|bankrupt|"
               r"\bcosts?\b|economic",
    "sponsor_decision": r"sponsor|company|business|strateg|portfolio|"
                        r"development (program|plan)|corporate|commercial|"
                        r"decision|prioriti|partner|collaboration|agreement|"
                        r"discontinue[ds]? (the )?"
                        r"(development|program)|acqui(red|sition)|merger",
    "safety": r"safety|adverse|toxicit|side[- ]effect|death|died|"
              r"\bsaes?\b|harm|hepatotox|complication|tolerab",
    "efficacy": r"efficacy|futil|lack of (benefit|effect|response|activity)|"
                r"ineffective|not effective|interim analys|did not meet|"
                r"no (significant )?(difference|benefit|effect)|"
                r"primary (end ?point|outcome) (was )?not|"
                r"insufficient (activity|response|efficacy)|"
                r"no (pr|cr|objective response|responses?) |"
                r"(additional|no) clinical benefit",
    "covid": r"covid|coronavirus|sars-?cov|pandemic",
    "operations": r"\bpi\b|principal investigator|investigator|"
                  r"left (the )?(institution|university|hospital|company)|"
                  r"staff|personnel|\bsites?\b|\birb\b|ethic|regulat|"
                  r"approval|\bfda\b|\bema\b|drug supply|supply|manufactur|"
                  r"logistic|contract|feasib|resources|device|protocol "
                  r"(amendment|change|redesign|modification|updates?)|redesign|"
                  r"faculty|equipment",
}
_COMPILED = {k: re.compile(v, re.IGNORECASE) for k, v in _PATTERNS.items()}

# "not based on safety or efficacy", "unrelated to safety": negated
# mentions do not count.
_NEGATED = re.compile(
    r"\b(not|no|nor|without|unrelated to|independent of)\b[^.;]{0,40}?"
    r"\b(safety|efficacy|adverse)\b[^.;]*", re.IGNORECASE)


def classify(reason):
    """Themes of one recorded stop reason (a list, never empty)."""
    text = (reason or "").strip()
    if not text:
        return ["other"]
    cleaned = _NEGATED.sub(" ", text)
    found = [t for t, rx in _COMPILED.items() if rx.search(cleaned)]
    # "Sponsor decision" alone is the theme only when no more specific
    # reason is given ("sponsor terminated due to slow enrollment" is
    # enrollment).
    specific = [t for t in found if t != "sponsor_decision"]
    if "sponsor_decision" in found and specific and not re.search(
            r"strateg|business|portfolio|company decision|"
            r"sponsor decision|sponsor's decision|commercial|corporate",
            cleaned, re.IGNORECASE):
        found = specific
    return found or ["other"]


def label(theme):
    return THEMES.get(theme, theme)
