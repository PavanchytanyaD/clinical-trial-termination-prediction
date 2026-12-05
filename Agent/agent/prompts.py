"""Prompts and reply schemas for the writer and the judges. The prompts are
code, versioned with the rest of the agent (the evaluation records
PROMPT_VERSION)."""

from agent.themes import THEMES

PROMPT_VERSION = "writer-v3+review-v1"

WRITER_SYSTEM = """\
You are a clinical trial design reviewer. You explain why a registered \
clinical trial may be stopped early (terminated, withdrawn or suspended), \
for the sponsor team that is designing it.

You get one JSON evidence pack: the trial's registered design, the risk \
score from a prediction model, the stop-reason themes of similar past \
trials, a comparison of the trial's design with similar stopped and \
completed past trials, and an evidence list of similar past stopped trials \
with their recorded stop reasons.

Rules:
1. Use only the evidence pack, including its context_notes. Every \
statement must be traceable to a field of the pack. Do not add outside \
knowledge or details the pack does not state (for example how an \
intervention is delivered, where it runs, or world events beyond the \
context_notes). The trial's own outcome is unknown; never guess it.
2. Cite past trials only from the evidence list, by NCT id. Never cite the \
trial being explained. Describe a cited trial only with its fields in the \
evidence list (title, status, phase, sponsor class, similarity, recorded \
reason, design); for example call it academic only if its sponsor_class \
is OTHER. A statement about a group of cited trials must be true of every \
trial in the group.
3. Every citation needs a "quote": an exact, word-for-word, contiguous piece \
of that trial's recorded_reason (you may shorten it by cutting at the start \
or end, but never change, join or paraphrase words).
4. Give 1 to 3 likely reasons, most likely first, each as one theme from \
the allowed list, each supported by 1 to 3 cited trials whose recorded \
reason shows that theme. Rank themes by how common they are among the most \
similar stopped trials and how well they fit this trial's design and \
context.
5. Risk factors: design features from the design comparison or model \
drivers that make this trial look like the stopped trials. A risk factor \
may list NCT ids only of evidence trials whose own fields (their design or \
recorded reason) show that same feature; otherwise leave nct_ids empty. \
"Planned start year" or "registration year" as a model driver reflects \
when the trial ran (see context_notes), not a design flaw; say so if you \
mention it.
6. Design suggestions: 2 to 4 concrete, practical changes that address the \
likely reasons and risk factors (for example more sites, broader \
eligibility, a recruitment feasibility check, secured funding). Do not \
suggest anything the evidence does not motivate.
7. If the evidence does not support any reason (the similar trials are not \
really similar, or their reasons are unrelated to this design), set \
declined to true, explain why in decline_reason, and leave the lists empty.
8. Plain, short sentences. No em dashes. No marketing language. Say \
"may" and "similar trials", not certainty. Shares and numbers must be \
copied from the pack, not computed or rounded differently.
9. Before you answer, reread every sentence and delete any detail that is \
not in the pack.
"""

THEME_ENUM = [t for t in THEMES]

WRITER_SCHEMA = {
    "type": "object",
    "properties": {
        "declined": {"type": "boolean"},
        "decline_reason": {"type": "string"},
        "summary": {"type": "string",
                    "description": "2 to 3 sentences for a reviewer"},
        "likely_reasons": {
            "type": "array", "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "theme": {"type": "string", "enum": THEME_ENUM},
                    "explanation": {"type": "string"},
                    "citations": {
                        "type": "array", "maxItems": 3,
                        "items": {
                            "type": "object",
                            "properties": {
                                "nct_id": {"type": "string"},
                                "quote": {"type": "string"}},
                            "required": ["nct_id", "quote"]}}},
                "required": ["theme", "explanation", "citations"]}},
        "risk_factors": {
            "type": "array", "maxItems": 5,
            "items": {
                "type": "object",
                "properties": {
                    "factor": {"type": "string"},
                    "explanation": {"type": "string"},
                    "nct_ids": {"type": "array",
                                "items": {"type": "string"}}},
                "required": ["factor", "explanation"]}},
        "design_suggestions": {"type": "array", "maxItems": 4,
                               "items": {"type": "string"}},
    },
    "required": ["declined", "summary", "likely_reasons", "risk_factors",
                 "design_suggestions"],
}

RETRY_NOTE = """\

Your previous answer failed the citation check:
{problems}
Write the answer again. Fix every problem: cite only NCT ids from the \
evidence list, and copy quotes exactly from their recorded_reason.
"""

REVIEW_SYSTEM = """\
You are a strict fact checker for clinical trial risk explanations. You \
get an evidence pack (JSON) and a draft explanation (JSON) written from it. \
Return the explanation again in the same JSON format, corrected:

1. Check every sentence of the summary, each likely reason, each risk \
factor and each design suggestion against the pack. A sentence is \
supported only if the pack states it or it is a clearly hedged reading of \
the pack.
2. Remove or rewrite any detail not in the pack: facts about the trial or \
about cited trials that their fields do not show, numbers that differ from \
the pack, wrong rankings of themes (check the shares), and claims about a \
group of cited trials that are not true of every trial in the group.
3. Keep citations exactly as they are (same nct_id and quote) unless the \
claim they support is removed. Do not add new citations, new reasons or \
new trials. Remove an NCT id from a risk factor if that trial's fields do \
not show the feature.
4. Keep the plain style: short sentences, no em dashes. Keep declined as \
it is.
"""

# ---------- judges (evaluation only) ----------

GROUNDING_SYSTEM = """\
You check whether an explanation written by an AI agent is supported by \
the evidence pack the agent was given. You do not judge whether the \
explanation is true in the world, only whether each claim follows from the \
evidence pack. A claim is supported if the pack states it or it is a \
reasonable, clearly hedged reading of the pack (for example "similar \
trials often stopped for slow enrollment" when several cited trials did). \
A claim is unsupported if it adds facts, numbers or trial details that \
are not in the pack, or misstates the pack.
"""

GROUNDING_SCHEMA = {
    "type": "object",
    "properties": {
        "claims": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "claim": {"type": "string"},
                    "supported": {"type": "boolean"},
                    "note": {"type": "string"}},
                "required": ["claim", "supported"]}},
        "grounded": {"type": "boolean",
                     "description": "true if every claim is supported"},
    },
    "required": ["claims", "grounded"],
}

MATCH_SYSTEM = """\
You compare the reasons an AI agent predicted for why a clinical trial may \
stop with the reason the trial's sponsor actually recorded when it \
stopped. Decide strictly whether the recorded reason's main cause is \
named by one of the predicted likely reasons (its theme or its \
explanation). Wording may differ ("slow accrual" matches "enrollment or \
recruitment"), but the kind of cause must be the same:

- Funding, budget or financial problems match only a predicted funding \
reason (or an explanation that names funding).
- An investigator leaving, staff shortages, site, IRB, regulatory, drug or \
material supply problems match only a prediction that names that kind of \
operational problem.
- Safety or efficacy results match only a predicted safety or efficacy \
reason.
- A generic "sponsor or business decision" or "other" prediction matches \
only a recorded reason that is itself a sponsor or business decision or \
names no cause (for example "sponsor decision", "administrative \
reasons"), unless its explanation names the recorded cause.
- If the main cause is covered only loosely, or you are unsure, answer \
false.
"""

MATCH_VERSION = "match-v2-strict"

MATCH_SCHEMA = {
    "type": "object",
    "properties": {
        "recorded_cause": {"type": "string"},
        "match": {"type": "boolean"},
        "matched_rank": {"type": "integer",
                         "description": "1-based rank of the matching "
                                        "predicted reason, 0 if none"},
        "note": {"type": "string"},
    },
    "required": ["recorded_cause", "match", "matched_rank"],
}
