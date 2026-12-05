import json


async def echo_first_evidence(system, prompt, schema, model=None, **kw):
    pack, _ = json.JSONDecoder().raw_decode(prompt.split("(JSON):\n", 1)[1])
    ev = pack["evidence"][0]
    return {"declined": False, "summary": "s",
            "likely_reasons": [{"theme": "enrollment", "explanation": "e",
                                "citations": [{"nct_id": ev["nct_id"],
                                               "quote": ev["recorded_reason"]
                                               }]}],
            "risk_factors": [], "design_suggestions": []}
