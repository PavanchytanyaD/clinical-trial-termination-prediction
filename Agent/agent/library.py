"""Write reports for a set of trials into Agent/library/, the reports the
web page shows without calling Claude (and the ones shipped in the image).

    python -m agent.library NCT04174911 NCT04186377 ...

A trial that already has a report in the library is skipped. Reports are
written one at a time, so the Claude login is not hit in parallel.
"""

import argparse
import asyncio
import json
import logging

from agent.runner import Explainer
from agent.service import LIBRARY_DIR

logger = logging.getLogger("library")


async def main(ids):
    LIBRARY_DIR.mkdir(parents=True, exist_ok=True)
    ex = Explainer()
    for nct in ids:
        out = LIBRARY_DIR / f"{nct}.json"
        if out.exists():
            logger.info("%s: already in the library", nct)
            continue
        state = await ex.explain(nct)
        rep = state["report"]
        rep.pop("actual_outcome", None)
        out.write_text(json.dumps(rep, indent=2, default=str))
        cc = rep.get("citation_check") or {}
        logger.info("%s: %s, citations %s/%s", nct,
                    "declined" if rep.get("declined") else "written",
                    cc.get("n_valid"), cc.get("n_citations"))


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nct_ids", nargs="+")
    asyncio.run(main(parser.parse_args().nct_ids))
