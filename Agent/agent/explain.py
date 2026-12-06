"""Command line: explain why one trial may stop early.

    python -m agent.explain NCT04201821
    python -m agent.explain NCT04201821 --out reports/ --show-outcome
    AGENT_LLM=off python -m agent.explain NCT04201821   # no Claude call

Writes <NCT>.md and <NCT>.html and prints the Markdown.
"""

import argparse
import asyncio
import json
import logging
from pathlib import Path

from agent.runner import Explainer, save


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("nct_id")
    p.add_argument("--out", type=Path, default=None,
                   help="output folder (default Agent/reports/)")
    p.add_argument("--show-outcome", action="store_true",
                   help="add the trial's recorded outcome at the end (for "
                        "past or test trials; never shown to the agent)")
    p.add_argument("--json", action="store_true",
                   help="also write the report as <NCT>.json")
    p.add_argument("-q", "--quiet", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING if args.quiet else logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")
    state = asyncio.run(Explainer().explain(args.nct_id,
                                            show_outcome=args.show_outcome))
    md, html = save(state, args.out)
    if args.json:
        md.with_suffix(".json").write_text(
            json.dumps(state["report"], indent=2, default=str))
    print(state["markdown"])
    print(f"\nwritten: {md} and {html}")


if __name__ == "__main__":
    main()
