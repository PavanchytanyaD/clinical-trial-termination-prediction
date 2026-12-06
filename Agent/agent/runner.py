"""Load the agent's resources once and run the graph for one trial."""

import logging
from functools import lru_cache

from agent import config, data
from agent.graph import Resources, build_graph

logger = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def default_resources():
    """The index and the champion scorer of the configured data version,
    downloaded and built if needed.
    """
    from agent.index import TrialIndex
    from agent.scoring import get_scorer

    data.download()
    data.download_model()
    return Resources(index=TrialIndex.load(), scorer=get_scorer())


class Explainer:
    """Runs the explainer graph for one trial at a time; builds the graph once.
    """
    def __init__(self, resources=None):
        """Use the given resources (tests pass stubs) or load the real index
        and model.
        """
        self.resources = resources or default_resources()
        self.graph = build_graph(self.resources)

    async def stream(self, nct_id):
        """Run the graph and yield ("step", node_name, node_output) after
        every node, then ("done", None, final_state)."""
        state = {}
        async for mode, chunk in self.graph.astream(
                {"nct_id": nct_id}, stream_mode=["updates", "values"]):
            if mode == "values":
                state = chunk
            else:
                for node, update in chunk.items():
                    yield "step", node, update or {}
        yield "done", None, state

    async def explain(self, nct_id, show_outcome=False):
        """Final graph state for one trial (report, markdown, html)."""
        state = await self.graph.ainvoke({"nct_id": nct_id})
        if show_outcome:
            rec = self.resources.index.record(state["nct_id"])
            state["report"]["actual_outcome"] = {
                "overall_status": rec["overall_status"],
                "why_stopped": rec["why_stopped"]}
            from agent import report
            state["markdown"] = report.to_markdown(state["report"])
            state["html"] = report.to_html(state["report"])
        return state


def save(state, out_dir=None):
    """Write a run's report as Markdown and HTML into out_dir (default
    config.REPORTS_DIR); returns both paths.
    """
    out = out_dir or config.REPORTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    nct = state["nct_id"]
    md, html = out / f"{nct}.md", out / f"{nct}.html"
    md.write_text(state["markdown"])
    html.write_text(state["html"])
    return md, html
