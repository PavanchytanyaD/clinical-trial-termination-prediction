"""Settings and the work folder shared by all stages of one run."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

PIPELINE_DIR = Path(__file__).resolve().parents[1]   # Model-Pipeline/
PARAMS = PIPELINE_DIR / "params.yaml"


def load_params(path: str | Path = PARAMS) -> dict[str, Any]:
    """Read params.yaml as a dict."""
    return yaml.safe_load(Path(path).read_text())


class Context:
    """One run of the pipeline: settings, the local work folder and a small
    state file that later stages read (run id, snapshot, MLflow run)."""

    def __init__(self, work: str | Path, params: dict[str, Any],
                 snapshot: str | None = None, source: str | None = None) -> None:
        """Create the run's work folder; snapshot and source, when given,
        override params.yaml for this run.
        """
        self.work = Path(work)
        self.work.mkdir(parents=True, exist_ok=True)
        self.params = params
        # Command-line values override params.yaml for this run.
        if snapshot:
            self.params["data"]["snapshot"] = snapshot
        if source:
            self.params["data"]["source"] = source

    def path(self, *parts: str) -> Path:
        """Path inside the work folder; its parent folder is created."""
        p = self.work.joinpath(*parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def read_json(self, name: str) -> Any:
        """Read a JSON file from the work folder."""
        return json.loads(self.path(name).read_text())

    def write_json(self, name: str, obj: Any) -> None:
        """Write obj as JSON to the work folder (numpy values become plain)."""
        self.path(name).write_text(json.dumps(obj, indent=2, default=_plain))

    @property
    def state(self) -> dict[str, Any]:
        """Contents of state.json, or {} before the first update."""
        p = self.path("state.json")
        return json.loads(p.read_text()) if p.exists() else {}

    def update_state(self, **values: Any) -> None:
        """Merge values into state.json (later values win)."""
        self.write_json("state.json", {**self.state, **values})


def _plain(value: Any) -> Any:
    """JSON for numpy numbers and paths."""
    if hasattr(value, "item"):
        return value.item()
    return str(value)
