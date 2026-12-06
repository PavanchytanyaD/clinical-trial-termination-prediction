"""Pipeline step 1, data acquisition (adapter around the ingestion code).

Writes one AACT snapshot to data/raw/aact_snapshot/ with a manifest.json.
The source is set in params.yaml (acquire.source):

  sample  placeholder: a small synthetic snapshot (scripts/sample_snapshot.py)
  zip     AACT monthly flat-file export, path or URL (acquire.zip)
  db      AACT cloud PostgreSQL (AACT_USER / AACT_PASSWORD in the environment),
          limited to the trials in acquire.registered_from / registered_to /
          study_types (empty: every trial)

zip and db call src/ingestion/fetch_aact.py (Task 1, data acquisition), so
this step only fixes where the snapshot lands and how it is checked. Every
source must produce the 12 tables in REQUIRED_TABLES, each with an nct_id
column and at least one row (fetch_aact.validate, which raises
DataUnavailableError / DataValidationError from src/error_handling).

    python -m scripts.acquire
"""

from __future__ import annotations

import datetime as dt
import json
import logging
import re
import shutil
from pathlib import Path
from typing import Any

from scripts import sample_snapshot
from scripts.config import RAW_DIR, REQUIRED_TABLES, load_params
from scripts.tracking import fingerprint, tracked_step
from src.error_handling import ConfigError
from src.ingestion import fetch_aact

logger = logging.getLogger("acquire")


def check_tables(out_dir: Path, tables: list[str] = REQUIRED_TABLES) -> dict[str, int]:
    """Each table file exists, has an nct_id column and at least one row.

    Returns file sizes in bytes (fetch_aact.validate).
    """
    return fetch_aact.validate(Path(out_dir), tables)


def trial_window(params: dict[str, Any]) -> dict[str, Any]:
    """The db export's trial filter from params.yaml (acquire section)."""
    return {"registered_from": params.get("registered_from") or None,
            "registered_to": params.get("registered_to") or None,
            "study_types": list(params.get("study_types") or [])}


def acquire(params: dict[str, Any], out_dir: Path = RAW_DIR) -> dict[str, Any]:
    """Write one snapshot from the source in params; return its manifest."""
    source = params.get("source", "sample")
    snapshot = str(params.get("snapshot")
                   or dt.date.today().strftime("%Y%m%d"))
    out_dir = Path(out_dir)
    if out_dir.exists():
        shutil.rmtree(out_dir)  # one snapshot per run; DVC keeps the history
    out_dir.mkdir(parents=True)
    logger.info("acquiring AACT snapshot %s from %s into %s", snapshot,
                source, out_dir)

    # --- sample: synthetic data, writes its own manifest ---
    if source == "sample":
        return sample_snapshot.write_snapshot(
            out_dir, snapshot, n_trials=int(params.get("sample_trials", 500)),
            seed=int(params.get("seed", 42)))

    # --- zip or db: the real AACT data, through fetch_aact ---
    if source == "zip":
        zip_src = params.get("zip")
        if not zip_src:
            raise ConfigError("acquire.source is zip but acquire.zip is empty")
        zip_path = zip_src
        if re.match(r"https?://", zip_src):
            zip_path = fetch_aact.download(
                zip_src, out_dir / Path(zip_src.split("?")[0]).name)
        fetch_aact.extract_tables(zip_path, out_dir)
        # Delete the zip only if this step downloaded it.
        if zip_path != zip_src:
            Path(zip_path).unlink()
    elif source == "db":
        fetch_aact.export_from_db(out_dir, **trial_window(params))
    else:
        raise ConfigError(f"unknown acquire.source {source!r} "
                          "(use sample, zip or db)")
    # Record where the snapshot came from; DVC versions it with the data.
    manifest = {
        "source": source if source == "db" else params.get("zip"),
        "trials": trial_window(params) if source == "db" else "all",
        "snapshot": snapshot,
        "fetched_at": dt.datetime.now(dt.timezone.utc).isoformat(
            timespec="seconds"),
        "tables": fetch_aact.validate(out_dir),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    """Acquire the snapshot, check it, and record the run."""
    with tracked_step("acquire") as run:
        manifest = acquire(load_params().get("acquire", {}))
        sizes = check_tables(RAW_DIR)
        run["metrics"].update({"snapshot": manifest["snapshot"],
                               "source": manifest["source"],
                               "tables": len(sizes),
                               "raw_bytes": sum(sizes.values())})
        run["outputs"]["data/raw/aact_snapshot"] = fingerprint(RAW_DIR)
        logger.info("snapshot %s ready: %d tables, %d bytes",
                    manifest["snapshot"], len(sizes), sum(sizes.values()))


if __name__ == "__main__":
    try:
        main()
    # tracked_step has already logged the error and sent the alert.
    except Exception:
        raise SystemExit(1)
