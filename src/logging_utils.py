"""Logging setup shared by the pipeline scripts.

Every script under src/ ends with ``run_main(main, "<step name>")``, so all
steps log in the same format, to the same place, and fail the same way.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from pathlib import Path
from typing import Any

# Example line: 2026-10-21 08:06:01,123 INFO src.ingestion.fetch_aact: extracted studies
LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(name: str, log_dir: str | Path = "logs",
                  level: int = logging.INFO) -> None:
    """Log to the console and to <log_dir>/<name>.log.

    Args:
        name: step name; also the log file name.
        log_dir: folder for the log file (created if missing).
        level: lowest level that is written.
    """
    log_dir = Path(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    handlers = [
        logging.StreamHandler(),  # console
        logging.FileHandler(log_dir / f"{name}.log", encoding="utf-8"),
    ]
    # force=True replaces handlers left over from an earlier setup call.
    logging.basicConfig(level=level, format=LOG_FORMAT, handlers=handlers,
                        force=True)


def run_main(main: Callable[[], Any], name: str) -> None:
    """Run a script's main() with logging set up; log any error and exit 1.

    The non-zero exit code is what tells Airflow / CI that the step failed.
    """
    setup_logging(name)
    try:
        main()
    except Exception:
        # .exception() also writes the full traceback to the log.
        logging.getLogger(name).exception("%s failed", name)
        raise SystemExit(1)
