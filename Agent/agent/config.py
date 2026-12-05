"""Settings for the explainer agent. Every value can be overridden with an
environment variable of the same name (upper case, AGENT_ prefix)."""

import os
from pathlib import Path

AGENT_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = AGENT_ROOT.parent


def _env(name, default):
    return os.environ.get(f"AGENT_{name}", default)


# The one data version the agent is built from (see the data pipeline).
DATA_VERSION = _env("DATA_VERSION", "20261115")
BUCKET = _env("BUCKET", "ctt-mlops-project-data")
VERSIONS_PREFIX = "data-pipeline/state/versions"
DVC_REMOTE = "dvc-store"

# The champion model package (written by the model pipeline).
MODEL_URI = _env(
    "MODEL_URI",
    f"gs://{BUCKET}/model-pipeline/models/run-20261115-200412")

# Local cache: downloaded data, the built index and the model package.
CACHE_DIR = Path(_env("CACHE_DIR", str(AGENT_ROOT / ".cache")))
DATA_DIR = CACHE_DIR / "data" / DATA_VERSION
INDEX_DIR = CACHE_DIR / "index" / DATA_VERSION
MODEL_DIR = Path(_env("MODEL_DIR", str(CACHE_DIR / "model")))
REPORTS_DIR = Path(_env("REPORTS_DIR", str(AGENT_ROOT / "reports")))

# Split shares, the same as Model-Pipeline/params.yaml.
VAL_SHARE = 0.2
TEST_SHARE = 0.2

# Text fields with BioBERT vectors (data pipeline embeddings stage).
TEXT_FIELDS = ("title", "brief_summary", "detailed_description",
               "inclusion", "exclusion", "outcomes")
# Fields used for the similarity search and their weights.
SEARCH_FIELDS = {"title": 0.35, "brief_summary": 0.45, "inclusion": 0.2}

# Claude model used by the writer and the judge.
CLAUDE_MODEL = _env("CLAUDE_MODEL", "claude-opus-5-5")

# Retrieval and decline settings.
TOP_K = int(_env("TOP_K", "40"))            # candidates kept after search
N_EVIDENCE = int(_env("N_EVIDENCE", "8"))   # stopped trials given to writer
MIN_SIMILARITY = float(_env("MIN_SIMILARITY", "0.30"))
MIN_EVIDENCE = int(_env("MIN_EVIDENCE", "3"))
