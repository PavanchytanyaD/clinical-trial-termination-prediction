"""Download the files of one data version from the DVC store in the bucket.

A data version is a dvc.lock saved by the data pipeline under
gs://<bucket>/data-pipeline/state/versions/<version>/. Each file is fetched
by its md5 from the DVC remote, the same way Model-Pipeline/model_pipeline/
data.py does it, so the agent uses exactly the data the model was trained on.

One detail of version 20261115: data/processed/text_all.jsonl is listed
twice in the lock, as the output of the `text` stage (a small sample from an
earlier run) and as an input of the `embeddings` stage (the full file the
BioBERT vectors were computed from). We take the largest entry, which is the
full file and matches the embeddings.
"""

import json
import logging
from pathlib import Path

import yaml

from agent import config

logger = logging.getLogger(__name__)

# path in dvc.lock -> local name under config.DATA_DIR
FILES = {
    "data/raw/aact_snapshot/studies.txt": "studies.txt",
    "data/raw/aact_snapshot/sponsors.txt": "sponsors.txt",
    "data/raw/aact_snapshot/conditions.txt": "conditions.txt",
    "data/processed/structured_features.csv": "structured_features.csv",
    "data/processed/structured_features.meta.json":
        "structured_features.meta.json",
    "data/processed/trial_slices.csv": "trial_slices.csv",
    "data/processed/text_all.jsonl": "text_all.jsonl",
    "data/processed/embeddings/ids.txt": "embeddings/ids.txt",
    **{f"data/processed/embeddings/{f}.npy": f"embeddings/{f}.npy"
       for f in config.TEXT_FIELDS},
}
OPTIONAL = {"data/raw/aact_snapshot/sponsors.txt",
            "data/raw/aact_snapshot/conditions.txt"}


def lock_entries(lock, wanted):
    """Every (md5, size, path inside a directory output or None) in the lock
    whose path holds the file `wanted` (stage outputs and inputs)."""
    found = []
    for stage in (lock.get("stages") or {}).values():
        for item in (stage.get("outs") or []) + (stage.get("deps") or []):
            path = item["path"].rstrip("/")
            if path == wanted:
                found.append((item["md5"], item.get("size", 0), None))
            elif wanted.startswith(path + "/"):
                found.append((item["md5"], item.get("size", 0),
                              wanted[len(path) + 1:]))
    return found


def best_entry(lock, wanted):
    """The entry to use: the largest one (see the module docstring)."""
    entries = lock_entries(lock, wanted)
    if not entries:
        return None
    return max(entries, key=lambda e: e[1])


def _remote_paths(remote, md5):
    """Where a file with this md5 can sit in the DVC store: the DVC 3 layout
    (files/md5/) first, then the older one.
    """
    return [f"{remote}/files/md5/{md5[:2]}/{md5[2:]}",
            f"{remote}/{md5[:2]}/{md5[2:]}"]


def _get(fs, remote, md5, dest):
    """Copy one object of the DVC store to `dest`."""
    for path in _remote_paths(remote, md5):
        if fs.exists(path):
            dest.parent.mkdir(parents=True, exist_ok=True)
            fs.get(path, str(dest))
            return
    raise FileNotFoundError(f"object {md5} not in {remote}")


def fetch(fs, remote, lock, wanted, dest):
    """Download the file `wanted` (a path in dvc.lock) to `dest`, whether DVC
    tracked it on its own or inside a tracked folder. Returns its md5, or
    None if the lock does not list it.
    """
    entry = best_entry(lock, wanted)
    if entry is None:
        return None
    md5, _, inner = entry
    if inner is None:
        _get(fs, remote, md5, dest)
        return md5
    for path in _remote_paths(remote, md5):
        if fs.exists(path):
            listing = json.loads(fs.cat(path))
            break
    else:
        raise FileNotFoundError(f"directory {md5} not in {remote}")
    for item in listing:
        if item["relpath"] == inner:
            _get(fs, remote, item["md5"], dest)
            return item["md5"]
    return None


def download(force=False):
    """Fetch every file of the data version into config.DATA_DIR (skips
    files already there). Returns the data version record."""
    import gcsfs

    out = config.DATA_DIR
    record_path = out / "data_version.json"
    if record_path.exists() and not force and all(
            (out / name).exists() or rel in OPTIONAL
            for rel, name in FILES.items()):
        return json.loads(record_path.read_text())
    fs = gcsfs.GCSFileSystem()
    lock_uri = (f"{config.BUCKET}/{config.VERSIONS_PREFIX}/"
                f"{config.DATA_VERSION}/dvc.lock")
    lock = yaml.safe_load(fs.cat(lock_uri))
    remote = f"{config.BUCKET}/{config.DVC_REMOTE}"
    hashes = {}
    for rel, name in FILES.items():
        dest = out / name
        if dest.exists() and not force:
            continue
        logger.info("downloading %s", rel)
        md5 = fetch(fs, remote, lock, rel, dest)
        if md5 is None and rel not in OPTIONAL:
            raise FileNotFoundError(f"{rel} is not in gs://{lock_uri}")
        hashes[rel] = md5
    record = {"data_version": config.DATA_VERSION,
              "dvc_lock": f"gs://{lock_uri}", "md5": hashes}
    record_path.write_text(json.dumps(record, indent=2))
    return record


def download_model(force=False, uri=None, dest=None):
    """Copy the champion model package (config.MODEL_URI, or `uri`) to
    config.MODEL_DIR (or `dest`)."""
    dest = Path(dest or config.MODEL_DIR)
    if (dest / "model_card.json").exists() and not force:
        return dest
    uri = uri or config.MODEL_URI
    if not uri.startswith("gs://"):
        return Path(uri)
    import gcsfs
    fs = gcsfs.GCSFileSystem()
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("model.joblib", "calibrator.joblib", "text_pca.joblib",
                 "model_card.json"):
        src = f"{uri.removeprefix('gs://').rstrip('/')}/{name}"
        if fs.exists(src):
            fs.get(src, str(dest / name))
    return dest


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    print(json.dumps(download(), indent=2))
    print(download_model())
