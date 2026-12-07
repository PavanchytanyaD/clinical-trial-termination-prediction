"""Model monitoring: model decay, data shift and the retraining trigger.

    python -m agent.monitor                   # check and write the report
    python -m agent.monitor --trigger         # and start retraining if needed
    python -m agent.monitor --data-version 20261027 --no-upload

CI runs it every week (.github/workflows/model-monitor.yml). Everything is
computed on real data from the bucket:

1. Model decay. The deployed model (the run the service's /health reports,
   or --model-uri) scores the test split of the newest data version: the
   most recently registered trials that have finished, so their outcome is
   known. PR-AUC, ROC-AUC, precision, recall and F1 are compared with the
   model card's test metrics. Predictions the service served
   (gs://<bucket>/agent/predictions/) whose trials have finished are scored
   the same way once there are enough of them.
2. Data shift. The population stability index (PSI) of every structured
   model feature and of the model score: newest test split against the
   test split of the data version the model was trained on (what it was
   validated on). Served predictions' scores against the same reference.
3. Decision. Thresholds in Agent/monitoring/thresholds.yaml: retraining is
   needed if PR-AUC or ROC-AUC fell more than allowed, too many features
   shifted, or the score distribution shifted.
4. Action. The report goes to gs://<bucket>/agent/monitoring/ (history/ and
   latest.json) and the numbers to Cloud Monitoring as custom metrics
   (custom.googleapis.com/ctt/model/*, on the dashboard and its alerts).
   With --trigger, a needed retraining starts the model-pipeline workflow
   on GitHub: it pulls the latest data version, retrains, validates and
   tests, and promotes the new model only if it beats the champion; the
   agent-deploy workflow then redeploys the service with it.
"""

import argparse
import json
import logging
import os
import tempfile
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from agent import config, data
from agent.index import assign_splits

logger = logging.getLogger("monitor")
THRESHOLDS = config.AGENT_ROOT / "monitoring" / "thresholds.yaml"
METRIC_PREFIX = "custom.googleapis.com/ctt/model/"
PREDICTIONS_PREFIX = "agent/predictions"
REPORTS_PREFIX = "agent/monitoring"
PROJECT = os.environ.get("GCP_PROJECT", "ctt-mlops-project")


# ---------- statistics ----------

def psi(reference, current, bins=10):
    """Population stability index of one variable (None if either side is
    empty). Up to `bins` distinct values: one bin per value; otherwise
    deciles of the reference. Under 0.1 is stable, over 0.2 a real shift."""
    ref = np.asarray(reference, dtype=float)
    cur = np.asarray(current, dtype=float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    if len(ref) == 0 or len(cur) == 0:
        return None
    values = np.unique(np.concatenate([ref, cur]))
    if len(values) <= bins:
        r = np.array([(ref == v).mean() for v in values])
        c = np.array([(cur == v).mean() for v in values])
    else:
        edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1))[1:-1])
        n = len(edges) + 1
        r = np.bincount(np.searchsorted(edges, ref), minlength=n) / len(ref)
        c = np.bincount(np.searchsorted(edges, cur), minlength=n) / len(cur)
    r, c = np.clip(r, 1e-4, None), np.clip(c, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def metrics(y, scores, threshold):
    """The model pipeline's metrics (PR-AUC, ROC-AUC, precision, recall, F1 and
    more) for labels y and scores, rounded to 4 decimals.
    """
    from model_pipeline import metrics as mp_metrics
    out = mp_metrics.compute(y, scores, threshold)
    return {k: (round(v, 4) if isinstance(v, float) else v)
            for k, v in out.items()}


def feature_drift(ref, cur, columns, th):
    """PSI of every feature between the reference and the current rows: how
    many shifted, their share, the largest PSI and the ten most shifted
    features.
    """
    rows = []
    for col in columns:
        if col not in ref.columns or col not in cur.columns:
            continue
        value = psi(ref[col], cur[col])
        if value is not None:
            rows.append({"feature": col, "psi": round(value, 4)})
    rows.sort(key=lambda r: -r["psi"])
    shifted = [r for r in rows if r["psi"] > th["psi_feature"]]
    return {"n_features": len(rows),
            "n_shifted": len(shifted),
            "shifted_share": round(len(shifted) / max(1, len(rows)), 4),
            "max_feature_psi": rows[0]["psi"] if rows else None,
            "top": rows[:10]}


def decide(baseline, current, drift, served, th):
    """Whether to retrain, with the reasons (and notes on what could not
    be judged)."""
    reasons, notes = [], []
    if current.get("n", 0) >= th["decay"]["min_labeled"]:
        for key in ("pr_auc", "roc_auc"):
            was, now = baseline.get(key), current.get(key)
            if was is None or now is None:
                continue
            limit = th["decay"][f"max_{key}_drop"]
            if was - now > limit:
                reasons.append(f"test {key} fell from {was:.3f} to {now:.3f} "
                               f"(allowed drop {limit})")
    else:
        notes.append(f"only {current.get('n', 0)} finished test trials; "
                     f"decay needs {th['decay']['min_labeled']}")
    if drift["shifted_share"] > th["drift"]["max_shifted_share"]:
        reasons.append(f"{drift['n_shifted']} of {drift['n_features']} "
                       f"features shifted (PSI > {th['drift']['psi_feature']})")
    if (drift.get("score_psi") or 0) > th["drift"]["psi_score"]:
        reasons.append(f"model score distribution shifted (PSI "
                       f"{drift['score_psi']:.3f} > {th['drift']['psi_score']})")
    s = th["served"]
    if served.get("n", 0) >= s["min_predictions"]:
        if (served.get("score_psi") or 0) > th["drift"]["psi_score"]:
            reasons.append(f"served scores shifted (PSI "
                           f"{served['score_psi']:.3f})")
    elif served.get("n", 0):
        notes.append(f"{served['n']} served predictions; drift needs "
                     f"{s['min_predictions']}")
    sm = served.get("metrics") or {}
    if sm.get("n", 0) >= s["min_labeled"] and sm.get("pr_auc") is not None:
        was = baseline.get("pr_auc")
        if was is not None and was - sm["pr_auc"] > \
                th["decay"]["max_pr_auc_drop"]:
            reasons.append(f"served PR-AUC {sm['pr_auc']:.3f} vs "
                           f"{was:.3f} at test")
    return {"retrain": bool(reasons), "reasons": reasons, "notes": notes}


# ---------- data and model ----------

def gcs():
    """A Cloud Storage file system with the default Google credentials."""
    import gcsfs
    return gcsfs.GCSFileSystem()


def latest_version(fs):
    """The newest data version the data pipeline published in the bucket."""
    root = f"{config.BUCKET}/{config.VERSIONS_PREFIX}"
    names = [p.rstrip("/").rsplit("/", 1)[-1] for p in fs.ls(root)]
    return max(n for n in names if n.isdigit())


def fetch_version(fs, version, fields):
    """The files the monitor needs from one data version (features and
    BioBERT vectors), in the agent cache."""
    if version == config.DATA_VERSION and \
            (config.DATA_DIR / "structured_features.csv").exists():
        return config.DATA_DIR
    dest = config.CACHE_DIR / "monitor" / version
    wanted = {"data/processed/structured_features.csv":
              "structured_features.csv",
              "data/processed/embeddings/ids.txt": "embeddings/ids.txt",
              **{f"data/processed/embeddings/{f}.npy": f"embeddings/{f}.npy"
                 for f in fields}}
    lock = yaml.safe_load(fs.cat(
        f"{config.BUCKET}/{config.VERSIONS_PREFIX}/{version}/dvc.lock"))
    remote = f"{config.BUCKET}/{config.DVC_REMOTE}"
    for rel, name in wanted.items():
        if not (dest / name).exists():
            logger.info("%s: downloading %s", version, rel)
            if data.fetch(fs, remote, lock, rel, dest / name) is None:
                raise FileNotFoundError(f"{rel} is not in version {version}")
    return dest


def test_split(folder):
    """Finished trials of the test split (the newest 20% by registration),
    with their label."""
    features = pd.read_csv(folder / "structured_features.csv",
                           dtype={"nct_id": str}).drop_duplicates("nct_id")
    split = assign_splits(features)
    rows = features[split.reindex(features["nct_id"]).values == "test"]
    return rows[rows["label"].notna()].reset_index(drop=True)


def text_columns(model, folder, ids):
    """The model's txt_* columns for many trials at once (the same steps as
    PackagedModel.text_values, one trial at a time there)."""
    t = model.text
    if t is None:
        return {}
    order = (folder / "embeddings" / "ids.txt").read_text().split()
    row_of = {n: i for i, n in enumerate(order)}
    idx = np.array([row_of.get(n, -1) for n in ids])
    have = idx >= 0
    cols, blocks = {}, []
    for field in t["fields"]:
        pca = t["reducers"][field]
        vectors = np.load(folder / "embeddings" / f"{field}.npy",
                          mmap_mode="r")
        block = np.zeros((len(ids), pca.n_features_in_))
        block[have] = np.asarray(vectors[idx[have]], dtype=float)
        blocks.append(block)
        comps = pca.transform(block)
        names = [c for c in t["columns"] if c.startswith(f"txt_{field}_")]
        for j, name in enumerate(names):
            cols[name] = comps[:, j]
    if t.get("scorer") is not None:
        joined = np.concatenate(blocks, axis=1).astype(np.float32)
        cols[t["score_column"]] = t["scorer"].predict_proba(joined)[:, 1]
    return cols


def score_rows(model, rows, folder):
    """Model scores for many trials at once, in the model's column order
    (structured features from the rows, text features from the vectors in
    `folder`).
    """
    text = text_columns(model, folder, rows["nct_id"].tolist())
    X = np.column_stack([
        text[c] if c in text else
        (rows[c].to_numpy(dtype=float) if c in rows.columns
         else np.full(len(rows), np.nan))
        for c in model.columns])
    return model.scores(X)


def served_predictions(fs, days):
    """Predictions the service logged in the last `days` days (the latest
    one per trial)."""
    root = f"{config.BUCKET}/{PREDICTIONS_PREFIX}"
    if not fs.exists(root):
        return pd.DataFrame()
    cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).date()
    paths = [p for p in fs.glob(f"{root}/*/*.json")
             if p.split("/")[-2] >= cutoff.isoformat()]
    if not paths:
        return pd.DataFrame()
    recs = [json.loads(v) for v in fs.cat(paths).values()]
    frame = pd.DataFrame(recs).sort_values("time")
    return frame.drop_duplicates("nct_id", keep="last")


# ---------- outputs ----------

def write_metrics(report, project):
    """The report's numbers as Cloud Monitoring custom metrics."""
    import google.auth
    from google.auth.transport.requests import AuthorizedSession

    cur, drift = report["decay"]["current"], report["drift"]
    values = {
        "pr_auc": cur.get("pr_auc"), "roc_auc": cur.get("roc_auc"),
        "precision": cur.get("precision"), "recall": cur.get("recall"),
        "f1": cur.get("f1"),
        "max_feature_psi": drift.get("max_feature_psi"),
        "shifted_feature_share": drift.get("shifted_share"),
        "score_psi": drift.get("score_psi"),
        "served_predictions": report["served"].get("n", 0),
        "retrain_needed": float(report["decision"]["retrain"]),
    }
    labels = {"data_version": str(report["data_version"]),
              "model_run": str(report["model"]["run"])}
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    series = [{"metric": {"type": METRIC_PREFIX + k, "labels": labels},
               "resource": {"type": "global",
                            "labels": {"project_id": project}},
               "points": [{"interval": {"endTime": now},
                           "value": {"doubleValue": float(v)}}]}
              for k, v in values.items() if v is not None]
    creds, _ = google.auth.default(
        scopes=["https://www.googleapis.com/auth/cloud-platform"])
    resp = AuthorizedSession(creds).post(
        f"https://monitoring.googleapis.com/v3/projects/{project}/timeSeries",
        json={"timeSeries": series}, timeout=60)
    resp.raise_for_status()
    logger.info("wrote %d metrics to Cloud Monitoring", len(series))


def save_report(fs, report):
    """Save the report to the bucket twice: under history/ with its time, and
    as latest.json.
    """
    stamp = report["time"].replace(":", "").replace("-", "")
    root = f"{config.BUCKET}/{REPORTS_PREFIX}"
    text = json.dumps(report, indent=2)
    for path in (f"{root}/history/{stamp}.json", f"{root}/latest.json"):
        with fs.open(path, "w") as f:
            f.write(text)
    logger.info("report: gs://%s/history/%s.json", root, stamp)


def trigger_retraining(repo, token, snapshot, ref="main",
                       workflow="model-pipeline.yml"):
    """Start the model pipeline workflow (GitHub workflow_dispatch)."""
    req = urllib.request.Request(
        f"https://api.github.com/repos/{repo}/actions/workflows/"
        f"{workflow}/dispatches",
        data=json.dumps({"ref": ref, "inputs": {"snapshot": snapshot}})
        .encode(),
        headers={"Authorization": f"Bearer {token}",
                 "Accept": "application/vnd.github+json"},
        method="POST")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return resp.status


def deployed_model(service_url):
    """Model package URI, run and registry version the service runs."""
    with urllib.request.urlopen(f"{service_url.rstrip('/')}/health",
                                timeout=120) as resp:
        health = json.load(resp)
    uri = health.get("model_uri") or (
        f"gs://{config.BUCKET}/model-pipeline/models/{health['model_run']}")
    return uri, health.get("model_version")


def summary_markdown(report):
    """A short Markdown summary of the report for the CI job page and the
    terminal.
    """
    d, cur, base = report["decision"], report["decay"]["current"], \
        report["decay"]["baseline"]
    lines = [f"## Model monitoring: "
             f"{'retraining needed' if d['retrain'] else 'healthy'}", "",
             f"Model `{report['model']['run']}` (registry version "
             f"{report['model']['version'] or '?'}), data version "
             f"{report['data_version']} vs {report['reference_version']}.",
             "", "| | model card | now |", "|---|---|---|"]
    for k in ("pr_auc", "roc_auc", "precision", "recall", "f1"):
        lines.append(f"| {k} | {base.get(k)} | {cur.get(k)} |")
    dr = report["drift"]
    lines += ["", f"Features shifted: {dr['n_shifted']} of "
              f"{dr['n_features']} (max PSI {dr['max_feature_psi']}); "
              f"score PSI {dr['score_psi']}; served predictions "
              f"{report['served'].get('n', 0)}.", ""]
    lines += [f"- {r}" for r in d["reasons"]] + \
             [f"- note: {n}" for n in d["notes"]]
    return "\n".join(lines) + "\n"


# ---------- the run ----------

def run(args):
    """One monitoring run: load the deployed model, score the newest and the
    reference test splits, compare metrics and distributions, decide, act
    and save.
    """
    from agent import scoring  # noqa: F401  (puts Model-Pipeline on sys.path)
    from model_pipeline.artifact import load

    th = yaml.safe_load(Path(args.thresholds).read_text())
    fs = gcs()
    service_url = args.service_url or os.environ.get("AGENT_SERVICE_URL")
    version = None
    if args.model_uri:
        uri = args.model_uri
    elif service_url:
        uri, version = deployed_model(service_url)
    else:
        uri = config.MODEL_URI
    model_dir = Path(tempfile.mkdtemp(prefix="ctt-monitor-model-"))
    data.download_model(force=True, uri=uri, dest=model_dir)
    model = load(model_dir)
    card = model.card
    fields = model.text["fields"] if model.text else []

    current_v = args.data_version or latest_version(fs)
    ref_v = args.reference_version or card["data_version"]["snapshot"]
    logger.info("model %s, data %s vs reference %s", card.get("run_id"),
                current_v, ref_v)
    cur_dir = fetch_version(fs, current_v, fields)
    ref_dir = fetch_version(fs, ref_v, fields)
    cur, ref = test_split(cur_dir), test_split(ref_dir)
    cur_scores = score_rows(model, cur, cur_dir)
    ref_scores = score_rows(model, ref, ref_dir)

    baseline = {k: round(v, 4) if isinstance(v, float) else v
                for k, v in (card.get("test_metrics") or {}).items()}
    current = metrics(cur["label"].astype(int), cur_scores, model.threshold)
    structured = [c for c in model.columns if not c.startswith("txt_")]
    drift = feature_drift(ref, cur, structured, th["drift"])
    drift["score_psi"] = round(psi(ref_scores, cur_scores), 4)

    served = {"n": 0}
    log = served_predictions(fs, th["served"]["window_days"])
    if len(log):
        s = log["raw_score"].astype(float).to_numpy()
        served = {"n": int(len(log)),
                  "score_psi": round(psi(ref_scores, s), 4)
                  if len(log) >= 2 else None,
                  "mean_probability": round(float(
                      log["probability"].astype(float).mean()), 4)}
        labels = cur.set_index("nct_id")["label"]
        known = log[log["nct_id"].isin(labels.index)]
        if len(known) and known["nct_id"].map(labels).nunique() == 2:
            served["metrics"] = metrics(
                known["nct_id"].map(labels).astype(int),
                known["raw_score"].astype(float), model.threshold)

    report = {
        "time": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": {"run": card.get("run_id"), "uri": uri,
                  "version": version,
                  "candidate": (card.get("candidate") or {}).get("name")},
        "data_version": current_v, "reference_version": ref_v,
        "decay": {"baseline": baseline, "current": current,
                  "reference_rows": int(len(ref))},
        "drift": drift, "served": served, "thresholds": th,
    }
    report["decision"] = decide(baseline, current, drift, served, th)

    if args.trigger and report["decision"]["retrain"]:
        repo = os.environ.get("GITHUB_REPOSITORY")
        token = os.environ.get("GITHUB_TOKEN")
        if repo and token:
            status = trigger_retraining(repo, token, current_v, args.ref)
            report["decision"]["triggered"] = f"model-pipeline ({status})"
            logger.info("retraining started on %s", repo)
        else:
            report["decision"]["triggered"] = None
            logger.warning("retraining needed but GITHUB_REPOSITORY and "
                           "GITHUB_TOKEN are not set")
    if not args.no_upload:
        save_report(fs, report)
        try:
            write_metrics(report, args.project)
        except Exception as exc:  # metrics are a view; the report is kept
            logger.warning("Cloud Monitoring write failed: %s", exc)
    if args.out:
        Path(args.out).write_text(json.dumps(report, indent=2))
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"retrain={str(report['decision']['retrain']).lower()}\n")
            f.write(f"reasons={'; '.join(report['decision']['reasons'])}\n")
            f.write(f"triggered={'true' if report['decision'].get('triggered') else 'false'}\n")
    if os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a") as f:
            f.write(summary_markdown(report))
    return report


def main(argv=None):
    """Command line of the monitor."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--data-version", help="default: newest in the bucket")
    p.add_argument("--reference-version",
                   help="default: the version the model was trained on")
    p.add_argument("--service-url", help="read the deployed model from "
                   "/health (default: AGENT_SERVICE_URL)")
    p.add_argument("--model-uri", help="gs:// model package to check")
    p.add_argument("--thresholds", default=str(THRESHOLDS))
    p.add_argument("--trigger", action="store_true",
                   help="start the model-pipeline workflow if needed")
    p.add_argument("--ref", default="main", help="branch to retrain from")
    p.add_argument("--project", default=PROJECT)
    p.add_argument("--no-upload", action="store_true",
                   help="no report in the bucket, no Cloud Monitoring")
    p.add_argument("--out", help="also write the report to this file")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s %(name)s %(message)s")
    report = run(args)
    print(summary_markdown(report))


if __name__ == "__main__":
    main()
