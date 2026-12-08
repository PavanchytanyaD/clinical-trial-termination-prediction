"""BioBERT vectors of a trial's six text fields, computed on the CPU.

Same model and settings as the data pipeline's embeddings stage
(src/features/biobert_embeddings.py, Data-Pipeline/params.yaml):
dmis-lab/biobert-base-cased-v1.2 used as is, cased, texts split into
512-token windows that share 64 tokens, each window mean-pooled over its
tokens, a text's vector the token-weighted mean of its windows, and a zero
vector for an empty text. The pipeline ran it on a GPU in half precision;
here it runs in full precision on the CPU.

BioBERT runs in its own worker process (torch's and XGBoost's OpenMP
runtimes in one process can deadlock). torch and transformers are optional
(Agent/requirements-text.txt, installed in the serving image). Without them, or with AGENT_TEXT_MODEL=off, encode()
returns None and the scorer uses the training means of the text vectors.

    AGENT_TEXT_MODEL   model id or local folder (default the pipeline's)
    AGENT_TEXT_THREADS CPU threads for torch (default 2)
"""

import logging
import os
import threading
import time

import numpy as np

logger = logging.getLogger(__name__)

MODEL = "dmis-lab/biobert-base-cased-v1.2"
MAX_LENGTH, STRIDE, BATCH = 512, 64, 8
FIELDS = ("title", "brief_summary", "detailed_description", "inclusion",
          "exclusion", "outcomes")


def _embed(tok, model, torch, texts):
    """The six field vectors of one trial (runs in the worker process)."""
    windows, owners = [], []
    for i, f in enumerate(FIELDS):
        text = texts.get(f) or ""
        if not text:
            continue
        enc = tok(text, truncation=True, max_length=MAX_LENGTH,
                  stride=STRIDE, return_overflowing_tokens=True)
        windows.extend(enc["input_ids"])
        owners.extend([i] * len(enc["input_ids"]))
    hidden = model.config.hidden_size
    out = np.zeros((len(FIELDS), hidden), dtype=np.float32)
    if not windows:
        return out
    counts = np.array([len(w) for w in windows], dtype=np.float32)
    vecs = np.zeros((len(windows), hidden), dtype=np.float32)
    order = np.argsort(counts)
    pad = tok.pad_token_id
    with torch.no_grad():
        for start in range(0, len(order), BATCH):
            idx = order[start:start + BATCH]
            width = int(counts[idx].max())
            ids = torch.full((len(idx), width), pad, dtype=torch.long)
            for row, j in enumerate(idx):
                ids[row, :len(windows[j])] = torch.tensor(windows[j])
            mask = (ids != pad).unsqueeze(-1)
            h = model(input_ids=ids,
                      attention_mask=mask.squeeze(-1).long()).last_hidden_state
            vecs[idx] = ((h * mask).sum(1) / mask.sum(1)).numpy()
    owners = np.array(owners)
    np.add.at(out, owners, vecs * counts[:, None])
    weights = np.bincount(owners, weights=counts, minlength=len(FIELDS))
    nz = weights > 0
    out[nz] /= weights[nz, None]
    return out


def _worker(conn, name, threads):
    """The worker process: load BioBERT, then embed what arrives. torch runs
    here, apart from the scorer, because torch's and XGBoost's OpenMP
    runtimes in one process can deadlock."""
    try:
        import torch
        from transformers import AutoModel, AutoTokenizer
        torch.set_num_threads(threads)
        tok = AutoTokenizer.from_pretrained(name, do_lower_case=False)
        model = AutoModel.from_pretrained(name).eval()
    except Exception as exc:  # no torch, no weights, ...
        conn.send(("error", str(exc)))
        return
    conn.send(("ready", None))
    while True:
        try:
            texts = conn.recv()
        except EOFError:
            return
        try:
            conn.send(("ok", _embed(tok, model, torch, texts)))
        except Exception as exc:
            conn.send(("error", str(exc)))


class Encoder:
    """BioBERT in a worker process, started once (in the background at
    start-up), embedding one trial at a time."""

    def __init__(self, name=None):
        self.name = name or os.environ.get("AGENT_TEXT_MODEL", MODEL)
        self.off = self.name.lower() in ("off", "none", "")
        self.threads = int(os.environ.get("AGENT_TEXT_THREADS", "2"))
        self._conn = self._proc = None
        self._error = None
        self._lock = threading.Lock()

    @property
    def status(self):
        """"ready", "loading", "off" or "unavailable"."""
        if self.off:
            return "off"
        if self._conn is not None:
            return "ready"
        return "unavailable" if self._error else "loading"

    def load(self, timeout=300):
        """Start the worker and wait until the model is loaded; False if it
        cannot be loaded."""
        if self.off:
            return False
        with self._lock:
            if self._conn is not None:
                return True
            if self._error:
                return False
            import multiprocessing as mp
            t0 = time.time()
            ctx = mp.get_context("spawn")
            parent, child = ctx.Pipe()
            proc = ctx.Process(target=_worker, args=(child, self.name,
                                                     self.threads),
                               daemon=True)
            proc.start()
            if not parent.poll(timeout):
                proc.kill()
                self._error = "the text model took too long to load"
            else:
                kind, detail = parent.recv()
                if kind == "ready":
                    self._conn, self._proc = parent, proc
                    logger.info("loaded %s in %.1fs", self.name,
                                time.time() - t0)
                    return True
                self._error = detail
            logger.warning("text model not available (%s); text features "
                           "use training means", self._error)
            return False

    def start(self):
        """Load in a background thread (so start-up stays fast)."""
        if not self.off:
            threading.Thread(target=self.load, daemon=True).start()

    def encode(self, texts, timeout=180):
        """{field: 768-d float32 vector} for the six fields, or None if the
        model is not available."""
        if not self.load():
            return None
        with self._lock:
            try:
                self._conn.send({f: texts.get(f) or "" for f in FIELDS})
                if not self._conn.poll(timeout):
                    raise TimeoutError("text model timed out")
                kind, out = self._conn.recv()
            except (OSError, EOFError, TimeoutError) as exc:
                # the worker died or hung: start a new one next time
                logger.warning("text model failed: %s", exc)
                if self._proc is not None:
                    self._proc.kill()
                self._conn = self._proc = None
                return None
        if kind != "ok":
            logger.warning("text model failed: %s", out)
            return None
        return {f: out[i] for i, f in enumerate(FIELDS)}


_ENCODER = None


def encoder():
    """The process-wide encoder."""
    global _ENCODER
    if _ENCODER is None:
        _ENCODER = Encoder()
    return _ENCODER
