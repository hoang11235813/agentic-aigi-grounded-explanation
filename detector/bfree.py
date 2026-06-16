"""B-Free detection backbone — the (logit, embedding) source for channels A+B.

B-Free (CVPR2025, bias-free DINOv2, frozen, SD-only-trained) is the detection
driver: a scalar logit (-> Calibrator A) and a 3840-dim embedding (-> Retriever B).
The forward pass needs a GPU (run on Kaggle 2xT4), so this module follows the
adapter pattern:

  * PrecomputedBFree  — replay backend, returns stored (logit, embedding) by stem.
                        numpy-only, runs offline on any machine. Default for dev.
  * LiveBFree         — deploy backend; wraps a user-provided GPU forward_fn so the
                        model/checkpoint specifics are injected at deploy time
                        (not hardcoded to a path that only exists on Kaggle).

Both satisfy the BFreeBackend protocol -> the pipeline depends on the protocol,
never on a concrete backend.
"""
from __future__ import annotations

import csv
from pathlib import Path
from typing import Callable, Protocol, runtime_checkable

import numpy as np

HERE = Path(__file__).parent
_BFREE_DIR = HERE.parent / "experiments/pilot_diagnostic/bfree"
DEFAULT_OOF  = _BFREE_DIR / "p3_calibrated_oof.csv"
DEFAULT_EMB  = _BFREE_DIR / "bfree_emb.npy"
DEFAULT_KEYS = _BFREE_DIR / "embed_keys.csv"


@runtime_checkable
class BFreeBackend(Protocol):
    def infer(self, key) -> tuple[float, np.ndarray]:
        """Return (raw_logit, embedding[3840] float32)."""
        ...


class PrecomputedBFree:
    """Replay backend: looks up stored (logit, embedding) by stem. No GPU/torch."""

    def __init__(self, logits: dict[str, float], emb: np.ndarray, stem_idx: dict[str, int]):
        # emb may have MORE rows than unique stems (duplicate stems collapse to
        # their last index, matching the validated pipeline) — only require every
        # referenced index to be in range.
        if stem_idx and not (0 <= min(stem_idx.values()) and max(stem_idx.values()) < emb.shape[0]):
            raise ValueError("stem_idx points outside emb rows")
        self.logits = dict(logits)
        self.emb = emb.astype(np.float32)
        self.stem_idx = dict(stem_idx)

    def has(self, stem: str) -> bool:
        return stem in self.stem_idx and stem in self.logits

    def infer(self, key: str) -> tuple[float, np.ndarray]:
        if not self.has(key):
            raise KeyError(f"stem {key!r} not in precomputed B-Free store")
        return self.logits[key], self.emb[self.stem_idx[key]].copy()

    @classmethod
    def load(cls, oof_csv: Path = DEFAULT_OOF, emb_npy: Path = DEFAULT_EMB,
             keys_csv: Path = DEFAULT_KEYS) -> "PrecomputedBFree":
        logits = {r["stem"]: float(r["logit"]) for r in csv.DictReader(open(oof_csv))}
        stems = [r["stem"] for r in csv.DictReader(open(keys_csv))]
        emb = np.load(emb_npy)
        if emb.shape[0] != len(stems):
            raise ValueError(f"emb rows {emb.shape[0]} != keys {len(stems)}")
        return cls(logits, emb, {s: i for i, s in enumerate(stems)})


class LiveBFree:
    """Deploy backend: wraps an injected GPU forward_fn(image) -> (logit, embedding).

    The actual DINOv2-B-Free forward (model load, transforms, head) is provided by
    the caller on the GPU host, e.g.:
        bf = LiveBFree(my_kaggle_forward)
    keeping this module free of torch / checkpoint paths.
    """

    def __init__(self, forward_fn: Callable[[object], tuple[float, np.ndarray]]):
        self.forward_fn = forward_fn

    def infer(self, image) -> tuple[float, np.ndarray]:
        logit, emb = self.forward_fn(image)
        return float(logit), np.asarray(emb, dtype=np.float32).ravel()
