"""Deploy-side B-Free calibrator (Hướng A) — fit ONCE on the full labeled reference,
apply to genuinely-new images.

Pipeline role: B-Free emits a scalar logit; this maps logit -> cal_p (calibrated
P(fake)) that the Critic thresholds (TAU_FAKE/TAU_REAL) operate on, AND supplies the
reference-class number the faithful explanation cites ("among our benchmark images
scoring at this level, ~X% are AI-generated").

Split of concerns:
- This module = DEPLOY (inference + offline fit helper). numpy-only at inference.
- The offline FIT (reads the experiments reference CSV, writes the artifact) lives in
  experiments/pilot_diagnostic/bfree/fit_calibrator.py and imports fit() from here.
- The validation twin (5-fold OOF ECE / LOFO) is calibrate_p3_reliability.py.

Leak note: fit-on-all-reference is correct for deploy (a NEW image is not in the
reference set); OOF is only to MEASURE calibration. All % are conditional on the
reference 50/50 prior (Bayes caveat carried in the output).
"""
from __future__ import annotations
import json
from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from pathlib import Path

import numpy as np

DEFAULT_ARTIFACT = Path(__file__).parent / "calibrator.json"
MIN_N = 20  # min reference support before citing a %


@dataclass(frozen=True)
class Calibrator:
    """Deployable calibrator (numpy-only inference). Build via fit() or load()."""
    x_thresh: tuple[float, ...]        # isotonic breakpoints (ascending logit)
    y_thresh: tuple[float, ...]        # calibrated P at each breakpoint
    ref_logits: tuple[float, ...]      # sorted reference logits (ascending)
    suffix_fake: tuple[int, ...]       # suffix_fake[i] = #fake among ref_logits[i:]
    prefix_fake: tuple[int, ...]       # prefix_fake[i] = #fake among ref_logits[:i]
    n: int
    prior_fake: float
    ece_oof: float | None = None

    def calibrate(self, logit: float) -> float:
        """logit -> calibrated P(fake), clipped to [0,1]."""
        return float(np.clip(np.interp(logit, self.x_thresh, self.y_thresh), 0.0, 1.0))

    def reference_class(self, logit: float, window: float = 1.0, min_n: int = MIN_N) -> dict:
        """Faithful per-image number for the explanation: the LOCAL calibrated
        probability (cal_p), expressed toward the predicted side, with support = how
        many reference images score NEAR this one (within +/-window logit). Local, NOT
        cumulative: 'an image scoring like yours is ~X% likely fake' matches cal_p.
        Sparse-tail logits (few local neighbours) are flagged low-support."""
        cp = self.calibrate(logit)
        lo = bisect_left(self.ref_logits, logit - window)
        hi = bisect_right(self.ref_logits, logit + window)
        n_local = hi - lo                                  # reference within +/-window
        fake_local = self.prefix_fake[hi] - self.prefix_fake[lo]
        side_fake = cp >= 0.5
        pct = cp if side_fake else 1.0 - cp                # calibrated prob toward side
        label = "AI-generated" if side_fake else "real"
        enough = n_local >= min_n
        return {
            "cal_p": round(cp, 4),
            "side": label,
            "ref_n_local": int(n_local),                   # support near this score
            "local_frac_fake": round(fake_local / n_local, 4) if n_local else None,  # empirical sanity
            "enough_support": enough,
            "sentence": (
                f"Calibrated on our benchmark, an image scoring like this is ~{pct:.0%} likely {label}."
                if enough else
                "Too few comparable reference images near this score to calibrate reliably."
            ),
            "caveat": "Conditional on the reference 50/50 prior; deployment base-rate differs (Bayes).",
        }

    def to_dict(self) -> dict:
        return {
            "x_thresh": list(self.x_thresh), "y_thresh": list(self.y_thresh),
            "ref_logits": list(self.ref_logits), "suffix_fake": list(self.suffix_fake),
            "prefix_fake": list(self.prefix_fake), "n": self.n,
            "prior_fake": self.prior_fake, "ece_oof": self.ece_oof,
        }

    def save(self, path: Path = DEFAULT_ARTIFACT) -> None:
        Path(path).write_text(json.dumps(self.to_dict()))

    @classmethod
    def load(cls, path: Path = DEFAULT_ARTIFACT) -> "Calibrator":
        d = json.loads(Path(path).read_text())
        return cls(
            x_thresh=tuple(d["x_thresh"]), y_thresh=tuple(d["y_thresh"]),
            ref_logits=tuple(d["ref_logits"]), suffix_fake=tuple(d["suffix_fake"]),
            prefix_fake=tuple(d["prefix_fake"]), n=d["n"],
            prior_fake=d["prior_fake"], ece_oof=d.get("ece_oof"),
        )


def fit(logits: np.ndarray, labels: np.ndarray, ece_oof: float | None = None) -> Calibrator:
    """Fit isotonic logit->P(fake) on ALL reference rows (deploy fit, not OOF)."""
    from sklearn.isotonic import IsotonicRegression
    logits = np.asarray(logits); labels = np.asarray(labels)
    if logits.ndim != 1 or labels.ndim != 1 or len(logits) != len(labels):
        raise ValueError("logits/labels must be equal-length 1-D arrays")
    iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)
    iso.fit(logits, labels)
    order = np.argsort(logits)
    s = logits[order].astype(float)
    y = labels[order].astype(int)
    suffix = np.concatenate([np.cumsum(y[::-1])[::-1], [0]]).astype(int)
    prefix = np.concatenate([[0], np.cumsum(y)]).astype(int)
    return Calibrator(
        x_thresh=tuple(float(x) for x in iso.X_thresholds_),
        y_thresh=tuple(float(x) for x in iso.y_thresholds_),
        ref_logits=tuple(float(x) for x in s),
        suffix_fake=tuple(int(x) for x in suffix),
        prefix_fake=tuple(int(x) for x in prefix),
        n=len(s), prior_fake=float(y.mean()), ece_oof=ece_oof,
    )


def ece(prob: np.ndarray, y: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error, equal-width bins."""
    prob = np.asarray(prob); y = np.asarray(y)
    edges = np.linspace(0.0, 1.0, n_bins + 1); e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (prob >= lo) & (prob < hi if hi < 1.0 else prob <= hi)
        if m.sum():
            e += (m.sum() / len(prob)) * abs(prob[m].mean() - y[m].mean())
    return float(e)
