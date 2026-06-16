"""End-to-end pipeline on real artifacts (replay backends).

Detection spine = A+B (B-Free). Grounding/perception empty here -> exercises the
offline replay path the pivoted architecture is designed to run on the dev box.
Skips cleanly if the B-Free artifacts are not present.
"""
from __future__ import annotations

import csv
from pathlib import Path

import pytest

from core.pipeline import Pipeline
from detector.bfree import DEFAULT_OOF, PrecomputedBFree
from detector.calibration import Calibrator
from detector.retrieval import Retriever
from neuro_symbolic import ReplayGrounder
from perception import ReplayPerceiver

ART = Path(__file__).parent.parent.parent / "detector"
BANK = ART / "retrieval_bank.npz"
CALJ = ART / "calibrator.json"

pytestmark = pytest.mark.skipif(
    not (BANK.exists() and CALJ.exists() and Path(DEFAULT_OOF).exists()),
    reason="B-Free artifacts not present",
)


def _pipeline():
    return Pipeline(
        bfree=PrecomputedBFree.load(),
        calibrator=Calibrator.load(CALJ),
        retriever=Retriever.load(BANK),
        grounder=ReplayGrounder({}),
        perceiver=ReplayPerceiver({}),
    )


def _pick():
    """Pick a high-cal_p (fake) and low-cal_p (real) stem from the OOF table."""
    rows = list(csv.DictReader(open(DEFAULT_OOF)))
    rows.sort(key=lambda r: float(r["cal_p_oof"]))
    return rows[0]["stem"], rows[-1]["stem"]  # most-real, most-fake


def test_confident_fake_runs_end_to_end():
    pipe = _pipeline()
    _, fake_stem = _pick()
    res = pipe.run(fake_stem, exclude_stems={fake_stem})
    assert res.verdict.verdict == "fake"
    assert res.report and "Assessment" in res.report
    assert 0.0 <= res.cal_p <= 1.0


def test_confident_real_runs_end_to_end():
    pipe = _pipeline()
    real_stem, _ = _pick()
    res = pipe.run(real_stem, exclude_stems={real_stem})
    assert res.verdict.verdict == "real"
    assert "real photograph" in res.report


def test_grounding_localizes_when_available():
    pipe = _pipeline()
    _, fake_stem = _pick()
    # inject a grounding store so this fake gets a localized claim
    pipe.grounder = ReplayGrounder({fake_stem: {"detail": {
        "merged_or_fused": [{"parts": "hand and cup", "region": "lower-left",
                             "why": "no boundary"}]}}})
    res = pipe.run(fake_stem, exclude_stems={fake_stem})
    assert res.verdict.verdict == "fake"
    assert res.verdict.regime == "LOCALIZED"
