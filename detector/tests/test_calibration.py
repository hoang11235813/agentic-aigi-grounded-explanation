"""Tests for the deploy calibrator (detector/calibration.py). Run from repo root:
  .venv/bin/python -m pytest detector/tests/test_calibration.py
"""
import numpy as np
import pytest

from detector.calibration import fit, ece, Calibrator


@pytest.fixture
def cal():
    rng = np.random.default_rng(0)
    logits = np.concatenate([rng.normal(-2, 1, 500), rng.normal(2, 1, 500)])
    labels = (logits + rng.normal(0, 0.5, 1000) > 0).astype(int)
    return fit(logits, labels)


def test_calibrate_monotone(cal):
    ps = [cal.calibrate(x) for x in np.linspace(-5, 5, 50)]
    assert all(b >= a - 1e-9 for a, b in zip(ps, ps[1:])), "isotonic must be non-decreasing"
    assert 0.0 <= min(ps) and max(ps) <= 1.0


def test_extremes(cal):
    assert cal.calibrate(-50) < 0.1
    assert cal.calibrate(50) > 0.9


def test_reference_class_fake_side(cal):
    rc = cal.reference_class(4.0)
    assert rc["side"] == "AI-generated"
    assert rc["ref_n_local"] >= 1 and 0.0 <= rc["cal_p"] <= 1.0


def test_reference_class_real_side(cal):
    rc = cal.reference_class(-4.0)
    assert rc["side"] == "real" and 0.0 <= rc["cal_p"] <= 1.0


def test_reference_class_local_matches_cal_p(cal):
    # the cited % must reflect cal_p (local), not a cumulative tail
    rc = cal.reference_class(0.5)
    side_p = rc["cal_p"] if rc["side"] == "AI-generated" else 1 - rc["cal_p"]
    assert f"~{side_p:.0%}" in rc["sentence"]


def test_low_support_flagged(cal):
    rc = cal.reference_class(100.0, min_n=20)
    assert rc["enough_support"] is False and "Too few" in rc["sentence"]


def test_save_load_roundtrip(cal, tmp_path):
    p = tmp_path / "c.json"
    cal.save(p)
    loaded = Calibrator.load(p)
    for x in (-3.0, 0.0, 2.5, 7.0):
        assert abs(cal.calibrate(x) - loaded.calibrate(x)) < 1e-9
    assert loaded.n == cal.n


def test_fit_validates_shape():
    with pytest.raises(ValueError):
        fit(np.zeros((3, 2)), np.zeros(3))
    with pytest.raises(ValueError):
        fit(np.zeros(3), np.zeros(4))


def test_ece_perfect_is_zero():
    # predictions equal to outcomes in each bin -> ECE 0
    prob = np.array([0.0, 0.0, 1.0, 1.0]); y = np.array([0, 0, 1, 1])
    assert ece(prob, y) == 0.0
