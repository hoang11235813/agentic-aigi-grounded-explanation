"""Faithfulness eval tests — the metrics that operationalize the contribution."""
from __future__ import annotations

from eval import (
    EvalRecord,
    auc,
    build_audit_queue,
    canary_check,
    detection_metrics,
    faithfulness_report,
    grounded_precision,
    over_fire_rate,
)
from eval.faithfulness import (
    abstain_rate,
    calibration_ece,
    low_vote_fraction,
    over_dispersion,
)


def rec(**kw):
    base = dict(cal_p=0.5, verdict="abstain", regime="ABSTAIN", fired=False)
    base.update(kw)
    return EvalRecord(**base)


# ── real-side over-fire (the free anchor) ────────────────────────────────────

def test_over_fire_only_counts_reals():
    recs = [rec(label=0, fired=True), rec(label=0, fired=False),
            rec(label=1, fired=True)]  # fake fire = not over-fire
    of = over_fire_rate(recs)
    assert of["n_real"] == 2 and of["n_over_fire"] == 1 and of["over_fire_rate"] == 0.5


def test_over_fire_zero_is_faithful():
    recs = [rec(label=0, fired=False) for _ in range(5)]
    assert over_fire_rate(recs)["over_fire_rate"] == 0.0


# ── calibration ──

def test_ece_none_without_labels():
    assert calibration_ece([rec(), rec()]) is None


def test_ece_perfect_zero():
    recs = [rec(cal_p=1.0, label=1) for _ in range(10)] + \
           [rec(cal_p=0.0, label=0) for _ in range(10)]
    assert calibration_ece(recs) == 0.0


# ── fake-side audit ──

def test_audit_queue_caps_and_samples_fired():
    recs = [rec(label=1, fired=(i % 2 == 0)) for i in range(20)]
    keys = [f"img{i}" for i in range(20)]
    q = build_audit_queue(recs, keys, max_n=5)
    assert len(q) == 5 and all(k.startswith("img") for k in q)


def test_audit_queue_returns_all_when_under_cap():
    recs = [rec(label=1, fired=True) for _ in range(3)]
    keys = ["a", "b", "c"]
    assert sorted(build_audit_queue(recs, keys, max_n=200)) == ["a", "b", "c"]


def test_audit_queue_stratified_spreads_across_generators():
    # 40 fires from FLUX, 4 from VAR; even split must not let FLUX dominate
    recs = [rec(label=1, fired=True) for _ in range(44)]
    keys = [f"FLUX_{i}" for i in range(40)] + [f"VAR_{i}" for i in range(4)]
    strata = [k.split("_")[0] for k in keys]
    q = build_audit_queue(recs, keys, max_n=20, strata=strata)
    assert len(q) == 20
    n_var = sum(1 for k in q if k.startswith("VAR"))
    assert n_var == 4  # all VAR fires kept (stratify rescues the rare generator)


def test_grounded_precision():
    gp = grounded_precision(["correct", "correct", "wrong", "correct"])
    assert gp["n_graded"] == 4 and gp["n_correct"] == 3
    assert gp["grounded_precision"] == 0.75


# ── distribution diagnostics ──

def test_abstain_rate():
    recs = [rec(verdict="abstain"), rec(verdict="fake"), rec(verdict="real"), rec(verdict="abstain")]
    assert abstain_rate(recs) == 0.5


def test_over_dispersion_mean_slots_of_fired():
    recs = [rec(fired=True, n_slots=3), rec(fired=True, n_slots=1), rec(fired=False, n_slots=0)]
    assert over_dispersion(recs) == 2.0


def test_low_vote_fraction():
    recs = [rec(vote_counts=(3, 1)), rec(vote_counts=(1,))]  # votes: 3,1,1 -> 2 low of 3
    assert low_vote_fraction(recs, min_votes=2) == round(2 / 3, 4)


# ── detection scaffold ──

def test_auc_perfect_separation():
    scores = [0.9, 0.8, 0.2, 0.1]
    labels = [1, 1, 0, 0]
    assert auc(scores, labels) == 1.0


def test_auc_ties_half():
    # all equal scores -> AUC 0.5
    assert auc([0.5, 0.5, 0.5, 0.5], [1, 1, 0, 0]) == 0.5


def test_auc_none_single_class():
    assert auc([0.9, 0.8], [1, 1]) is None


def test_detection_metrics_coverage_and_balacc():
    recs = [rec(cal_p=0.95, label=1, verdict="fake"),
            rec(cal_p=0.92, label=1, verdict="fake"),
            rec(cal_p=0.05, label=0, verdict="real"),
            rec(cal_p=0.5, label=0, verdict="abstain")]  # abstain -> not decided
    m = detection_metrics(recs)
    assert m["coverage"] == 0.75          # 3 of 4 decided
    assert m["confusion"] == {"tp": 2, "fp": 0, "tn": 1, "fn": 0}
    assert m["balanced_accuracy"] == 1.0  # on decided
    assert m["auc"] is not None           # uses cal_p over all 4 labelled


def test_detection_metrics_empty_unlabelled():
    assert detection_metrics([rec(), rec()]) == {"n_labelled": 0}


# ── assembled report + monitor ──

def test_report_renders_with_audit():
    recs = [rec(label=0, fired=False), rec(label=1, fired=True, n_slots=2, cal_p=0.95, verdict="fake")]
    r = faithfulness_report(recs, graded=["correct"])
    txt = r.render()
    assert "over-fire" in txt and "grounded-prec" in txt
    assert "SCAFFOLD" in txt and "AUC" in txt           # detection scaffold present
    assert "THE CONTRIBUTION" in txt                    # faithfulness framed as core
    assert r.over_fire["over_fire_rate"] == 0.0
    assert r.detection["coverage"] is not None


def test_canary_alert_on_drift():
    drifted = [rec(label=0, fired=True), rec(label=0, fired=False)]  # 0.5 over-fire
    out = canary_check(drifted, baseline_rate=0.0, tolerance=0.05)
    assert out["alert"] is True and "DRIFT" in out["message"]


def test_canary_ok_within_tolerance():
    clean = [rec(label=0, fired=False) for _ in range(10)]
    assert canary_check(clean, baseline_rate=0.0)["alert"] is False
