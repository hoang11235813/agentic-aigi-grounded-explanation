"""Explainer tests — faithful rendering, no over-claim beyond verdict."""
from __future__ import annotations

from core.interfaces import CriticVerdict, GroundingClaim
from explainer import explain


def test_localized_lists_claims_and_tentative_note():
    c = GroundingClaim(slot="malformed_hands", what="left hand", where="lower-left",
                       evidence="6 fingers", confidence="high")
    v = CriticVerdict("fake", "LOCALIZED", 0.8, "expl", claims_used=(c,))
    out = explain(v)
    assert "likely AI-generated" in out
    assert "malformed_hands" in out and "left hand" in out
    assert "tentative" in out


def test_global_thin_has_no_spatial_claim():
    v = CriticVerdict("fake", "GLOBAL-THIN", 0.9, "No localizable defect. cal_p=0.95")
    out = explain(v)
    assert "No localizable defect" in out
    assert "•" not in out  # no bullet/localized claim


def test_real_includes_caveat():
    v = CriticVerdict("real", "CONFIDENT-REAL", 0.9, "cal_p=0.03")
    out = explain(v)
    assert "real photograph" in out and "Bayes" in out


def test_abstain_no_caveat_no_verdict_claim():
    v = CriticVerdict("abstain", "ABSTAIN", 0.0, "Insufficient evidence")
    out = explain(v)
    assert "abstain" in out.lower() and "Bayes" not in out


def test_channel_sentences_appended():
    v = CriticVerdict("fake", "GLOBAL-THIN", 0.9, "expl")
    out = explain(v, cal_sentence="~95% likely AI", knn_sentence="9/10 nearest fake")
    assert "~95% likely AI" in out and "9/10 nearest fake" in out


def test_escalated_marker():
    v = CriticVerdict("fake", "LOCALIZED", 0.8, "e", escalated=True,
                      claims_used=(GroundingClaim("garbled_text", "sign", "top", "", "high"),))
    assert "escalated" in explain(v)
