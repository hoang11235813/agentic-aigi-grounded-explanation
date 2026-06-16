import pytest
from dataclasses import FrozenInstanceError

from core.interfaces import (
    CodeAgentRequest,
    ConceptToVerify,
    DetectorRequest,
    Evidence,
    Hypothesis,
    Locus,
    NeuroSymbolicRequest,
    PerceptionFlags,
    PerceptionOutput,
    SceneInfo,
)


# ── Fixtures ──────────────────────────────────────────────────────────────────

@pytest.fixture
def bbox_locus():
    return Locus(type="bbox", bbox=(0.1, 0.2, 0.3, 0.4), image_size=(1920, 1080))


@pytest.fixture
def base_evidence():
    return Evidence(
        source="perception",
        source_detail="qwen-vl",
        type="observation",
        claim="Image appears synthetically generated.",
        polarity="neutral",
        confidence=0.5,
    )


@pytest.fixture
def base_perception(base_evidence):
    return PerceptionOutput(
        scene=SceneInfo(
            description="Portrait of a person.",
            objects=["person", "background"],
            people_count=1,
            setting="indoor",
            lighting="soft",
            time_of_day="unknown",
        ),
        flags=PerceptionFlags(
            has_faces=True,
            has_hands=True,
            has_text=False,
            has_shadows=True,
            has_reflections=False,
            has_skin_closeup=True,
        ),
        hypotheses=[
            Hypothesis(id="h1", type="gen_full", prior=0.72, rationale="Uniform texture.")
        ],
        concepts_to_verify=[
            ConceptToVerify(concept="hand_anatomy", locus_hint=None, expected="5 fingers per hand")
        ],
        evidence=[base_evidence],
    )


# ── Locus ─────────────────────────────────────────────────────────────────────

class TestLocus:
    def test_bbox_locus(self, bbox_locus):
        assert bbox_locus.type == "bbox"
        assert bbox_locus.bbox == (0.1, 0.2, 0.3, 0.4)
        assert bbox_locus.normalized is True

    def test_polygon_locus(self):
        locus = Locus(type="polygon", polygon=[(0.1, 0.2), (0.3, 0.4), (0.5, 0.1)])
        assert locus.type == "polygon"
        assert len(locus.polygon) == 3

    def test_mask_locus(self):
        locus = Locus(type="mask", mask="PYNN3M2L1...")
        assert locus.type == "mask"
        assert locus.mask == "PYNN3M2L1..."

    def test_score_map_locus(self):
        locus = Locus(type="score_map", score_map="iVBORw0KGgo...")
        assert locus.type == "score_map"

    def test_locus_frozen(self, bbox_locus):
        with pytest.raises(FrozenInstanceError):
            bbox_locus.normalized = False

    def test_locus_defaults(self):
        locus = Locus(type="bbox", bbox=(0.0, 0.0, 1.0, 1.0))
        assert locus.polygon is None
        assert locus.mask is None
        assert locus.score_map is None
        assert locus.image_size == (0, 0)
        assert locus.normalized is True


# ── Evidence ──────────────────────────────────────────────────────────────────

class TestEvidence:
    def test_minimal_evidence(self, base_evidence):
        assert base_evidence.source == "perception"
        assert base_evidence.polarity == "neutral"
        assert base_evidence.confidence == 0.5
        assert base_evidence.raw_score is None
        assert base_evidence.locus is None

    def test_evidence_with_locus(self, bbox_locus):
        ev = Evidence(
            source="neuro_symbolic",
            source_detail="rule:hand_5fingers",
            type="rule_violation",
            claim="Six fingers detected on right hand.",
            polarity="fake",
            confidence=0.91,
            locus=bbox_locus,
        )
        assert ev.locus.type == "bbox"
        assert ev.polarity == "fake"

    def test_evidence_with_supporting(self):
        ev = Evidence(
            source="detector",
            source_detail="univfd-v1",
            type="detection_score",
            claim="UnivFD score indicates AI-generated.",
            polarity="fake",
            confidence=0.78,
            raw_score=1.23,
            supporting={"feature_distance": 0.42},
        )
        assert ev.raw_score == 1.23
        assert ev.supporting["feature_distance"] == 0.42

    def test_evidence_all_sources(self):
        for src in ("perception", "ns", "detector", "code"):
            ev = Evidence(
                source=src, source_detail="x",
                type="observation", claim="test",
                polarity="neutral", confidence=0.5,
            )
            assert ev.source == src

    def test_evidence_all_types(self):
        for t in ("observation", "detection_score", "rule_violation", "forensic_metric"):
            ev = Evidence(
                source="code_agent", source_detail="x",
                type=t, claim="test",
                polarity="neutral", confidence=0.5,
            )
            assert ev.type == t

    def test_evidence_frozen(self, base_evidence):
        with pytest.raises(FrozenInstanceError):
            base_evidence.confidence = 0.9

    def test_evidence_default_dicts_independent(self):
        ev1 = Evidence(source="neuro_symbolic", source_detail="x", type="observation",
                       claim="a", polarity="neutral", confidence=0.5)
        ev2 = Evidence(source="neuro_symbolic", source_detail="x", type="observation",
                       claim="b", polarity="neutral", confidence=0.5)
        ev1.supporting["key"] = "val"
        assert "key" not in ev2.supporting


# ── PerceptionOutput ──────────────────────────────────────────────────────────

class TestPerceptionOutput:
    def test_instantiate(self, base_perception):
        assert base_perception.flags.has_faces is True
        assert base_perception.flags.has_hands is True
        assert len(base_perception.hypotheses) == 1
        assert len(base_perception.concepts_to_verify) == 1
        assert len(base_perception.evidence) == 1

    def test_hypothesis_fields(self, base_perception):
        h = base_perception.hypotheses[0]
        assert h.id == "h1"
        assert h.type == "gen_full"
        assert 0.0 <= h.prior <= 1.0

    def test_concept_to_verify_no_locus(self, base_perception):
        c = base_perception.concepts_to_verify[0]
        assert c.concept == "hand_anatomy"
        assert c.locus_hint is None

    def test_concept_to_verify_with_locus(self, bbox_locus):
        c = ConceptToVerify(
            concept="shadow_consistency",
            locus_hint=bbox_locus,
            expected="single light source",
        )
        assert c.locus_hint.type == "bbox"

    def test_perception_frozen(self, base_perception):
        with pytest.raises(FrozenInstanceError):
            base_perception.flags = None

    def test_initial_evidence_polarity_neutral(self, base_perception):
        assert all(e.polarity == "neutral" for e in base_perception.evidence)

    def test_all_hypothesis_types(self):
        for t in ("real", "deepfake_face", "gen_full", "gen_partial", "edited"):
            h = Hypothesis(id="h1", type=t, prior=0.5, rationale="test")
            assert h.type == t


# ── Agent requests ────────────────────────────────────────────────────────────

class TestAgentRequests:
    def test_code_agent_request(self):
        req = CodeAgentRequest(
            description="Frequency artifacts detected.",
            techniques=["FFT", "ELA"],
            target_anomalies=["checkerboard pattern"],
        )
        assert "FFT" in req.techniques

    def test_code_agent_request_default_anomalies(self):
        req = CodeAgentRequest(description="test", techniques=["FFT"])
        assert req.target_anomalies == []

    def test_detector_request(self):
        req = DetectorRequest(detectors=["UnivFD", "DIRE", "NPR"])
        assert len(req.detectors) == 3

    def test_neuro_symbolic_request(self):
        c = ConceptToVerify(concept="hand_anatomy", locus_hint=None, expected="5 fingers")
        req = NeuroSymbolicRequest(
            concepts_to_verify=[c],
            scene_description="Portrait with visible hands.",
        )
        assert len(req.concepts_to_verify) == 1
        assert req.concepts_to_verify[0].concept == "hand_anatomy"

    def test_requests_frozen(self):
        req = DetectorRequest(detectors=["UnivFD"])
        with pytest.raises(FrozenInstanceError):
            req.detectors = []
