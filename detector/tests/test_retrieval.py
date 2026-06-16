"""Tests for the deploy k-NN retriever (detector/retrieval.py)."""
import numpy as np
import pytest

from detector.retrieval import Retriever


@pytest.fixture
def bank():
    # two artifact-clusters: fakes near +e0, reals near -e0 (separable)
    rng = np.random.default_rng(0)
    d = 16
    fake = rng.normal(0, 0.1, (50, d)); fake[:, 0] += 1.0
    real = rng.normal(0, 0.1, (50, d)); real[:, 0] -= 1.0
    emb = np.vstack([fake, real])
    stems = [f"fake_{i}" for i in range(50)] + [f"real_{i}" for i in range(50)]
    labels = np.array([1] * 50 + [0] * 50)
    fams = ["F"] * 50 + ["R"] * 50
    return Retriever(emb, stems, labels, fams)


def test_query_fake_neighbourhood(bank):
    q = np.zeros(16); q[0] = 1.0
    res = bank.query(q, k=10)
    assert res["lean"] == "fake" and res["purity"] >= 0.8
    assert len(res["neighbours"]) == 10
    assert all(n["sim"] >= res["neighbours"][-1]["sim"] - 1e-9 for n in res["neighbours"])  # sorted desc


def test_query_real_neighbourhood(bank):
    q = np.zeros(16); q[0] = -1.0
    res = bank.query(q, k=10)
    assert res["lean"] == "real" and res["purity"] <= 0.2


def test_exclude_stems(bank):
    res = bank.query(bank.emb[0], k=5, exclude_stems={"fake_0"})
    assert all(n["stem"] != "fake_0" for n in res["neighbours"])


def test_exclude_family(bank):
    res = bank.query(bank.emb[0], k=10, exclude_family="F")
    assert all(bank.families[bank.stems.index(n["stem"])] != "F" for n in res["neighbours"])


def test_tightness_flag(bank):
    near = bank.query(bank.emb[0], k=5, exclude_stems={"fake_0"})
    assert near["tightness"] > 0.9 and near["tight"] is True   # tight cluster
    far = bank.query(np.ones(16) * 0.01, k=5)                  # ambiguous query
    assert far["tightness"] < near["tightness"]


def test_save_load_roundtrip(bank, tmp_path):
    p = tmp_path / "b.npz"
    bank.save(p)
    loaded = Retriever.load(p)
    q = np.zeros(16); q[0] = 1.0
    assert loaded.query(q, k=10)["purity"] == bank.query(q, k=10)["purity"]
    assert loaded.n == bank.n


def test_shape_validation():
    with pytest.raises(ValueError):
        Retriever(np.zeros((3, 4)), ["a", "b"], np.array([0, 1]), ["x", "y"])
