"""Build the stratified sample manifest for the faithfulness head-to-head
against AIGI-Holmes (zzy0123/AIGI-Holmes-Model, 8B, LLaVA-v1.6-mistral-7b).

Three buckets (designed to defeat selection bias + cover the abstention story):
  A  fake / LOCALIZED   -> both systems localize; whose cited defect is real?
  B  fake / GLOBAL-THIN -> WE do not cite a defect; does Holmes confabulate one?
  C  real               -> does Holmes fabricate defects on real images? (over-fire)

Source of truth: results/deploy_50k/verdicts_50k_disjoint_fix10.csv (leak-free).
The manifest carries OUR verdict + explanation so the downstream blind LLM-judge
can grade both systems on the same image with an identical rubric.

Run from repo root (no GPU/API needed):
    .venv/bin/python scripts/postproc/build_holmes_compare_manifest.py
"""
from __future__ import annotations
import os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SRC = os.path.join(ROOT, "results/deploy_50k/verdicts_50k_disjoint_fix10.csv")
OUT = os.path.join(ROOT, "results/holmes_compare/sample_manifest.csv")
SEED = 42

# per-generator counts so no single generator (e.g. LlamaGen LOCALIZED=427) floods
A_PER_GEN = 5     # fake LOCALIZED  -> ~50
B_PER_GEN = 5     # fake GLOBAL-THIN -> ~50
C_CONF_PER_GEN = 8   # real CONFIDENT-REAL -> ~80
C_ABST_PER_GEN = 2   # real ABSTAIN (hard reals) -> ~20  => bucket C ~100


def _stratified(df: pd.DataFrame, per_gen: int) -> pd.DataFrame:
    out = []
    for gen, g in df.groupby("generator"):
        out.append(g.sample(n=min(per_gen, len(g)), random_state=SEED))
    return pd.concat(out) if out else df.iloc[0:0]


def main() -> None:
    k = pd.read_csv(SRC)
    fake = k["class"] == "1_fake"
    real = k["class"] == "0_real"

    a = _stratified(k[fake & (k["regime"] == "LOCALIZED")], A_PER_GEN).assign(bucket="A_fake_localized")
    b = _stratified(k[fake & (k["regime"] == "GLOBAL-THIN")], B_PER_GEN).assign(bucket="B_fake_globalthin")
    c1 = _stratified(k[real & (k["regime"] == "CONFIDENT-REAL")], C_CONF_PER_GEN).assign(bucket="C_real_confident")
    c2 = _stratified(k[real & (k["regime"] == "ABSTAIN")], C_ABST_PER_GEN).assign(bucket="C_real_abstain")

    m = pd.concat([a, b, c1, c2], ignore_index=True)
    m["p3_path"] = "TestSet/" + m["generator"] + "/" + m["class"] + "/" + m["file"]
    m = m.rename(columns={
        "verdict": "ours_verdict", "regime": "ours_regime",
        "cal_p": "ours_cal_p", "explanation": "ours_explanation",
    })
    cols = ["bucket", "generator", "class", "file", "p3_path",
            "ours_verdict", "ours_regime", "ours_cal_p", "ours_explanation"]
    m = m[cols]

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    m.to_csv(OUT, index=False)

    print(f"wrote {OUT}  (n={len(m)})")
    print("\nbucket sizes:")
    print(m["bucket"].value_counts().to_string())
    print("\nper-generator coverage:")
    print(pd.crosstab(m["generator"], m["bucket"]).to_string())


if __name__ == "__main__":
    main()
