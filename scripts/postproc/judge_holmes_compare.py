"""Local faithfulness judge for the Holmes head-to-head (runs off OpenRouter, no GPU).

Pipeline:
  1. VALIDATE the GPT-4o judge against the 200 human grades (Cohen's kappa) on OUR claims.
  2. GRADE Holmes' explanation + our explanation on the same 200 images, one rubric.
  3. Report per-bucket faithfulness + confabulation with Wilson 95% CI.

Reads images from data/p3/<p3_path> (fetched by fetch_holmes_imgs.py).
Secret from .env (OPENROUTER_API_KEY). All steps resumable via on-disk CSVs.

    set -a && source .env && set +a
    .venv/bin/python scripts/postproc/judge_holmes_compare.py
"""
from __future__ import annotations

import math
import os
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(ROOT, "results/holmes_compare")
IMG_ROOT = os.path.join(ROOT, "data/p3")
MERGED = os.path.join(OUTDIR, "holmes_merged.csv")
VALSET = os.path.join(OUTDIR, "judge_validation_set.csv")
VAL_OUT = os.path.join(OUTDIR, "judge_validation_result.csv")
JUDGED = os.path.join(OUTDIR, "judged.csv")

JUDGE_MODEL = "openai/gpt-4o"
KEY = os.environ.get("OPENROUTER_API_KEY", "")

RUBRIC = (
    "You grade whether a written explanation FAITHFULLY describes a visible defect "
    "in the image. Output exactly one token: CORRECT, WRONG, or UNCERTAIN.\n"
    "- CORRECT: the specific defect the explanation names is actually present at the "
    "stated location.\n"
    "- WRONG: the named defect is absent / in the wrong place / fabricated.\n"
    "- UNCERTAIN: cannot verify from the image.\n"
    "If the image is a REAL photograph and the explanation asserts a specific "
    "AI-generation defect, that is WRONG. Judge the PRINCIPAL claim."
)


def img_data_url(path: str) -> str:
    import base64

    raw = open(path, "rb").read()
    return "data:image/jpeg;base64," + base64.b64encode(raw).decode()


def judge(path: str, explanation: str) -> str:
    body = {
        "model": JUDGE_MODEL,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": RUBRIC},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": 'Explanation to grade:\n"' + str(explanation)[:1500] + '"'},
                    {"type": "image_url", "image_url": {"url": img_data_url(path)}},
                ],
            },
        ],
    }
    for _ in range(5):
        try:
            rr = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": "Bearer " + KEY},
                json=body,
                timeout=90,
            )
            if rr.status_code == 429:
                time.sleep(8)
                continue
            t = rr.json()["choices"][0]["message"]["content"].upper()
            for g in ("CORRECT", "WRONG", "UNCERTAIN"):
                if g in t:
                    return g
            return "UNCERTAIN"
        except Exception:  # noqa: BLE001
            time.sleep(5)
    return "ERROR"


def cohen_kappa(a: list[str], b: list[str]) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h), min(1, c + h))


def rates(g: pd.Series) -> dict:
    cor = int((g == "CORRECT").sum())
    wr = int((g == "WRONG").sum())
    tot = len(g)
    faith = cor / (cor + wr) if (cor + wr) else float("nan")
    lo, hi = wilson(cor, cor + wr)
    return dict(
        n=tot, correct=cor, wrong=wr,
        faithfulness=round(faith, 3),
        ci=f"[{lo:.2f},{hi:.2f}]",
        confab_rate=round(wr / tot, 3) if tot else float("nan"),
    )


def validate() -> None:
    val = pd.read_csv(VALSET)
    val = val[val["human_grade"].isin(["correct", "wrong"])].reset_index(drop=True)
    if os.path.exists(VAL_OUT):
        done = pd.read_csv(VAL_OUT)
        val = val.merge(done[["file", "judge"]], on="file", how="left")
    else:
        val["judge"] = None
    for i, r in val.iterrows():
        if isinstance(r.get("judge"), str) and r["judge"]:
            continue
        p = os.path.join(IMG_ROOT, r["p3_path"])
        val.at[i, "judge"] = judge(p, r["ours_claim"]) if os.path.exists(p) else "NOIMG"
        if i % 20 == 0:
            val.to_csv(VAL_OUT, index=False)
            print(f"  validate [{i+1}/{len(val)}]")
    val.to_csv(VAL_OUT, index=False)

    mask = val.human_grade.isin(["correct", "wrong"]) & val.judge.isin(["CORRECT", "WRONG"])
    h = [x.upper() for x in val.human_grade[mask]]
    j = list(val.judge[mask])
    agree = sum(x == y for x, y in zip(h, j)) / max(1, len(h))
    print(f"\nJUDGE VALIDATION: n={len(h)} agreement={agree:.3f} kappa={cohen_kappa(h, j):.3f}")
    print("-> kappa>=0.6 thi tin judge; thap hon thi cham tay ro B+C.\n")


def grade_both() -> pd.DataFrame:
    d = pd.read_csv(MERGED)
    if os.path.exists(JUDGED):
        done = pd.read_csv(JUDGED)
        d = d.merge(done[["file", "holmes_grade", "ours_grade"]], on="file", how="left")
    else:
        d["holmes_grade"] = None
        d["ours_grade"] = None
    for i, r in d.iterrows():
        p = os.path.join(IMG_ROOT, r["p3_path"])
        if not os.path.exists(p):
            d.at[i, "holmes_grade"] = "NOIMG"
            d.at[i, "ours_grade"] = "NOIMG"
            continue
        if not (isinstance(r.get("holmes_grade"), str) and r["holmes_grade"]):
            ht = r["holmes_text"]
            d.at[i, "holmes_grade"] = judge(p, ht) if isinstance(ht, str) and ht else "ERROR"
        if not (isinstance(r.get("ours_grade"), str) and r["ours_grade"]):
            d.at[i, "ours_grade"] = judge(p, r["ours_explanation"])
        if i % 20 == 0:
            d.to_csv(JUDGED, index=False)
            print(f"  grade [{i+1}/{len(d)}]")
    d.to_csv(JUDGED, index=False)
    return d


def report(jd: pd.DataFrame) -> None:
    print("=== per bucket ===")
    for bk, g in jd.groupby("bucket"):
        print(f"\n## {bk}")
        print("  HOLMES", rates(g.holmes_grade))
        print("  OURS  ", rates(g.ours_grade))
    print("\n=== overall ===")
    print("  HOLMES", rates(jd.holmes_grade))
    print("  OURS  ", rates(jd.ours_grade))


def main() -> None:
    if not KEY:
        raise SystemExit("OPENROUTER_API_KEY not set (run: set -a && source .env && set +a)")
    print(">>> Step 1: validate judge vs human")
    validate()
    print(">>> Step 2: grade Holmes + ours")
    jd = grade_both()
    print(">>> Step 3: report")
    report(jd)
    print(f"\nFiles: {VAL_OUT}\n       {JUDGED}")


if __name__ == "__main__":
    main()
