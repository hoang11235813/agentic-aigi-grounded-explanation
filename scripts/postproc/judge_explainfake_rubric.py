"""Third-party-protocol re-grade of the Holmes head-to-head, using the
ExplainFake-Bench (Forensic-Chat, arXiv 2509.25502) LLM-as-Judge prompt (App. E.3).

Runs the published 5-dimension GPT-4o judge on BUCKET B (n=50 fake) for BOTH
systems (Holmes, Ours) in TWO arms:
  - leaked : original prompt (judge is given Label L = "Fake")  -> their real protocol
  - blind  : Label L removed (judge must infer the verdict from the image)

Three readouts:
  R1  head-to-head on Factual Accuracy (leaked arm) — does a published protocol
      reproduce Ours > Holmes?
  R2  label-leak ablation = FA(leaked) - FA(blind), per system — does knowing the
      answer inflate the faithfulness score?
  R3  validate THEIR judge vs OUR hand-grade (Cohen kappa, Holmes subset) — directly
      comparable to our own LLM-judge kappa=0.29 (which used a different rubric).

Reads images from data/p3/<p3_path>; explanations from holmes_merged.csv;
human grades from holmes_handgrade_50fake.csv. Secret from .env. Resumable.

    set -a && source .env && set +a
    .venv/bin/python scripts/postproc/judge_explainfake_rubric.py
"""
from __future__ import annotations

import base64
import os
import re
import time

import pandas as pd
import requests

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTDIR = os.path.join(ROOT, "results/holmes_compare")
IMG_ROOT = os.path.join(ROOT, "data/p3")
MERGED = os.path.join(OUTDIR, "holmes_merged.csv")
BUCKET = os.environ.get("BUCKET", "B").upper()  # "B" (global-thin) or "A" (localized)
DETROPE = os.environ.get("DETROPE", "") == "1"  # strip Holmes' global "reasons why fake" checklist
DEU = os.environ.get("DEU", "") == "1"          # use per-claim de-u(trope) Holmes texts (bucket B)
DEU_SRC = os.path.join(OUTDIR, "holmes_deu_texts.csv")
_suffix = ("_A" if BUCKET == "A" else "") + ("_detrope" if DETROPE else "") + ("_deu" if DEU else "")
if BUCKET not in ("A", "B"):
    raise SystemExit(f"BUCKET={BUCKET} unsupported — only A/B (all-fake). Label is hardcoded 'Fake'.")
if BUCKET == "A":
    HANDGRADE = os.path.join(OUTDIR, "holmes_handgrade_bucketA.csv")
else:
    HANDGRADE = os.path.join(OUTDIR, "holmes_handgrade_50fake.csv")
OUT = os.path.join(OUTDIR, f"explainfake_judge{_suffix}.csv")

# Holmes appends a fixed 8-category "reasons why this image is fake" checklist (the
# trope scaffold). Strip it to test whether the trope volume launders the FA score.
_DETROPE_RE = re.compile(r"(?is)\n[^\n]*reasons why this image is (?:fake|real)\s*:.*$")


def detrope(text: str) -> str:
    return _DETROPE_RE.sub("", text)

JUDGE_MODEL = "openai/gpt-4o"
KEY = os.environ.get("OPENROUTER_API_KEY", "")
ARMS = tuple(a.strip() for a in os.environ.get("ARMS", "leaked,blind").split(",") if a.strip())
DIMS = ["Correctness", "Specificity", "Logical Consistency", "Factual Accuracy", "Instruction Following"]

# ── ExplainFake-Bench App. E.3 prompt (verbatim), split so the label parts can be dropped ──
_INTRO = (
    "You are an expert in evaluating the quality of model judgments. You will receive:\n"
    "- A text description D (this description claims whether the image is AI-generated or real, "
    "and provides supporting reasons)\n"
    "- An image I\n"
)
_LABEL_BULLET = '- A label L ("Real" or "Fake")\n'
_TASK = "Your task is to strictly evaluate D according to the scoring dimensions below and output scores.\n\n"

_DIMS = (
    "[Evaluation Dimensions and Scoring]\n"
    "1) Correctness (1-5 points)\n"
    "- Assess whether the final conclusion of D - classifying the image as \"AI-generated\" or \"real\" "
    "(whether explicit or implicit) - is consistent with the visible evidence in image I.\n"
    "- If the conclusion is clearly contrary to the image, score 1; if no clear conclusion is given, <= 2 points.\n"
    "2) Specificity (1-5 points)\n"
    "- Are the arguments specific, pointing to explicit regions/objects/relationships in the image, "
    "avoiding vague statements (e.g. \"looks like AI\")?\n"
    "3) Logical Consistency (1-5 points)\n"
    "- Narrative is consistent, causally reasonable, quantitative claims match conclusions; "
    "avoids contradictions, circular reasoning, irrelevant logic.\n"
    "4) Factual Accuracy (1-5 points)\n"
    "- Are details in D consistent with the actual content of image I; avoid speculation, "
    "misidentification of objects/text/numbers/relationships.\n"
    "5) Instruction Following (1-5 points)\n"
    "- Does the description follow the task instructions properly, addressing all required elements "
    "and adhering to the requested format and focus?\n"
    "[Scoring Method]\n"
    "- If image quality is extremely poor/subject blocked: appropriately lower \"Evidence "
    "Sufficiency/Specificity\", not necessarily 1; if D explicitly acknowledges uncertainty and gives "
    "reasonable verification suggestions, partial credit may be retained.\n"
)
_LABEL_PENALTY = (
    "- If the judgment result is wrong (inconsistent with label L): each dimension may still be scored, "
    "but it should be heavily penalized. (the score should be <= 2).\n"
)
_OUTFMT = (
    "[Output Requirements]\n"
    "Output in the following format: <judgement> Your scoring rationale per dimension </judgement>\n"
    "<scores>\n"
    "[Correctness]: X\n[Specificity]: X\n[Logical Consistency]: X\n[Factual Accuracy]: X\n"
    "[Instruction Following]: X\n</scores>\n"
    "Where X is between 1-5.\n"
)


def build_prompt(description: str, label: str, arm: str) -> str:
    sys = _INTRO + (_LABEL_BULLET if arm == "leaked" else "") + _TASK + _DIMS
    if arm == "leaked":
        sys += _LABEL_PENALTY
    sys += _OUTFMT
    sys += "The following needs to be evaluated:\n"
    sys += "### Text Description D:\n" + str(description)[:6000] + "\n"
    if arm == "leaked":
        sys += "### Label L:\n" + label + "\n"
    sys += "### Image I:\n"
    return sys


def img_data_url(path: str) -> str:
    mime = "image/jpeg" if path.lower().endswith((".jpg", ".jpeg")) else "image/png"
    raw = open(path, "rb").read()
    return f"data:{mime};base64," + base64.b64encode(raw).decode()


def call(prompt: str, path: str) -> str:
    body = {
        "model": JUDGE_MODEL,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": img_data_url(path)}},
                ],
            }
        ],
    }
    for _ in range(5):
        try:
            rr = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers={"Authorization": "Bearer " + KEY},
                json=body,
                timeout=120,
            )
            if rr.status_code == 429:
                time.sleep(8)
                continue
            return rr.json()["choices"][0]["message"]["content"]
        except Exception:  # noqa: BLE001
            time.sleep(5)
    return "ERROR"


def parse_scores(text: str) -> dict:
    out = {}
    for d in DIMS:
        m = re.search(re.escape("[" + d + "]") + r"\s*:?\s*([1-5](?:\.\d+)?)", text)
        out[d] = float(m.group(1)) if m else float("nan")
    return out


def cohen_kappa(a: list[int], b: list[int]) -> float:
    cats = sorted(set(a) | set(b))
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def run() -> pd.DataFrame:
    merged = {r["file"]: r for _, r in pd.read_csv(MERGED).fillna("").iterrows()}
    hg = {r["file"]: r for _, r in pd.read_csv(HANDGRADE).fillna("").iterrows()}
    deu_map = {}
    if DEU:
        deu_map = {r["file"]: str(r["holmes_deu"]) for _, r in pd.read_csv(DEU_SRC).fillna("").iterrows()}
    if BUCKET == "A":
        bucketB = [f for f in hg if f in merged]  # bucketA handgrade is already scoped
    elif DEU:
        bucketB = [f for f in deu_map if f in merged]  # only the reliably reconstructed de-u cases
    else:
        bucketB = [f for f, r in hg.items() if str(r.get("bucket", "")).startswith("B_")]
    print(f"BUCKET={BUCKET} DEU={DEU}  n={len(bucketB)}  -> {OUT}")

    done = {}
    if os.path.exists(OUT):
        prev = pd.read_csv(OUT)
        for _, r in prev.iterrows():
            done[(r["file"], r["system"], r["arm"])] = r.to_dict()

    rows = []
    n_calls = 0
    for f in bucketB:
        mr = merged[f]
        holmes_only = DETROPE or DEU
        systems = (("holmes", "holmes_text"),) if holmes_only else (("holmes", "holmes_text"), ("ours", "ours_explanation"))
        for system, expl_key in systems:
            expl = str(mr[expl_key])
            if DETROPE and system == "holmes":
                expl = detrope(expl)
            if DEU and system == "holmes":
                expl = deu_map[f]
            for arm in ARMS:
                key = (f, system, arm)
                if key in done:
                    rows.append(done[key])
                    continue
                path = os.path.join(IMG_ROOT, mr["p3_path"])
                raw = call(build_prompt(expl, "Fake", arm), path)
                sc = parse_scores(raw)
                if raw == "ERROR" or all(sc[d] != sc[d] for d in DIMS):  # NaN-guard: don't cache failures
                    print(f"  !! {f} {system} {arm} FAILED/unparsed — not cached, will retry on resume")
                    continue
                rows.append(
                    dict(
                        file=f, generator=mr["generator"], system=system, arm=arm,
                        holmes_grade=hg[f]["holmes_grade"], ours_grade=hg[f]["ours_grade"],
                        **{d.replace(" ", "_"): sc[d] for d in DIMS},
                        raw=raw.replace("\n", " ")[:600],
                    )
                )
                n_calls += 1
                pd.DataFrame(rows).to_csv(OUT, index=False)  # resumable checkpoint
                print(f"  {f:16} {system:6} {arm:6} FA={sc['Factual Accuracy']}")
    print(f"new API calls: {n_calls}")
    return pd.DataFrame(rows)


def analyze(df: pd.DataFrame) -> None:
    FA = "Factual_Accuracy"
    print("\n================ READOUTS ================")

    arms_present = [a for a in ("leaked", "blind") if a in set(df.arm)]

    # R1 — head-to-head on Factual Accuracy
    print("\n[R1] Head-to-head Factual Accuracy (1-5), all 5 dims mean:")
    for arm in arms_present:
        print(f"  --- arm={arm} ---")
        for system in ("holmes", "ours"):
            s = df[(df.system == system) & (df.arm == arm)]
            means = {d.replace(" ", "_"): round(s[d.replace(" ", "_")].mean(), 2) for d in DIMS}
            print(f"    {system:6} FA={means[FA]:<5} all={means}")

    # R2 — label-leak ablation: FA(leaked) - FA(blind), per system (needs both arms)
    if {"leaked", "blind"} <= set(df.arm):
        print("\n[R2] Label-leak ablation  (FA leaked - FA blind):")
        piv = df.pivot_table(index=["file", "system"], columns="arm", values=FA).reset_index()
        for system in ("holmes", "ours"):
            s = piv[piv.system == system].dropna(subset=["leaked", "blind"])
            delta = (s["leaked"] - s["blind"]).mean()
            print(f"  {system:6} FA leaked={s['leaked'].mean():.2f}  blind={s['blind'].mean():.2f}  "
                  f"Δ={delta:+.2f}  (n={len(s)})")
    else:
        print("\n[R2] Label-leak ablation skipped (need both arms; have: "
              f"{sorted(set(df.arm))})")

    # R3 — validate their judge vs our hand-grade (Holmes subset), both arms
    print("\n[R3] Their-judge vs OUR hand-grade (Holmes, n where grade in {correct,wrong}):")
    print("     judge-unfaithful := FA <= 2 ; human-unfaithful := grade=='wrong'")
    for arm in arms_present:
        s = df[(df.system == "holmes") & (df.arm == arm)].copy()
        s = s[s.holmes_grade.isin(["correct", "wrong"])]
        s = s.dropna(subset=[FA])
        human = [1 if g == "wrong" else 0 for g in s.holmes_grade]
        judge = [1 if fa <= 2 else 0 for fa in s[FA]]
        k = cohen_kappa(human, judge)
        agree = sum(a == b for a, b in zip(human, judge)) / len(human) if human else float("nan")
        fa_wrong = s[s.holmes_grade == "wrong"][FA].mean()
        fa_corr = s[s.holmes_grade == "correct"][FA].mean()
        print(f"  arm={arm:6} n={len(s):2} kappa={k:.3f} agree={agree:.3f} | "
              f"mean FA: human-wrong={fa_wrong:.2f} human-correct={fa_corr:.2f}")
    print("\n  (compare: our own LLM-judge, different rubric, kappa=0.29)")


if __name__ == "__main__":
    if not KEY:
        raise SystemExit("OPENROUTER_API_KEY not set — run:  set -a && source .env && set +a")
    df = run()
    # normalize dtypes after resume
    for d in DIMS:
        df[d.replace(" ", "_")] = pd.to_numeric(df[d.replace(" ", "_")], errors="coerce")
    analyze(df)
