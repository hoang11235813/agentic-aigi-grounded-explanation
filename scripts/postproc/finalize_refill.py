"""Merge the disjoint refill back into the run CSV: drop leaked rows, append the
fresh replacements, re-assert N/cell, apply FIX-6 (idempotent), write the result.

Run locally (no GPU/API) after `run_batch.py --file-list refill_todo.txt` has
produced the refill CSV on vast.ai.

    python scripts/finalize_refill.py \
        --done verdicts_50k.csv \
        --refill verdicts_refill.csv \
        --bank detector/retrieval_bank.npz \
        --out verdicts_50k_disjoint.csv --per-cell 2500
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from critic import ChannelInput, decide  # noqa: E402

FIELDS = ["generator", "class", "file", "verdict", "regime",
          "confidence", "cal_p", "purity", "tightness", "explanation"]
_EV = re.compile(r"Evidence:\s*(.*)$", re.S)


def bank_stems(bank_npz: Path) -> set[str]:
    return {str(s) for s in np.load(bank_npz, allow_pickle=False)["stems"]}


def split_rel(row: dict) -> dict:
    """run_batch writes file=`{gen}/{class}/{name}.ext`; split into our 3 columns."""
    p = Path(row["file"])
    gen, cls, name = p.parts[0], p.parts[1], p.parts[-1]
    return {**row, "generator": gen, "class": cls, "file": name}


def fix6(row: dict) -> dict:
    """Empty-evidence LOCALIZED fake -> not a grounded fire (idempotent re-adjudication)."""
    m = _EV.search(row["explanation"] or "")
    empty = not (m and m.group(1).strip())
    if not (row["regime"] == "LOCALIZED" and row["verdict"] == "fake" and empty):
        return row
    v = decide(ChannelInput(cal_p=float(row["cal_p"]), purity=float(row["purity"]),
                            tightness=float(row["tightness"]), fired=False, claims=()))
    return {**row, "verdict": v.verdict, "regime": v.regime,
            "confidence": str(v.confidence), "explanation": v.explanation.replace("\n", " ")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--done", required=True)
    ap.add_argument("--refill", required=True)
    ap.add_argument("--bank", default="detector/retrieval_bank.npz")
    ap.add_argument("--out", default="verdicts_50k_disjoint.csv")
    ap.add_argument("--per-cell", type=int, default=2500)
    args = ap.parse_args()

    bank = bank_stems(Path(args.bank))
    done = list(csv.DictReader(open(args.done, encoding="utf-8")))
    kept = [r for r in done if f'{r["generator"]}_{Path(r["file"]).stem}' not in bank]
    dropped = len(done) - len(kept)

    refill = [split_rel(r) for r in csv.DictReader(open(args.refill, encoding="utf-8"))]
    # refill must itself be disjoint
    bad = [r for r in refill if f'{r["generator"]}_{Path(r["file"]).stem}' in bank]
    if bad:
        sys.exit(f"refill contains {len(bad)} bank members — rebuild the todo list")

    merged = [fix6({k: r.get(k, "") for k in FIELDS}) for r in kept + refill]

    cells = Counter((r["generator"], r["class"]) for r in merged)
    bad_cells = {c: n for c, n in cells.items() if n != args.per_cell}
    print(f"dropped {dropped} leaked | refilled {len(refill)} | merged {len(merged)}")
    if bad_cells:
        sys.exit(f"cell counts != {args.per_cell}: {bad_cells}")
    print(f"✅ all {len(cells)} cells == {args.per_cell}")

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(merged)
    print(f"-> {args.out} (N={len(merged)})\n   then: run_eval.py --csv <labelled> "
          f"should print ✅ disjoint")


if __name__ == "__main__":
    main()
