"""Faithfulness evaluation runner (pre-deploy validation + deploy canary).

Reads a CSV of pipeline outputs on a LABELLED set and emits the faithfulness report
+ an audit queue (the only non-free part: human grounded-precision grading).

CSV columns (run_batch output + a `label` you supply, optional `fired`/`n_slots`):
    file, verdict, regime, cal_p, label[, fired, n_slots]

    # pre-deploy report on a labelled holdout (DISJOINT from the 2k bank!)
    python scripts/run_eval.py --csv holdout_labelled.csv --report faith_report.md

    # deploy canary: known-real images, alert if over-fire drifts past baseline
    python scripts/run_eval.py --csv canary_reals.csv --canary --baseline 0.0 --tol 0.05

    # after human grading the audit queue (a column 'grade' = correct/wrong):
    python scripts/run_eval.py --csv holdout_labelled.csv --graded graded.csv --report r.md

⚠️ The eval set MUST be disjoint from detector/retrieval_bank.npz (the 2k reference);
otherwise k-NN self-matches and purity is inflated (leakage). --bank-stems checks it.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from eval import (  # noqa: E402
    EvalRecord,
    build_audit_queue,
    canary_check,
    faithfulness_report,
)


def _fired(row: dict) -> bool:
    if "fired" in row and row["fired"] != "":
        return str(row["fired"]).lower() in ("1", "true", "yes")
    # infer: a LOCALIZED regime means grounding surfaced an in-scope claim
    return row.get("regime", "").upper() == "LOCALIZED"


def load_records(csv_path: Path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    recs, keys = [], []
    for r in rows:
        recs.append(EvalRecord(
            cal_p=float(r.get("cal_p", 0) or 0),
            verdict=r.get("verdict", ""), regime=r.get("regime", ""),
            fired=_fired(r),
            label=(int(r["label"]) if r.get("label", "") != "" else None),
            n_slots=int(r.get("n_slots", 0) or 0),
        ))
        keys.append(r.get("file", ""))
    return recs, keys, rows


def check_disjoint(keys, bank_npz: Path):
    d = np.load(bank_npz, allow_pickle=False)
    bank = {str(s) for s in d["stems"]}
    overlap = [k for k in keys if Path(k).stem in bank or k in bank]
    if overlap:
        print(f"⚠️ LEAKAGE: {len(overlap)} eval images are IN the 2k bank "
              f"(e.g. {overlap[:3]}). Make the eval set disjoint or expect inflated purity.")
    else:
        print(f"✅ disjoint from bank ({len(keys)} eval vs {len(bank)} bank)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--report", default="faithfulness_report.md")
    ap.add_argument("--audit-out", default="audit_queue.csv")
    ap.add_argument("--graded", default="", help="CSV with a 'grade' column (correct/wrong)")
    ap.add_argument("--canary", action="store_true", help="deploy real-canary drift check")
    ap.add_argument("--baseline", type=float, default=0.0)
    ap.add_argument("--tol", type=float, default=0.05)
    ap.add_argument("--bank-stems", default="detector/retrieval_bank.npz")
    ap.add_argument("--max-audit", type=int, default=200)
    ap.add_argument("--no-stratify", action="store_true",
                    help="uniform sample instead of even-per-generator")
    args = ap.parse_args()

    recs, keys, _ = load_records(Path(args.csv))
    bank = Path(args.bank_stems)
    if bank.exists():
        check_disjoint(keys, bank)

    if args.canary:
        out = canary_check(recs, baseline_rate=args.baseline, tolerance=args.tol)
        print(f"\n[canary] {out['message']}")
        print(f"  over-fire {out['n_over_fire']}/{out['n_real']} = {out['over_fire_rate']}")
        sys.exit(1 if out["alert"] else 0)   # non-zero exit -> monitor/alert hook

    graded = None
    if args.graded:
        graded = [r["grade"] for r in csv.DictReader(open(args.graded, encoding="utf-8")) if r.get("grade")]

    rep = faithfulness_report(recs, graded=graded)
    Path(args.report).write_text(rep.render())
    print(rep.render())

    # audit queue for the not-yet-graded fired images.
    # stratify by generator (filename prefix before first '_') so the n is spread
    # across generators — grounded-precision is generator-dependent.
    strata = None if args.no_stratify else [k.split("_")[0] for k in keys]
    q = build_audit_queue(recs, keys, max_n=args.max_audit, strata=strata)
    with open(args.audit_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["file", "grade"])
        for k in q:
            w.writerow([k, ""])
    print(f"\n-> report: {args.report}\n-> audit queue ({len(q)} to grade): {args.audit_out}")


if __name__ == "__main__":
    main()
