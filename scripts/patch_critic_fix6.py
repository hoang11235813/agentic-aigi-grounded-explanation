"""Offline re-adjudication of run CSVs under Critic FIX-6 (empty-evidence guard).

Why offline: FIX-6 lives entirely in the Critic (adjudication), downstream of the
expensive B-Free forward + grounding API calls. The per-image channel readouts
that drive the only affected rows are fully recoverable from the saved CSV, so the
verdicts can be recomputed with ZERO new B-Free/API calls.

Affected rows: regime==LOCALIZED AND verdict==fake AND empty grounding evidence.
For these the displayed claim had no `evidence` string, so under FIX-6 it is no
longer high-trust -> the fire is dropped. We reproduce exactly by re-deciding with
fired=False / claims=() (validated: 0 multi-claim rows, so the dropped claim was
the only one). Every other row is left byte-identical.

Usage:  .venv/bin/python scripts/patch_critic_fix6.py v_*.csv
        .venv/bin/python scripts/patch_critic_fix6.py --dry-run results_dir/
"""
from __future__ import annotations

import argparse
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from critic import ChannelInput, decide  # noqa: E402

FIELDS = ["file", "verdict", "regime", "confidence",
          "cal_p", "purity", "tightness", "explanation"]
_EV = re.compile(r"Evidence:\s*(.*)$", re.S)


def _evidence_empty(explanation: str) -> bool:
    m = _EV.search(explanation)
    return not (m and m.group(1).strip())


def _affected(row: dict) -> bool:
    return (row["regime"] == "LOCALIZED" and row["verdict"] == "fake"
            and _evidence_empty(row["explanation"]))


def _readjudicate(row: dict) -> dict:
    """Recompute the verdict as if the evidence-less fire had not been trusted."""
    v = decide(ChannelInput(
        cal_p=float(row["cal_p"]), purity=float(row["purity"]),
        tightness=float(row["tightness"]), fired=False, claims=()))
    return {**row, "verdict": v.verdict, "regime": v.regime,
            "confidence": str(v.confidence),
            "explanation": v.explanation.replace("\n", " ")}


def patch_file(path: Path, dry_run: bool) -> tuple[int, int]:
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return 0, 0
    changed = 0
    out = []
    for row in rows:
        if _affected(row):
            new = _readjudicate(row)
            if new["verdict"] != row["verdict"] or new["regime"] != row["regime"]:
                changed += 1
            out.append(new)
        else:
            out.append(row)
    if changed and not dry_run:
        with open(path, "w", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=FIELDS)
            w.writeheader()
            w.writerows(out)
    return len(rows), changed


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("paths", nargs="+", help="CSV files or directories")
    ap.add_argument("--dry-run", action="store_true", help="report, do not write")
    args = ap.parse_args()

    files: list[Path] = []
    for p in args.paths:
        pp = Path(p)
        files.extend(sorted(pp.glob("v_*.csv")) if pp.is_dir() else [pp])

    tot_rows = tot_changed = 0
    for f in files:
        n, c = patch_file(f, args.dry_run)
        tot_rows += n
        tot_changed += c
        if c:
            print(f"{'[dry] ' if args.dry_run else ''}{f.name}: {c} row(s) re-adjudicated")
    verb = "would change" if args.dry_run else "changed"
    print(f"\n{verb} {tot_changed} / {tot_rows} rows across {len(files)} file(s)")


if __name__ == "__main__":
    main()
