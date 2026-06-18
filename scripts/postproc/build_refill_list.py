"""Pick fresh, bank-disjoint replacement images to refill leaked rows back to N/cell.

Run this on the box that HAS the P3 pool (vast.ai), not the dev machine. It needs
no GPU/API — it only enumerates filenames and emits a todo list that you then feed
to `run_batch.py --file-list`.

Leak definition (verified): a run image leaks iff its `{generator}_{stem}` is an
exact stem in the retrieval bank (same generator + same per-gen index = same file).
Real filenames are per-generator indices, NOT shared COCO ids, so matching is
strictly within-generator.

For each (generator, class) cell it computes `needed` = how many of that cell's
rows in the run CSV are leaked (those get dropped), then picks exactly that many
images from the pool that are (a) not already used in the run and (b) not in the
bank. Selection is seeded -> deterministic and unbiased.

    python scripts/build_refill_list.py \
        --p3-root data/p3/TestSet \
        --done verdicts_50k.csv \
        --bank detector/retrieval_bank.npz \
        --out refill_todo.txt
"""
from __future__ import annotations

import argparse
import csv
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def bank_stems(bank_npz: Path) -> set[str]:
    return {str(s) for s in np.load(bank_npz, allow_pickle=False)["stems"]}


def leaked_per_cell(done_csv: Path, bank: set[str]) -> tuple[dict, set, set]:
    """Return (needed[(gen,cls)], used_stems{(gen,cls,stem)}, leaked_keys{gen_stem})."""
    needed: dict = defaultdict(int)
    used: set = set()
    leaked: set = set()
    for r in csv.DictReader(open(done_csv, encoding="utf-8")):
        gen, cls, stem = r["generator"], r["class"], Path(r["file"]).stem
        used.add((gen, cls, stem))
        if f"{gen}_{stem}" in bank:
            needed[(gen, cls)] += 1
            leaked.add(f"{gen}_{stem}")
    return needed, used, leaked


def pick(p3_root: Path, needed: dict, used: set, bank: set[str], seed: int) -> list[str]:
    rng = random.Random(seed)
    out: list[str] = []
    for (gen, cls), n in sorted(needed.items()):
        cell_dir = p3_root / gen / cls
        if not cell_dir.is_dir():
            raise SystemExit(f"missing pool dir: {cell_dir}")
        cands = []
        for f in sorted(cell_dir.iterdir()):
            if f.suffix.lower() not in IMG_EXT:
                continue
            stem = f.stem
            if (gen, cls, stem) in used:        # already in the run
                continue
            if f"{gen}_{stem}" in bank:          # in the k-NN bank
                continue
            cands.append(f"{gen}/{cls}/{f.name}")
        if len(cands) < n:
            raise SystemExit(f"{gen}/{cls}: need {n} fresh images, only {len(cands)} "
                             f"available in pool after excluding used+bank")
        rng.shuffle(cands)
        out.extend(cands[:n])
        print(f"  {gen}/{cls}: refill {n}  (pool-free {len(cands)})")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--p3-root", required=True, help="dir holding {generator}/{class}/*.png")
    ap.add_argument("--done", required=True, help="the run CSV (generator,class,file,...)")
    ap.add_argument("--bank", default="detector/retrieval_bank.npz")
    ap.add_argument("--out", default="refill_todo.txt")
    ap.add_argument("--seed", type=int, default=20260618)
    args = ap.parse_args()

    bank = bank_stems(Path(args.bank))
    needed, used, leaked = leaked_per_cell(Path(args.done), bank)
    total = sum(needed.values())
    print(f"leaked rows to replace: {total} across {len(needed)} cells "
          f"({len(leaked)} distinct bank members hit)")
    picks = pick(Path(args.p3_root), needed, used, bank, args.seed)
    if len(picks) != total:
        sys.exit(f"BUG: picked {len(picks)} != needed {total}")
    Path(args.out).write_text("\n".join(picks) + "\n")
    print(f"\n-> {args.out}: {len(picks)} fresh disjoint images to run "
          f"(run_batch.py --file-list {args.out})")


if __name__ == "__main__":
    main()
