"""Build the deploy k-NN retrieval bank (detector/retrieval_bank.npz) — the legit,
tracked recipe so the artifact has provenance, not a magic local file.

The bank is the labeled REFERENCE set for channel B (k-NN purity/tightness +
exemplars). Its membership is fixed by `bank_manifest.csv` (stem, fname,
generator, label) — 1000 fake + 1000 real across the P3 generators. Family is the
shared-tokenizer group (per LOFO): the three Janus variants collapse to `Janus`.

Two ways to populate the 3840-d B-Free embeddings:

  # full reproduction from source images (uses the SAME deploy forward_fn) — GPU
  python detector/build_bank.py --img-dir data/p3/TestSet

  # fast re-assemble from a precomputed embedding matrix (no GPU)
  python detector/build_bank.py --emb experiments/pilot_diagnostic/bfree/bfree_emb.npy

Both write detector/retrieval_bank.npz and print the leave-self-out k-NN purity
(fake/real separation = the artifact signal that justifies channel B). The source
images and the raw embedding matrix stay out of git (large); the recipe + manifest
+ artifact are tracked.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from detector.retrieval import DEFAULT_ARTIFACT, Retriever  # noqa: E402

MANIFEST = HERE / "bank_manifest.csv"
# family = same tokenizer (per lofo_protocol): merge Janus variants
FAM = {"Janus_Pro_1B": "Janus", "Janus_Pro_7B": "Janus",
       "Janus-Pro-1B": "Janus", "Janus-Pro-7B": "Janus"}


def load_manifest(path: Path) -> list[dict]:
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        raise SystemExit(f"empty manifest: {path}")
    return rows


def embed_from_images(rows: list[dict], img_dir: Path) -> np.ndarray:
    """Run the deploy B-Free forward over each manifest image -> (n, 3840)."""
    from PIL import Image

    from detector.bfree_forward import forward_fn  # GPU/CPU forward, lazy import
    embs = []
    for i, r in enumerate(rows):
        # manifest fname is `{generator}_{...}.ext`; on disk it lives at
        # {generator}/{class}/{original-name}. We locate by generator + stem.
        gen = r["generator"]
        cls = "1_fake" if int(r["label"]) == 1 else "0_real"
        # the on-disk name is the manifest stem minus the generator prefix
        name = r["fname"].split(f"{gen}_", 1)[-1] if r["fname"].startswith(f"{gen}_") else r["fname"]
        cand = list((img_dir / gen / cls).glob(Path(name).stem + ".*"))
        if not cand:
            raise SystemExit(f"image not found for {r['stem']} under {img_dir/gen/cls}")
        _, emb = forward_fn(Image.open(cand[0]).convert("RGB"))
        embs.append(np.asarray(emb, dtype=np.float32).ravel())
        if (i + 1) % 200 == 0:
            print(f"  embedded {i+1}/{len(rows)}")
    return np.stack(embs)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(MANIFEST))
    ap.add_argument("--emb", default="", help="precomputed (n,3840) .npy aligned to manifest")
    ap.add_argument("--img-dir", default="", help="P3 root to (re)compute embeddings via forward_fn")
    ap.add_argument("--out", default=str(DEFAULT_ARTIFACT))
    args = ap.parse_args()

    rows = load_manifest(Path(args.manifest))
    stems = [r["stem"] for r in rows]
    labels = np.array([int(r["label"]) for r in rows])
    fams = [FAM.get(r["generator"], r["generator"]) for r in rows]

    if args.emb:
        emb = np.load(args.emb).astype(np.float32)
        if len(emb) != len(rows):
            raise SystemExit(f"--emb has {len(emb)} rows, manifest has {len(rows)}")
    elif args.img_dir:
        emb = embed_from_images(rows, Path(args.img_dir))
    else:
        raise SystemExit("give --emb (fast) or --img-dir (full reproduction)")

    r = Retriever(emb, stems, labels, fams)
    r.save(Path(args.out))
    print(f"built bank n={r.n} ({int((labels==1).sum())} fake / {int((labels==0).sum())} real) "
          f"-> {args.out}")

    pur = np.array([r.query(r.emb[i], k=10, exclude_stems={r.stems[i]})["purity"]
                    for i in range(r.n)])
    fk = labels == 1
    print(f"leave-self-out k-NN purity: fakes {pur[fk].mean():.3f} / reals {pur[~fk].mean():.3f} "
          f"(separation = artifact signal for channel B)")


if __name__ == "__main__":
    main()
