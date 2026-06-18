"""Batch deploy driver: run the pipeline over an image directory, with resume.

Wires the LIVE pipeline: B-Free (your GPU forward_fn) + Calibrator A + Retriever B
+ grounding LTE (GDINO locate -> CropVote examine, 235B). Writes one CSV row per
image; re-running skips images already in the CSV (turn the machine off any time).

    OPENROUTER_API_KEY=... python scripts/run_batch.py \
        --img-dir data/p3/TestSet \
        --bfree-module my_bfree:forward_fn \
        --out verdicts.csv

--bfree-module M:F imports callable F from module M as the B-Free forward_fn
(image -> (logit, embedding[3840])). The B-Free forward is the only piece not in
this repo (run it on the same GPU as GDINO).
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent))  # repo root

from core.pipeline import Pipeline                       # noqa: E402
from core.vlm_client import GROUND_MODEL, OpenRouterVLM  # noqa: E402
from detector.bfree import LiveBFree                      # noqa: E402
from detector.calibration import Calibrator              # noqa: E402
from detector.retrieval import Retriever                 # noqa: E402
from neuro_symbolic import (                              # noqa: E402
    CropVoteGrounder,
    GDinoLocator,
    PROMPT_E,
    SYS_E,
    build_transformers_gdino,
)
from perception import HolisticPerceiver                  # noqa: E402

ROOT = Path(__file__).parent.parent
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def load_forward(spec: str):
    mod, _, fn = spec.partition(":")
    if not fn:
        raise SystemExit("--bfree-module must be 'module:function'")
    return getattr(importlib.import_module(mod), fn)


def done_stems(out_csv: Path) -> set[str]:
    if not out_csv.exists():
        return set()
    return {r["file"] for r in csv.DictReader(open(out_csv, encoding="utf-8"))}


def bank_keys(bank_npz: Path) -> set[str]:
    """Prefixed stems in the retrieval bank (e.g. `FLUX_fake_0091`, `FLUX_1019`)."""
    import numpy as np
    return {str(s) for s in np.load(bank_npz, allow_pickle=False)["stems"]}


def _claim_dict(c) -> dict:
    """Serialize a surfaced GroundingClaim for the audit sidecar."""
    return {"slot": c.slot, "what": c.what, "where": c.where,
            "evidence": c.evidence, "confidence": c.confidence,
            "vote_count": c.vote_count, "n_samples": c.n_samples}


def _bank_key(path: Path) -> str:
    """Absolute P3 path `.../{generator}/{class}/{name}.ext` -> `{generator}_{stem}`.

    Derives the generator from the path layout (parent.parent) so it works whether
    --img-dir is the TestSet root or a single {gen}/{class} cell dir."""
    return f"{path.parent.parent.name}_{path.stem}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--img-dir", required=True)
    ap.add_argument("--bfree-module", required=True, help="module:function -> forward_fn")
    ap.add_argument("--out", default="verdicts.csv")
    ap.add_argument("--ground-k", type=int, default=3)
    ap.add_argument("--no-gdino", action="store_true", help="skip GDINO locate (holistic only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0,
                    help="if >0, shuffle (seeded) BEFORE --limit -> unbiased random "
                         "subset. Deterministic + resume-safe (same seed = same order).")
    ap.add_argument("--workers", type=int, default=1,
                    help="concurrent grounding API calls (I/O-bound). B-Free is "
                         "serialized internally; ~16-20 is a good 12GB/rate-limit fit.")
    ap.add_argument("--file-list", default="",
                    help="run ONLY these images (newline-separated paths relative to "
                         "--img-dir). Skips the rglob/seed/limit selection. For refills.")
    ap.add_argument("--exclude-bank", default="",
                    help="path to retrieval_bank.npz: skip any image whose "
                         "{generator}_{stem} is in the bank (keeps eval disjoint, free).")
    args = ap.parse_args()

    bfree = LiveBFree(load_forward(args.bfree_module))
    calibrator = Calibrator.load(ROOT / "detector/calibrator.json")
    retriever = Retriever.load(ROOT / "detector/retrieval_bank.npz")
    vlm = OpenRouterVLM(GROUND_MODEL, reasoning=False)
    grounder = CropVoteGrounder(vlm, system=SYS_E, prompt=PROMPT_E, k=args.ground_k)
    if args.no_gdino:
        perceiver = HolisticPerceiver()          # empty loci -> holistic grounding only
    else:
        perceiver = GDinoLocator(build_transformers_gdino(device=args.device))

    pipe = Pipeline(bfree, calibrator, retriever, grounder, perceiver)

    out_csv = Path(args.out)
    done = done_stems(out_csv)
    img_dir = Path(args.img_dir)
    # recurse: P3 is nested TestSet/{generator}/{0_real|1_fake}/*.png — flat iterdir
    # would only see the generator dirs. Key by RELATIVE path so same-named images in
    # different generators (e.g. FLUX/1_fake/100.png vs Infinity/1_fake/100.png) don't
    # collide in the resume set / CSV.
    if args.file_list:                             # targeted run (refill): exact set, no sampling
        wanted = [ln.strip() for ln in Path(args.file_list).read_text().splitlines() if ln.strip()]
        files = [img_dir / rel for rel in wanted]
        missing = [f for f in files if not f.exists()]
        if missing:
            raise SystemExit(f"--file-list: {len(missing)} paths not found under {img_dir} "
                             f"(e.g. {[str(m) for m in missing[:3]]})")
        rels = {f: str(f.relative_to(img_dir)) for f in files}
    else:
        files = sorted(p for p in img_dir.rglob("*") if p.suffix.lower() in IMG_EXT)
        rels = {f: str(f.relative_to(img_dir)) for f in files}
        if args.exclude_bank:                      # keep eval disjoint from the k-NN bank (free)
            bank = bank_keys(Path(args.exclude_bank))
            n0 = len(files)
            files = [f for f in files if _bank_key(f) not in bank]
            print(f"--exclude-bank: dropped {n0 - len(files)} bank members ({len(files)} left)")
        if args.seed:                              # seeded shuffle BEFORE limit -> unbiased
            random.Random(args.seed).shuffle(files)  # deterministic: same seed = same subset
        if args.limit:
            files = files[: args.limit]
    todo = [f for f in files if rels[f] not in done]
    print(f"{len(files)} images | {len(done)} done | {len(todo)} to run")

    new_file = not out_csv.exists()
    n = len(todo)
    lock = threading.Lock()
    counter = {"n": 0}
    t0 = time.time()

    def _eta(done: int) -> str:
        el = time.time() - t0
        if done == 0 or el <= 0:
            return ""
        rate = done / el                      # imgs/s across all workers
        rem = (n - done) / rate
        speed = f"{rate:.1f} img/s" if rate >= 1 else f"{rate * 60:.1f} img/min"
        return f" | {speed} | ETA {int(rem // 3600)}h{int(rem % 3600 // 60):02d}m"

    # raw surfaced claims sidecar (JSONL): one line per LOCALIZED fire so every
    # grounded claim stays auditable — the CSV `explanation` only renders the first.
    claims_path = out_csv.with_suffix(".claims.jsonl")

    with open(out_csv, "a", newline="", encoding="utf-8") as fh, \
            open(claims_path, "a", encoding="utf-8") as cf:
        w = csv.writer(fh)
        if new_file:
            w.writerow(["file", "verdict", "regime", "confidence", "cal_p",
                        "purity", "tightness", "explanation"])
            fh.flush()

        def handle(f) -> None:
            key = rels[f]
            claims = None
            try:
                res = pipe.run(Image.open(f).convert("RGB"))
                v = res.verdict
                row = [key, v.verdict, v.regime, v.confidence,
                       round(res.cal_p, 4), round(res.purity, 4),
                       round(res.tightness, 4), v.explanation.replace("\n", " ")]
                if v.claims_used:
                    claims = {"file": key, "claims": [_claim_dict(c) for c in v.claims_used]}
                msg = f"{v.verdict}/{v.regime}"
            except Exception as e:           # noqa: BLE001 (resume retries on re-run)
                row, msg = None, f"ERROR {e}"
            with lock:                       # serialize CSV write + counter + print
                counter["n"] += 1
                if row is not None:
                    w.writerow(row)
                    fh.flush()
                    if claims is not None:
                        cf.write(json.dumps(claims, ensure_ascii=False) + "\n")
                        cf.flush()
                otok = vlm.usage["completion"] // max(1, counter["n"])  # out-tok/img
                print(f"  [{counter['n']}/{n}] {key}: {msg}{_eta(counter['n'])} | {otok} out-tok/img")

        if args.workers <= 1:
            for f in todo:
                handle(f)
        else:
            # B-Free serializes (internal lock); grounding API overlaps across workers
            with ThreadPoolExecutor(max_workers=args.workers) as ex:
                list(ex.map(handle, todo))
    u = vlm.usage
    done_n = max(1, counter["n"])
    print(f"-> {out_csv}")
    print(f"TOKENS: {u['calls']} grounding calls | prompt {u['prompt']:,} | "
          f"completion {u['completion']:,} | total {u['total']:,} "
          f"(~{u['total'] // done_n} tok/img, {u['completion'] // done_n} out/img)")


if __name__ == "__main__":
    main()
