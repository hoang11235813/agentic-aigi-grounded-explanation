"""Fetch ONLY the 200 holmes-compare manifest images from HF's TestSet.zip (ZIP64 ~40GB).

Reuses the remote-zip reader so we download ~11MB central-directory + the 200 small
members via HTTP range — never the full archive. Writes to data/p3/<p3_path>.

    .venv/bin/python scripts/postproc/fetch_holmes_imgs.py
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.join(ROOT, "experiments/pilot_diagnostic/deploy_dryrun"))
from zip64_remote import RemoteZip64  # noqa: E402

P3_DATASET = "zzy0123/AIGI-Holmes-Dataset"
ZIP_URL = f"https://huggingface.co/datasets/{P3_DATASET}/resolve/main/TestSet.zip"
MANIFEST = os.path.join(ROOT, "results/holmes_compare/sample_manifest.csv")
VALSET = os.path.join(ROOT, "results/holmes_compare/judge_validation_set.csv")
IMG_ROOT = os.path.join(ROOT, "data/p3")


def main() -> None:
    # Fetch the union: the 200-image manifest AND the judge-validation set
    # (a different ~200 audit images — only ~14 overlap with the manifest).
    members = pd.read_csv(MANIFEST)["p3_path"].tolist()
    if os.path.exists(VALSET):
        members += pd.read_csv(VALSET)["p3_path"].tolist()
    members = list(dict.fromkeys(members))  # de-dup, keep order
    print(f"union members (manifest + validation): {len(members)}")

    hf_token = os.environ.get("HF_TOKEN", "")
    hdrs = {"Authorization": f"Bearer {hf_token}"} if hf_token else {}

    rz = RemoteZip64(ZIP_URL, hdrs)
    names = set(rz.namelist())
    print(f"zip entries: {len(names)}")

    missing = [m for m in members if m not in names]
    if missing:
        print(f"WARNING: {len(missing)} members not in zip namelist, e.g. {missing[:3]}")

    ok = skip = fail = 0
    for i, p in enumerate(members, 1):
        dst = os.path.join(IMG_ROOT, p)
        if os.path.exists(dst) and os.path.getsize(dst) > 0:
            skip += 1
            continue
        try:
            data = rz.read(p)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with open(dst, "wb") as f:
                f.write(data)
            ok += 1
        except Exception as e:  # noqa: BLE001
            fail += 1
            print(f"  FAIL {p}: {e}")
        if i % 25 == 0:
            print(f"  [{i}/{len(members)}] ok={ok} skip={skip} fail={fail}")

    print(f"DONE ok={ok} skip={skip} fail={fail} -> {IMG_ROOT}")


if __name__ == "__main__":
    main()
