"""Fetch the AIGI-Holmes (P3) dataset from HuggingFace.

Repo: zzy0123/AIGI-Holmes-Dataset (dataset) — TestSet.zip (eval images),
dataset_huggingface.zip (main), SFTDATA.jsonl.

    python scripts/fetch_p3.py --file TestSet.zip --out data/p3
    python scripts/fetch_p3.py --file dataset_huggingface.zip --out data/p3 --no-unzip

Set HF_TOKEN in env if the repo ever becomes gated.
"""
from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

from huggingface_hub import hf_hub_download

REPO = "zzy0123/AIGI-Holmes-Dataset"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=REPO)
    ap.add_argument("--file", default="TestSet.zip", help="file in the HF dataset repo")
    ap.add_argument("--out", default="data/p3", help="destination dir")
    ap.add_argument("--no-unzip", action="store_true")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    print(f"downloading {args.repo}:{args.file} …")
    path = hf_hub_download(repo_id=args.repo, filename=args.file,
                           repo_type="dataset", local_dir=str(out))
    print(f"-> {path}")

    if path.endswith(".zip") and not args.no_unzip:
        print("unzipping …")
        with zipfile.ZipFile(path) as z:
            z.extractall(out)
        print(f"-> extracted into {out}")


if __name__ == "__main__":
    main()
