"""Run AIGI-Holmes on the 200-image faithfulness-compare manifest. KAGGLE/GPU.

Checkpoint: zzy0123/AIGI-Holmes-Model (HF transformers LLaVA-NeXT, 8B, ~15GB fp16).
Base: llava-v1.6-mistral-7b. Fits Kaggle 2xT4 with device_map="auto".

We evaluate the MLLM-generated explanation (faithfulness of the prose). The repo's
collaborative-decoding affects the binary verdict logits, not the prose — see
docs/holmes_faithfulness_compare_plan.md (scope note).

Inputs:
    results/holmes_compare/sample_manifest.csv   (cols incl. p3_path)
    data/p3/TestSet/...                          (fetch via scripts/fetch_p3.py)
Output (resumable):
    results/holmes_compare/holmes_outputs.csv    (file, holmes_text, ok, err)

Usage on Kaggle:
    python scripts/fetch_p3.py --file TestSet.zip --out data/p3
    python scripts/kaggle_holmes_infer.py \
        --manifest results/holmes_compare/sample_manifest.csv \
        --img-root data/p3 --out results/holmes_compare/holmes_outputs.csv
"""
from __future__ import annotations
import argparse
import os
import traceback

import pandas as pd
from PIL import Image

MODEL_ID = "zzy0123/AIGI-Holmes-Model"
# Fixed, neutral elicitation prompt (identical wording for every image).
PROMPT = ("Is this image real or fake? Why? Describe any specific visual defects "
          "and exactly where in the image they appear.")
MAX_NEW_TOKENS = 320


def load_model():
    import torch
    from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor
    processor = LlavaNextProcessor.from_pretrained(MODEL_ID)
    model = LlavaNextForConditionalGeneration.from_pretrained(
        MODEL_ID, torch_dtype=torch.float16, device_map="auto",
        low_cpu_mem_usage=True,
    )
    model.eval()
    return model, processor


def infer_one(model, processor, image: Image.Image) -> str:
    conversation = [{
        "role": "user",
        "content": [{"type": "image"}, {"type": "text", "text": PROMPT}],
    }]
    prompt = processor.apply_chat_template(conversation, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(model.device)
    out = model.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS, do_sample=False)
    text = processor.decode(out[0], skip_special_tokens=True)
    # keep only the assistant turn if the template echoes the prompt
    for marker in ("[/INST]", "ASSISTANT:", "assistant\n"):
        if marker in text:
            text = text.split(marker)[-1]
    return text.strip()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="results/holmes_compare/sample_manifest.csv")
    ap.add_argument("--img-root", default="data/p3")
    ap.add_argument("--out", default="results/holmes_compare/holmes_outputs.csv")
    args = ap.parse_args()

    man = pd.read_csv(args.manifest)
    done: set[str] = set()
    if os.path.exists(args.out):
        prev = pd.read_csv(args.out)
        done = set(prev["file"].astype(str))
        print(f"resume: {len(done)} already done")
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    model, processor = load_model()
    write_header = not os.path.exists(args.out)
    with open(args.out, "a") as fh:
        if write_header:
            fh.write("file,holmes_text,ok,err\n")
        for i, r in man.iterrows():
            f = str(r["file"])
            if f in done:
                continue
            path = os.path.join(args.img_root, str(r["p3_path"]))
            try:
                img = Image.open(path).convert("RGB")
                text = infer_one(model, processor, img)
                ok, err = "1", ""
            except Exception:  # noqa: BLE001 — capture per-image, keep going
                text, ok, err = "", "0", traceback.format_exc().splitlines()[-1]
            row = pd.DataFrame([{"file": f, "holmes_text": text, "ok": ok, "err": err}])
            row.to_csv(fh, header=False, index=False)
            fh.flush()
            print(f"[{i+1}/{len(man)}] {f} ok={ok} :: {text[:90]}")

    print(f"done -> {args.out}")


if __name__ == "__main__":
    main()
