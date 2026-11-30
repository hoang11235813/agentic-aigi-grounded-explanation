"""Build a self-contained Kaggle notebook for the AIGI-Holmes faithfulness
head-to-head. Embeds the 200-row manifest + the judge-validation set (human
grades) as base64 so the notebook needs no local files on Kaggle.

Run from repo root:
    .venv/bin/python scripts/postproc/build_holmes_notebook.py
Output: notebooks/holmes_compare.ipynb
"""
from __future__ import annotations
import base64
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MANIFEST = os.path.join(ROOT, "results/holmes_compare/sample_manifest.csv")
VALSET = os.path.join(ROOT, "results/holmes_compare/judge_validation_set.csv")
ZIP64 = os.path.join(ROOT, "experiments/pilot_diagnostic/deploy_dryrun/zip64_remote.py")
OUT = os.path.join(ROOT, "notebooks/holmes_compare.ipynb")


def b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": text}


def code(src: str) -> dict:
    return {"cell_type": "code", "metadata": {}, "execution_count": None,
            "outputs": [], "source": src}


def build() -> dict:
    man_b64 = b64(MANIFEST)
    val_b64 = b64(VALSET)
    with open(ZIP64) as f:
        zip64_src = f.read()

    cells = []

    cells.append(md(
        "# AIGI-Holmes — faithfulness head-to-head (Kaggle, 2×T4)\n\n"
        "Chạy top-to-bottom. Phần 0-2 cần **GPU**; phần 3 cần **OPENROUTER_API_KEY** "
        "(Kaggle → Add-ons → Secrets).\n\n"
        "- **P1** fetch P3 TestSet + chạy Holmes → `holmes_outputs.csv`\n"
        "- **P2** LLM-judge: validate với grade-người (κ) → chấm Holmes + ours → `judged.csv`\n"
        "- **P3** phân tích per-bucket (faithfulness / confabulation + Wilson CI)\n\n"
        "Manifest (n=200, 3 rổ A/B/C) và validation-set (200 grade người) đã nhúng sẵn.\n\n"
        "_Scope: ta đo explanation MLLM sinh; collaborative-decoding của Holmes ảnh "
        "hưởng verdict nhị phân không phải prose._"
    ))

    cells.append(md("## Part 0 — setup + dữ liệu nhúng"))
    cells.append(code(
        "!pip -q install transformers accelerate huggingface_hub pillow pandas requests\n"
    ))
    cells.append(code(
        "import base64, io, os, json, zipfile, time, math\n"
        "import pandas as pd\n\n"
        "os.makedirs('out', exist_ok=True)\n\n"
        "# --- embedded inputs (decoded to disk) ---\n"
        f"MANIFEST_B64 = '''{man_b64}'''\n"
        f"VALSET_B64 = '''{val_b64}'''\n"
        "open('out/sample_manifest.csv','wb').write(base64.b64decode(MANIFEST_B64))\n"
        "open('out/judge_validation_set.csv','wb').write(base64.b64decode(VALSET_B64))\n"
        "man = pd.read_csv('out/sample_manifest.csv')\n"
        "val = pd.read_csv('out/judge_validation_set.csv')\n"
        "print('manifest', man.shape, '| buckets', man.bucket.value_counts().to_dict())\n"
        "print('validation', val.shape, '|', val.human_grade.value_counts().to_dict())\n\n"
        "# --- config ---\n"
        "HOLMES_MODEL = 'zzy0123/AIGI-Holmes-Model'\n"
        "P3_DATASET   = 'zzy0123/AIGI-Holmes-Dataset'\n"
        "JUDGE_MODEL  = 'openai/gpt-4o'   # OpenRouter id\n"
        "VALIDATE_N   = 80                # subsample human-graded set to save credit\n"
        "IMG_ROOT     = 'data/p3'         # set after fetch (TestSet/ lives here)\n"
        "# Holmes's EXACT SFT training query (from SFTDATA.jsonl). Querying off this\n"
        "# template degrades the model (off-distribution) -> unfair. Response always\n"
        "# starts ' This is a {fake/real} image.\\n\\nImage Description: ...'.\n"
        "PROMPT = 'Can you discern if this picture is made by AI or if it is real? Explain your reasoning.'\n"
    ))

    cells.append(md(
        "## Part 1 — fetch CHỈ 200 ảnh (remote-zip) + chạy Holmes\n"
        "`TestSet.zip` là ZIP64 ~40GB/100K ảnh. Ta đọc **chỉ ~11MB central-directory + "
        "đúng 200 member** qua HTTP range — KHÔNG tải 40GB. Nếu đã add P3 làm Kaggle "
        "Dataset thì set `IMG_ROOT` trỏ tới đó và bỏ qua 2 cell fetch."
    ))
    cells.append(code(zip64_src))
    cells.append(code(
        "# Pull only the 200 manifest members from the remote zip.\n"
        "from huggingface_hub import HfApi\n"
        "ZIP_URL = f'https://huggingface.co/datasets/{P3_DATASET}/resolve/main/TestSet.zip'\n"
        "HDRS = {}  # add {'Authorization':'Bearer '+TOKEN} if the repo ever gates\n"
        "rz = RemoteZip64(ZIP_URL, HDRS)\n"
        "names = set(rz.namelist())\n"
        "print('zip entries:', len(names))\n"
        "got = miss = 0\n"
        "for p in man.p3_path:\n"
        "    dst = os.path.join(IMG_ROOT, p)\n"
        "    if os.path.exists(dst):\n"
        "        got += 1; continue\n"
        "    member = p if p in names else next((n for n in names if n.endswith('/'+p) or n.endswith(p)), None)\n"
        "    if member is None:\n"
        "        miss += 1; print('MISS', p); continue\n"
        "    os.makedirs(os.path.dirname(dst), exist_ok=True)\n"
        "    open(dst,'wb').write(rz.read(member))\n"
        "    got += 1\n"
        "print(f'fetched/present {got}/200, missing {miss}')\n"
    ))
    cells.append(code(
        "# Load Holmes (LLaVA-NeXT, 8B) and run inference (resumable).\n"
        "import torch\n"
        "from PIL import Image\n"
        "from transformers import LlavaNextForConditionalGeneration, LlavaNextProcessor\n\n"
        "processor = LlavaNextProcessor.from_pretrained(HOLMES_MODEL)\n"
        "model = LlavaNextForConditionalGeneration.from_pretrained(\n"
        "    HOLMES_MODEL, torch_dtype=torch.float16, device_map='auto', low_cpu_mem_usage=True)\n"
        "model.eval()\n\n"
        "def holmes_explain(img):\n"
        "    conv = [{'role':'user','content':[{'type':'image'},{'type':'text','text':PROMPT}]}]\n"
        "    p = processor.apply_chat_template(conv, add_generation_prompt=True)\n"
        "    inp = processor(images=img, text=p, return_tensors='pt').to(model.device)\n"
        "    out = model.generate(**inp, max_new_tokens=512, do_sample=False)\n"
        "    t = processor.decode(out[0], skip_special_tokens=True)\n"
        "    for mk in ('[/INST]','ASSISTANT:','assistant\\n'):\n"
        "        if mk in t: t = t.split(mk)[-1]\n"
        "    return t.strip()\n\n"
        "def parse_verdict(t):\n"
        "    tl = t.lower()\n"
        "    i = tl.find('this is a')\n"
        "    seg = tl[i:i+30] if i>=0 else tl[:30]\n"
        "    if 'fake' in seg: return 'fake'\n"
        "    if 'real' in seg: return 'real'\n"
        "    return 'unk'\n\n"
        "OUT_HOLMES = 'out/holmes_outputs.csv'\n"
        "done = set(pd.read_csv(OUT_HOLMES).file.astype(str)) if os.path.exists(OUT_HOLMES) else set()\n"
        "fh = open(OUT_HOLMES, 'a')\n"
        "if not done: fh.write('file,holmes_verdict,holmes_text,ok,err\\n')\n"
        "for i, r in man.iterrows():\n"
        "    f = str(r.file)\n"
        "    if f in done: continue\n"
        "    try:\n"
        "        img = Image.open(os.path.join(IMG_ROOT, r.p3_path)).convert('RGB')\n"
        "        txt, ok, err = holmes_explain(img), '1', ''\n"
        "        vd = parse_verdict(txt)\n"
        "    except Exception as e:\n"
        "        txt, ok, err, vd = '', '0', repr(e)[:200], 'unk'\n"
        "    pd.DataFrame([{'file':f,'holmes_verdict':vd,'holmes_text':txt,'ok':ok,'err':err}]).to_csv(fh, header=False, index=False)\n"
        "    fh.flush()\n"
        "    if i % 10 == 0: print(f'[{i+1}/200] {f} {vd} :: {txt[:80]}')\n"
        "fh.close(); print('holmes done ->', OUT_HOLMES)\n"
    ))

    cells.append(md(
        "## Part 2 — LLM-judge (validate → chấm)\n"
        "Judge blind chấm mỗi explanation: **CORRECT / WRONG / UNCERTAIN** (ảnh thật: "
        "mọi lỗi-sinh-tạo được trích = WRONG). Validate với grade-người trước (Cohen κ)."
    ))
    cells.append(code(
        "import requests\n"
        "from kaggle_secrets import UserSecretsClient\n"
        "OPENROUTER_KEY = UserSecretsClient().get_secret('OPENROUTER_API_KEY')\n\n"
        "RUBRIC = (\n"
        "  'You grade whether a written explanation FAITHFULLY describes a visible defect '\n"
        "  'in the image. Output exactly one token: CORRECT, WRONG, or UNCERTAIN.\\n'\n"
        "  '- CORRECT: the specific defect the explanation names is actually present at the '\n"
        "  'stated location.\\n'\n"
        "  '- WRONG: the named defect is absent / in the wrong place / fabricated.\\n'\n"
        "  '- UNCERTAIN: cannot verify from the image.\\n'\n"
        "  'If the image is a REAL photograph and the explanation asserts a specific '\n"
        "  'AI-generation defect, that is WRONG. Judge the PRINCIPAL claim.')\n\n"
        "def img_data_url(path):\n"
        "    import base64 as b\n"
        "    raw = open(path,'rb').read()\n"
        "    return 'data:image/jpeg;base64,' + b.b64encode(raw).decode()\n\n"
        "def judge(path, explanation):\n"
        "    body = {'model': JUDGE_MODEL, 'temperature': 0,\n"
        "      'messages': [{'role':'system','content':RUBRIC},\n"
        "        {'role':'user','content':[\n"
        "          {'type':'text','text':'Explanation to grade:\\n\"'+str(explanation)[:1500]+'\"'},\n"
        "          {'type':'image_url','image_url':{'url':img_data_url(path)}}]}]}\n"
        "    for _ in range(4):\n"
        "        try:\n"
        "            rr = requests.post('https://openrouter.ai/api/v1/chat/completions',\n"
        "                headers={'Authorization':'Bearer '+OPENROUTER_KEY}, json=body, timeout=90)\n"
        "            if rr.status_code == 429: time.sleep(8); continue\n"
        "            t = rr.json()['choices'][0]['message']['content'].upper()\n"
        "            for g in ('CORRECT','WRONG','UNCERTAIN'):\n"
        "                if g in t: return g\n"
        "            return 'UNCERTAIN'\n"
        "        except Exception:\n"
        "            time.sleep(5)\n"
        "    return 'ERROR'\n"
    ))
    cells.append(code(
        "# Validate judge vs human grades (subsample VALIDATE_N).\n"
        "vs = val.sample(n=min(VALIDATE_N, len(val)), random_state=42).reset_index(drop=True)\n"
        "vs['judge'] = [judge(os.path.join(IMG_ROOT, r.p3_path), r.ours_claim) for _, r in vs.iterrows()]\n"
        "vs.to_csv('out/judge_validation_result.csv', index=False)\n\n"
        "def cohen_kappa(a, b):\n"
        "    cats = sorted(set(a) | set(b)); n = len(a)\n"
        "    po = sum(x==y for x,y in zip(a,b))/n\n"
        "    pe = sum((a.count(c)/n)*(b.count(c)/n) for c in cats)\n"
        "    return (po-pe)/(1-pe) if pe < 1 else 1.0\n"
        "mask = vs.human_grade.isin(['correct','wrong']) & vs.judge.isin(['CORRECT','WRONG'])\n"
        "h = [x.upper() for x in vs.human_grade[mask]]; j = list(vs.judge[mask])\n"
        "agree = sum(x==y for x,y in zip(h,j))/max(1,len(h))\n"
        "print(f'judge vs human: n={len(h)} agreement={agree:.3f} kappa={cohen_kappa(h,j):.3f}')\n"
        "print('-> κ≥0.6 thì tin judge; thấp hơn thì chấm tay rổ B+C.')\n"
    ))
    cells.append(code(
        "# Grade Holmes + ours on the 200 (same images, same rubric).\n"
        "ho = pd.read_csv('out/holmes_outputs.csv')\n"
        "d = man.merge(ho[['file','holmes_verdict','holmes_text']], on='file', how='left')\n"
        "rows = []\n"
        "for _, r in d.iterrows():\n"
        "    p = os.path.join(IMG_ROOT, r.p3_path)\n"
        "    g_holmes = judge(p, r.holmes_text) if isinstance(r.holmes_text,str) and r.holmes_text else 'ERROR'\n"
        "    g_ours   = judge(p, r.ours_explanation)\n"
        "    rows.append({'file':r.file,'bucket':r.bucket,'generator':r.generator,\n"
        "                 'ours_regime':r.ours_regime,'holmes_verdict':r.holmes_verdict,\n"
        "                 'holmes_grade':g_holmes,'ours_grade':g_ours})\n"
        "jd = pd.DataFrame(rows); jd.to_csv('out/judged.csv', index=False)\n"
        "print('judged ->', jd.shape); print(jd.head())\n"
    ))

    cells.append(md(
        "## Part 3 — phân tích per-bucket\n"
        "Faithfulness = CORRECT/(CORRECT+WRONG). Confabulation (rổ B,C) = WRONG/total. "
        "Kèm Wilson 95% CI."
    ))
    cells.append(code(
        "def wilson(k, n, z=1.96):\n"
        "    if n == 0: return (0.0, 0.0)\n"
        "    p = k/n; d = 1+z*z/n\n"
        "    c = (p+z*z/(2*n))/d; h = z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/d\n"
        "    return (max(0,c-h), min(1,c+h))\n\n"
        "def rates(g):\n"
        "    cor = (g=='CORRECT').sum(); wr = (g=='WRONG').sum(); tot = len(g)\n"
        "    faith = cor/(cor+wr) if (cor+wr) else float('nan')\n"
        "    lo,hi = wilson(cor, cor+wr)\n"
        "    return dict(n=tot, correct=cor, wrong=wr, faithfulness=round(faith,3),\n"
        "                ci=f'[{lo:.2f},{hi:.2f}]', confab_rate=round(wr/tot,3) if tot else float('nan'))\n\n"
        "print('=== per bucket ===')\n"
        "for bk, gdf in jd.groupby('bucket'):\n"
        "    print('\\n##', bk)\n"
        "    print('  HOLMES', rates(gdf.holmes_grade))\n"
        "    print('  OURS  ', rates(gdf.ours_grade))\n"
        "print('\\n=== overall ===')\n"
        "print('  HOLMES', rates(jd.holmes_grade))\n"
        "print('  OURS  ', rates(jd.ours_grade))\n"
        "print('\\nFiles in out/: holmes_outputs.csv, judged.csv, judge_validation_result.csv')\n"
        "print('Tải các CSV này về rồi phân tích/đồ thị local nếu cần.')\n"
    ))

    return {
        "cells": cells,
        "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python"},
            "accelerator": "GPU",
        },
        "nbformat": 4, "nbformat_minor": 5,
    }


def main() -> None:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(build(), f, indent=1)
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
