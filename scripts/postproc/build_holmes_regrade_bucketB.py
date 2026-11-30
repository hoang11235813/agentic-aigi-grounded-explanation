#!/usr/bin/env python3
"""Re-grade viewer for Holmes claims on bucket B (fake/GLOBAL-THIN), to produce a
STANDARD confab/false-claim statistic that correctly folds in GLOBAL claims.

Why: Holmes confabulates at TWO levels — local (Key Explanation: specific
region/text defects) AND global (the "reasons why fake" checklist: shadows /
edges / texture / distortion / hue / clarity / perspective / "overly perfect").
The earlier tag-grading mixed/under-counted the global ones (e.g. an "overly
perfect/smooth/lacks imperfections" claim on an image that is actually distorted
is a FALSE observation `w`, NOT vacuous trope `u`). Classification is
image-dependent → keyword heuristics fail → human must re-grade with the image.

This viewer lists, per case, the image + every Holmes claim split LOCAL / GLOBAL
(no pre-classification), with grade buttons h/p/o/w/u. Ours is shown for context
(abstains in this regime). Export -> holmes_regradeB_filled.csv, then score with
the companion snippet (printed at the end).
"""
import base64
import csv
import json
import os
import re

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
HC = os.path.join(ROOT, "results/holmes_compare")
MERGED = os.path.join(HC, "holmes_merged.csv")
HANDGRADE = os.path.join(HC, "holmes_handgrade_50fake.csv")
IMG_ROOT = os.path.join(ROOT, "data/p3")

# Scope: only re-grade the cases currently graded 'uncertain' (where the global
# overly-on-distorted=w reclassification can flip case-letter uncertain->wrong).
UNCERTAIN_ONLY = True

GLOBAL_HDR = re.compile(
    r"(reasons why this image is fake|critical clues|reasons why this image is ai"
    r"|why this image is fake|determine that this image|here are the reasons)", re.I)


def clean(s: str) -> str:
    return re.sub(r"\s+", " ", s or "").strip()


def items_after(body: str) -> list[str]:
    parts = re.split(r"\n\s*\d+\.\s+", "\n" + (body or ""))
    out = []
    for p in parts:
        p = clean(p)
        if len(p) < 6:
            continue
        # drop the bold ** markers, keep header+issue readable
        p = p.replace("**", "")
        out.append(p)
    return out


def split_claims(text: str) -> tuple[list[str], list[str]]:
    text = text or ""
    # drop leading "This is a fake image." + Image Description caption
    ke = re.search(r"Key Explanation:(.*)", text, re.S)
    body = ke.group(1) if ke else text
    m = GLOBAL_HDR.search(body)
    local_body = body[:m.start()] if m else body
    glob_body = body[m.start():] if m else ""
    local = items_after(local_body)
    glob = items_after(glob_body)
    # if no Key Explanation structure, treat everything as one bucket
    if not ke and not glob:
        local = items_after(body)
    return local, glob


def b64(path: str) -> str:
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def main() -> None:
    rows = [r for r in csv.DictReader(open(MERGED)) if r["bucket"] == "B_fake_globalthin"]
    if UNCERTAIN_ONLY:
        unc = {r["file"] for r in csv.DictReader(open(HANDGRADE))
               if r["bucket"].startswith("B") and r["holmes_grade"].strip().lower() == "uncertain"}
        rows = [r for r in rows if r["file"] in unc]
        print(f"scoped to {len(rows)} 'uncertain' bucket-B cases: {sorted(unc)}")
    cases = []
    for i, r in enumerate(rows, 1):
        local, glob = split_claims(r["holmes_text"])
        img = os.path.join(IMG_ROOT, r["p3_path"])
        claims = []
        for j, c in enumerate(local):
            claims.append({"uid": f"B{i:02d}-L{j}", "lvl": "LOCAL", "text": c})
        for j, c in enumerate(glob):
            claims.append({"uid": f"B{i:02d}-G{j}", "lvl": "GLOBAL", "text": c})
        cases.append({"id": f"B{i:02d}", "file": r["file"],
                      "img_b64": b64(img), "ext": os.path.splitext(img)[1].lstrip("."),
                      "ours": clean(r["ours_explanation"])[:200], "claims": claims})
    suffix = "_uncertain" if UNCERTAIN_ONLY else ""
    _html(cases, suffix)
    nL = sum(c["lvl"] == "LOCAL" for cs in cases for c in cs["claims"])
    nG = sum(c["lvl"] == "GLOBAL" for cs in cases for c in cs["claims"])
    print(f"cases={len(cases)}  claims local={nL} global={nG}")
    print(f"wrote results/holmes_compare/holmes_regradeB{suffix}_viewer.html")
    print(f"After grading -> Export -> holmes_regradeB{suffix}_filled.csv, then run scoring.")


def _html(cases: list, suffix: str = "") -> None:
    tpl = """<!doctype html><meta charset=utf-8><title>Holmes bucket B re-grade</title>
<style>
body{font-family:system-ui,Arial;margin:0;background:#111;color:#eee}
.case{display:flex;gap:16px;padding:14px;border-bottom:2px solid #333}
.case img{max-width:44vw;max-height:78vh;object-fit:contain;background:#000;position:sticky;top:8px}
.cl{flex:1}.ours{font-size:12px;color:#7aa;background:#0c1c1c;padding:6px;border-radius:5px;margin-bottom:8px}
.claim{padding:7px;margin:5px 0;background:#1c1c1c;border-radius:6px}
.bd{font-size:10px;padding:1px 5px;border-radius:3px;margin-right:6px}
.LOCAL{background:#243; color:#9d9}.GLOBAL{background:#423; color:#d9b}
button.g{margin-right:4px;padding:2px 9px;border:1px solid #555;background:#222;color:#ccc;cursor:pointer;border-radius:4px;font-weight:bold}
.h{} .sel-h{background:#1b5e20;color:#fff}.sel-p{background:#33691e;color:#fff}
.sel-o{background:#8e1b1b;color:#fff}.sel-w{background:#b71c1c;color:#fff}.sel-u{background:#7a6000;color:#fff}
#bar{position:fixed;bottom:0;left:0;right:0;background:#000;padding:8px;text-align:center}
.hint{font-size:11px;color:#888;margin-left:10px}
</style>
<div id=app></div>
<div id=bar><span id=prog></span>
<span class=hint>h=hit p=partial o=over-fire(bịa) w=wrong(false-obs, vd "overly perfect" trên ảnh distorted) u=trope/vacuous</span>
&nbsp;<button onclick=exportCsv()>Export CSV</button></div>
<script>
const CASES=__DATA__;const GR=['h','p','o','w','u'];
const store=JSON.parse(localStorage.getItem('regradeB')||'{}');
function save(){localStorage.setItem('regradeB',JSON.stringify(store));prog();}
function setG(uid,v){store[uid]=v;save();render();}
function prog(){let n=0,d=0;CASES.forEach(c=>c.claims.forEach(cl=>{n++;if(store[cl.uid])d++;}));
 document.getElementById('prog').textContent=d+' / '+n+' claims graded';}
function render(){const app=document.getElementById('app');app.innerHTML='';
 CASES.forEach(c=>{const d=document.createElement('div');d.className='case';
  const cl=c.claims.map(cl=>{const s=store[cl.uid]||'';
   const btns=GR.map(g=>`<button class="g ${s==g?'sel-'+g:''}" onclick="setG('${cl.uid}','${g}')">${g}</button>`).join('');
   return `<div class=claim><span class="bd ${cl.lvl}">${cl.lvl}</span>${cl.text}<div style=margin-top:5px>${btns}</div></div>`}).join('');
  d.innerHTML=`<img src="data:image/${c.ext};base64,${c.img_b64}">
   <div class=cl><h3>${c.id} — ${c.file}</h3>
   <div class=ours>OURS (context, abstain): ${c.ours}</div>${cl}</div>`;
  app.appendChild(d);});prog();}
function exportCsv(){let out='claim_uid,grade\\n';for(const k in store)out+=k+','+store[k]+'\\n';
 const b=new Blob([out],{type:'text/csv'});const a=document.createElement('a');
 a.href=URL.createObjectURL(b);a.download='holmes_regradeB_filled.csv';a.click();}
render();
</script>"""
    html = (tpl.replace("__DATA__", json.dumps(cases))
               .replace("'regradeB'", f"'regradeB{suffix}'")
               .replace("holmes_regradeB_filled.csv", f"holmes_regradeB{suffix}_filled.csv"))
    with open(os.path.join(HC, f"holmes_regradeB{suffix}_viewer.html"), "w") as f:
        f.write(html)


if __name__ == "__main__":
    main()
