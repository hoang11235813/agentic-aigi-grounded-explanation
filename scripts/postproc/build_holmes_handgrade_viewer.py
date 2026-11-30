"""Build a self-contained hand-grade viewer for the Holmes head-to-head (buckets B+C).

Judge κ=0.29 < 0.6 → the automated judge is untrustworthy on the WRONG class, so the
headline faithfulness numbers must be hand-graded. This emits one HTML (base64 images,
no external deps) where you grade EACH system's explanation independently per image:

  - Fake (bucket B, global-thin): does the explanation name a defect that is actually
    there? WRONG = confabulated/wrong-target defect.
  - Real (bucket C): does the explanation assert a fabricated AI-generation defect?
    WRONG = fabricates an artifact on a real photo; CORRECT = treats it as clean/real.

Grades auto-save to localStorage; "Export CSV" downloads file,bucket,class,holmes_grade,
ours_grade,note. Keyboard: Holmes a/s/d = correct/wrong/uncertain, Ours j/k/l, ←/→ nav.

    .venv/bin/python scripts/postproc/build_holmes_handgrade_viewer.py
"""
from __future__ import annotations

import base64
import html
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
MERGED = os.path.join(ROOT, "results/holmes_compare/holmes_merged.csv")
IMG_ROOT = os.path.join(ROOT, "data/p3")
OUT = os.path.join(ROOT, "results/holmes_compare/handgrade_viewer.html")
BUCKETS = ("B_fake_globalthin", "C_real_abstain", "C_real_confident")


def _data_uri(path: str, max_px: int = 640) -> str:
    """Downscaled JPEG thumbnail as a data URI (keeps the embedded HTML small enough
    for the browser — full-res base64 of 150 images = ~64MB, which chokes the renderer)."""
    if not os.path.exists(path):
        return ""
    import io

    from PIL import Image

    im = Image.open(path).convert("RGB")
    im.thumbnail((max_px, max_px))
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=78)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def main() -> None:
    import pandas as pd

    df = pd.read_csv(MERGED)
    df = df[df["bucket"].isin(BUCKETS)].reset_index(drop=True)
    data = []
    for i, r in df.iterrows():
        data.append({
            "i": int(i),
            "bucket": r["bucket"],
            "gen": r["generator"],
            "file": r["file"],
            "cls": r["class"],
            "img": _data_uri(os.path.join(IMG_ROOT, r["p3_path"])),
            "holmes": str(r["holmes_text"]),
            "ours": str(r["ours_explanation"]),
            "ours_regime": str(r.get("ours_regime", "")),
        })
    missing = sum(1 for d in data if not d["img"])
    print(f"cases: {len(data)} (B+C); missing images: {missing}")

    # Embed as a JSON <script> block (parsed via JSON.parse) — robust vs a giant JS
    # literal; escape "<" so no "</script>" can prematurely close the tag.
    payload = json.dumps(data, ensure_ascii=False).replace("<", "\\u003c")
    page = _HTML.replace("/*DATA*/", payload)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as f:
        f.write(page)
    print(f"wrote {OUT}")
    print(f"open: file://{OUT}")


_HTML = """<!doctype html><meta charset=utf-8>
<title>Holmes vs Ours — hand grade (B+C)</title>
<style>
 body{font:15px/1.5 system-ui,Arial;margin:0;background:#f5f5f5;color:#1a1a1a}
 #bar{position:sticky;top:0;background:#222;color:#fff;padding:8px 14px;z-index:9;display:flex;gap:14px;align-items:center;flex-wrap:wrap}
 #bar b{font-size:17px} .pill{padding:2px 8px;border-radius:10px;font-size:13px}
 .bk{background:#456} .real{background:#073} .fake{background:#922}
 #wrap{display:flex;gap:18px;padding:16px;max-width:1500px;margin:auto;align-items:flex-start}
 #imgcol{flex:0 0 540px;position:sticky;top:54px} img{max-width:540px;max-height:70vh;border:1px solid #ccc;background:#fff}
 #txt{flex:1;min-width:0}
 .sys{background:#fff;border:1px solid #ddd;border-radius:8px;padding:12px 14px;margin-bottom:14px}
 .sys h3{margin:0 0 6px} .h h3{color:#b35} .o h3{color:#268}
 .expl{white-space:pre-wrap;font-size:14px;max-height:340px;overflow:auto;background:#fafafa;padding:8px;border-radius:6px}
 button{font-size:14px;padding:6px 12px;margin:6px 6px 0 0;border:0;border-radius:6px;cursor:pointer;background:#e3e3e3}
 .c{background:#bdf7c0}.w{background:#f7c0c0}.u{background:#eee3a0}
 .sel{outline:3px solid #333;font-weight:bold}
 .g{font-weight:bold;font-size:16px}
 kbd{background:#333;color:#fff;border-radius:4px;padding:1px 6px;font-size:12px}
 #note{width:100%;box-sizing:border-box;margin-top:6px;padding:6px}
 #prog{margin-left:auto}
</style>
<div id=bar>
 <b>Holmes vs Ours — hand grade</b>
 <span id=meta></span>
 <span id=prog></span>
 <button onclick=prev()>&larr; prev</button>
 <button onclick=next_()>next &rarr;</button>
 <button onclick=exportCsv() style="background:#47a;color:#fff">Export CSV</button>
</div>
<div id=hint style="padding:8px 16px;background:#fffbe6;font-size:13px">
 Chấm <b>độc lập từng hệ</b> theo ảnh. <b>Fake (rổ B):</b> defect nêu ra có THẬT/đúng chỗ? sai/bịa → wrong.
 <b>Real (rổ C):</b> có bịa artifact-AI trên ảnh thật không? bịa → wrong, coi là sạch/thật → correct.
 Phím: Holmes <kbd>a</kbd>correct <kbd>s</kbd>wrong <kbd>d</kbd>uncertain · Ours <kbd>j</kbd>correct <kbd>k</kbd>wrong <kbd>l</kbd>uncertain · <kbd>&larr;</kbd><kbd>&rarr;</kbd> nav. Tự lưu trong trình duyệt.
</div>
<div id=wrap>
 <div id=imgcol><img id=img><div id=imeta style="font-size:12px;color:#666"></div></div>
 <div id=txt>
  <div class="sys h"><h3>Holmes</h3><div class=expl id=hexpl></div>
   <div>grade: <span class=g id=hg>—</span></div>
   <button class=c id=hc onclick="setg('h','correct')">[a] correct</button>
   <button class=w id=hw onclick="setg('h','wrong')">[s] wrong</button>
   <button class=u id=hu onclick="setg('h','uncertain')">[d] uncertain</button>
  </div>
  <div class="sys o"><h3>Ours</h3><div class=expl id=oexpl></div>
   <div>grade: <span class=g id=og>—</span></div>
   <button class=c id=oc onclick="setg('o','correct')">[j] correct</button>
   <button class=w id=ow onclick="setg('o','wrong')">[k] wrong</button>
   <button class=u id=ou onclick="setg('o','uncertain')">[l] uncertain</button>
   <textarea id=note rows=2 placeholder="note (optional)"></textarea>
  </div>
 </div>
</div>
<script id=cases type="application/json">/*DATA*/</script>
<script>
const D=JSON.parse(document.getElementById('cases').textContent);
const KEY='holmes_handgrade_v1';
let G=JSON.parse(localStorage.getItem(KEY)||'{}');
let cur=0;
function save(){localStorage.setItem(KEY,JSON.stringify(G))}
function rec(){return G[D[cur].file]||(G[D[cur].file]={h:'',o:'',note:''})}
function setg(sys,v){rec()[sys]=v;save();render()}
function setbtn(sys,v){for(const g of ['correct','wrong','uncertain']){
  document.getElementById(sys+g[0]).classList.toggle('sel',v===g)}
  document.getElementById(sys+'g').textContent=v||'—'}
function render(){
 const d=D[cur],r=rec();
 const isreal=d.cls && d.cls.indexOf('real')>=0;
 document.getElementById('img').src=d.img;
 document.getElementById('imeta').textContent=d.file+' · '+d.gen+(d.img?'':'  [NO IMAGE]');
 document.getElementById('meta').innerHTML='#'+(cur+1)+'/'+D.length+
   ' <span class="pill bk">'+d.bucket+'</span> <span class="pill '+(isreal?'real':'fake')+'">'+
   (isreal?'REAL':'FAKE')+'</span>';
 document.getElementById('hexpl').textContent=d.holmes;
 document.getElementById('oexpl').textContent=d.ours+(d.ours_regime?('\\n\\n[regime: '+d.ours_regime+']'):'');
 setbtn('h',r.h);setbtn('o',r.o);
 document.getElementById('note').value=r.note||'';
 const done=Object.values(G).filter(x=>x.h&&x.o).length;
 document.getElementById('prog').textContent='graded '+done+'/'+D.length;
}
function prev(){if(cur>0){cur--;render()}}
function next_(){if(cur<D.length-1){cur++;render()}}
document.getElementById('note').addEventListener('input',e=>{rec().note=e.target.value;save()});
document.addEventListener('keydown',e=>{
 if(e.target.tagName==='TEXTAREA')return;
 const m={a:['h','correct'],s:['h','wrong'],d:['h','uncertain'],
          j:['o','correct'],k:['o','wrong'],l:['o','uncertain']};
 if(m[e.key]){setg(...m[e.key])}
 else if(e.key==='ArrowLeft')prev();
 else if(e.key==='ArrowRight')next_();
});
function exportCsv(){
 let rows=[['file','bucket','class','holmes_grade','ours_grade','note']];
 for(const d of D){const r=G[d.file]||{};
   rows.push([d.file,d.bucket,d.cls,r.h||'',r.o||'',(r.note||'').replace(/[\\n,]/g,' ')])}
 const csv=rows.map(r=>r.map(x=>'"'+String(x).replace(/"/g,'""')+'"').join(',')).join('\\n');
 const a=document.createElement('a');
 a.href=URL.createObjectURL(new Blob([csv],{type:'text/csv'}));
 a.download='holmes_handgrade.csv';a.click();
}
render();
</script>
"""


if __name__ == "__main__":
    main()
