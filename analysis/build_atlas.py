"""Build the interactive "Atlas des verdicts" from docs/hypotheses.json.

Two jobs:
  1. VALIDATE — every hypothesis's referenced figure and JSON must actually exist on
     disk, and its verdict must be one of {confirmée, réfutée, nuancée}. This turns the
     hypotheses registry into an auditable claim -> evidence graph: an orphaned claim
     (pointing at a missing figure/JSON) fails loudly.
  2. RENDER — inline the validated data into a self-contained docs/index.html
     (vanilla JS, no CDN, works on GitHub Pages served from the repo root, and locally
     via file://). Single source of truth = docs/hypotheses.json.

Run (pure stdlib, no deps):  python analysis/build_atlas.py
"""
from __future__ import annotations

import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC = os.path.join(ROOT, "docs", "hypotheses.json")
OUT = os.path.join(ROOT, "docs", "index.html")
VERDICTS = {"confirmée", "réfutée", "nuancée"}


def validate(data):
    problems = []
    for h in data["hypotheses"]:
        hid = h.get("id", "?")
        if h.get("verdict") not in VERDICTS:
            problems.append(f"{hid}: verdict invalide '{h.get('verdict')}'")
        for key in ("figure", "json"):
            ref = h.get(key)
            if ref and not os.path.exists(os.path.join(ROOT, ref)):
                problems.append(f"{hid}: {key} introuvable -> {ref}")
    return problems


TEMPLATE = r"""<!doctype html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Atlas des verdicts — MD des solides pharmaceutiques amorphes</title>
<style>
  :root{
    --bg:#0f1117; --panel:#171a22; --panel2:#1e222c; --line:#2a2f3a;
    --txt:#e7e9ee; --muted:#9aa3b2; --mono:#cdd6f4;
    --conf:#2ecc71; --ref:#e74c3c; --nua:#f1a933; --accent:#5b8def;
  }
  *{box-sizing:border-box}
  body{margin:0;background:var(--bg);color:var(--txt);
       font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Helvetica,Arial,sans-serif;
       line-height:1.5}
  .wrap{max-width:1180px;margin:0 auto;padding:28px 20px 60px}
  header h1{margin:0 0 6px;font-size:1.7rem;letter-spacing:.2px}
  header p{margin:0 0 18px;color:var(--muted);max-width:70ch}
  .counts{display:flex;gap:10px;flex-wrap:wrap;margin-bottom:22px}
  .pill{border:1px solid var(--line);border-radius:999px;padding:6px 14px;font-size:.9rem;
        background:var(--panel);display:flex;align-items:center;gap:8px}
  .dot{width:9px;height:9px;border-radius:50%}
  .dot.conf{background:var(--conf)} .dot.ref{background:var(--ref)} .dot.nua{background:var(--nua)}
  .controls{display:flex;gap:12px;flex-wrap:wrap;align-items:center;margin-bottom:20px}
  input[type=search]{flex:1;min-width:220px;background:var(--panel);border:1px solid var(--line);
        color:var(--txt);border-radius:10px;padding:10px 12px;font-size:.95rem}
  .btns{display:flex;gap:6px;flex-wrap:wrap}
  .btn{background:var(--panel);border:1px solid var(--line);color:var(--muted);
       border-radius:8px;padding:7px 12px;font-size:.85rem;cursor:pointer}
  .btn.active{color:#fff;border-color:var(--accent);background:#20304f}
  .btn.v-conf.active{border-color:var(--conf);background:#12331f;color:#c8f7d8}
  .btn.v-ref.active{border-color:var(--ref);background:#3a1512;color:#f9cfc9}
  .btn.v-nua.active{border-color:var(--nua);background:#3a2a10;color:#f7e2b8}
  .grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(320px,1fr));gap:14px}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 15px;
        cursor:pointer;transition:border-color .15s,transform .05s}
  .card:hover{border-color:#3b455a}
  .card.open{border-color:var(--accent)}
  .card .row{display:flex;align-items:center;gap:8px;margin-bottom:8px}
  .idbadge{font-weight:700;font-size:.8rem;color:var(--mono);background:var(--panel2);
           border:1px solid var(--line);border-radius:6px;padding:2px 7px}
  .vbadge{font-size:.72rem;text-transform:uppercase;letter-spacing:.5px;font-weight:700;
          border-radius:6px;padding:3px 8px}
  .vbadge.conf{background:#12331f;color:var(--conf);border:1px solid #1e5b36}
  .vbadge.ref{background:#3a1512;color:var(--ref);border:1px solid #6e2820}
  .vbadge.nua{background:#3a2a10;color:var(--nua);border:1px solid #6e551d}
  .phase{margin-left:auto;font-size:.75rem;color:var(--muted);background:var(--panel2);
         border:1px solid var(--line);border-radius:6px;padding:2px 8px}
  .claim{font-weight:600;margin:0 0 8px;font-size:.98rem}
  .num{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.82rem;
       color:var(--mono);background:var(--panel2);border-radius:6px;padding:6px 9px}
  .evidence{margin-top:12px;border-top:1px solid var(--line);padding-top:12px;display:none}
  .card.open .evidence{display:block}
  .evidence p{margin:0 0 10px;color:#c7cddb;font-size:.9rem}
  .evidence img{max-width:100%;border-radius:8px;border:1px solid var(--line);background:#000}
  .links{display:flex;gap:8px;flex-wrap:wrap;margin-top:10px}
  .links a{font-size:.8rem;color:var(--accent);text-decoration:none;border:1px solid var(--line);
           border-radius:6px;padding:4px 9px}
  .links a:hover{border-color:var(--accent)}
  .empty{color:var(--muted);padding:30px 0;text-align:center}
  footer{margin-top:34px;color:var(--muted);font-size:.82rem;border-top:1px solid var(--line);padding-top:16px}
  footer a{color:var(--accent);text-decoration:none}
</style>
</head>
<body>
<div class="wrap">
  <header>
    <h1>Atlas des verdicts</h1>
    <p>Les 21 hypothèses du projet <em>MD des solides pharmaceutiques amorphes</em>, chacune posée
       puis tranchée. Un tiers d'entre elles sont <strong>réfutées</strong> — c'est le point : la
       science honnête se lit d'un coup d'œil. Clique une carte pour voir la preuve.</p>
  </header>

  <div class="counts">
    <span class="pill"><span class="dot conf"></span>__NCONF__ confirmées</span>
    <span class="pill"><span class="dot ref"></span>__NREF__ réfutées</span>
    <span class="pill"><span class="dot nua"></span>__NNUA__ nuancées</span>
  </div>

  <div class="controls">
    <input id="q" type="search" placeholder="Rechercher (énoncé, chiffre, raisonnement…)">
    <div class="btns" id="verdictBtns">
      <button class="btn active" data-verdict="all">Tous</button>
      <button class="btn v-conf" data-verdict="confirmée">Confirmées</button>
      <button class="btn v-ref" data-verdict="réfutée">Réfutées</button>
      <button class="btn v-nua" data-verdict="nuancée">Nuancées</button>
    </div>
  </div>
  <div class="btns" id="phaseBtns" style="margin-bottom:18px"></div>

  <div class="grid" id="grid"></div>
  <div class="empty" id="empty" style="display:none">Aucune hypothèse ne correspond au filtre.</div>

  <footer>
    Généré depuis <code>docs/hypotheses.json</code> par <code>analysis/build_atlas.py</code>
    (chaque verdict est vérifié : sa figure et son JSON existent). __GENNOTE__ —
    voir le <a href="../CAHIER_DE_LABORATOIRE.md">cahier de laboratoire</a>.
  </footer>
</div>

<script>
const DATA = __DATA__;
const VC = {"confirmée":"conf","réfutée":"ref","nuancée":"nua"};
let fVerdict = "all", fPhase = "all", fQ = "";

const grid = document.getElementById("grid");
const empty = document.getElementById("empty");

// phase filter buttons
const phases = ["all", ...Array.from(new Set(DATA.hypotheses.map(h=>h.phase)))];
const pb = document.getElementById("phaseBtns");
phases.forEach((p,i)=>{
  const b=document.createElement("button");
  b.className="btn"+(i===0?" active":""); b.dataset.phase=p;
  b.textContent = p==="all" ? "Toutes phases" : ("Phase "+p);
  b.onclick=()=>{fPhase=p; setActive(pb,b); render();};
  pb.appendChild(b);
});
function setActive(container,btn){[...container.children].forEach(c=>c.classList.remove("active"));btn.classList.add("active");}

document.querySelectorAll("#verdictBtns .btn").forEach(b=>{
  b.onclick=()=>{fVerdict=b.dataset.verdict; setActive(document.getElementById("verdictBtns"),b); render();};
});
document.getElementById("q").addEventListener("input",e=>{fQ=e.target.value.toLowerCase();render();});

function matches(h){
  if(fVerdict!=="all" && h.verdict!==fVerdict) return false;
  if(fPhase!=="all" && h.phase!==fPhase) return false;
  if(fQ){
    const hay=(h.id+" "+h.claim+" "+h.number+" "+h.reasoning).toLowerCase();
    if(!hay.includes(fQ)) return false;
  }
  return true;
}

function card(h){
  const v=VC[h.verdict];
  const el=document.createElement("div"); el.className="card";
  const fig = h.figure ? `<p><img loading="lazy" src="../${h.figure}" alt="preuve ${h.id}"></p>` : "";
  const links=[];
  if(h.figure) links.push(`<a href="../${h.figure}" target="_blank">figure ↗</a>`);
  if(h.json) links.push(`<a href="../${h.json}" target="_blank">données JSON ↗</a>`);
  el.innerHTML=`
    <div class="row">
      <span class="idbadge">${h.id}</span>
      <span class="vbadge ${v}">${h.verdict}</span>
      <span class="phase">Phase ${h.phase}</span>
    </div>
    <p class="claim">${h.claim}</p>
    <div class="num">${h.number}</div>
    <div class="evidence">
      <p>${h.reasoning}</p>
      ${fig}
      <div class="links">${links.join("")}</div>
    </div>`;
  el.onclick=(e)=>{ if(e.target.tagName==="A") return; el.classList.toggle("open"); };
  return el;
}

function render(){
  grid.innerHTML="";
  const shown=DATA.hypotheses.filter(matches);
  shown.forEach(h=>grid.appendChild(card(h)));
  empty.style.display = shown.length? "none":"block";
}
render();
</script>
</body>
</html>
"""


def main():
    with open(SRC, encoding="utf-8") as f:
        data = json.load(f)

    problems = validate(data)
    hyps = data["hypotheses"]
    counts = {v: sum(1 for h in hyps if h["verdict"] == v) for v in VERDICTS}

    html = (TEMPLATE
            .replace("__DATA__", json.dumps(data, ensure_ascii=False))
            .replace("__NCONF__", str(counts["confirmée"]))
            .replace("__NREF__", str(counts["réfutée"]))
            .replace("__NNUA__", str(counts["nuancée"]))
            .replace("__GENNOTE__", f"{len(hyps)} hypothèses"))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"{len(hyps)} hypotheses  |  "
          f"{counts['confirmée']} confirmées / {counts['réfutée']} réfutées / {counts['nuancée']} nuancées")
    if problems:
        print(f"\n⚠ {len(problems)} référence(s) manquante(s) — à corriger avant de partager :")
        for p in problems:
            print("  -", p)
    else:
        print("✓ toutes les références (figure + JSON) existent")
    print(f"wrote {os.path.relpath(OUT, ROOT)}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
