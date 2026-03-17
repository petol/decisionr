import json
import re
from pathlib import Path

import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse

from decisionr.config import OUTPUT_DIR

app = FastAPI()


def _decisions_dir() -> Path:
    return Path(OUTPUT_DIR)


def _load(name: str) -> dict:
    safe = re.fullmatch(r"decision_\d{8}_\d{6}", name)
    if not safe:
        raise HTTPException(status_code=400, detail="Invalid name")
    path = _decisions_dir() / f"{name}.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Not found")
    return json.loads(path.read_text())


@app.get("/api/decisions")
def list_decisions():
    files = sorted(_decisions_dir().glob("decision_*.json"), reverse=True)
    out = []
    for f in files:
        try:
            data = json.loads(f.read_text())
            out.append({
                "name": f.stem,
                "question": data.get("question", ""),
                "decision": data["final_decision"]["decision"],
                "vote_tally": data["final_decision"]["vote_tally"],
                "generated_at": data.get("generated_at", ""),
            })
        except Exception:
            pass
    return JSONResponse(out)


@app.get("/api/decisions/{name}")
def get_decision(name: str):
    return JSONResponse(_load(name))


@app.get("/", response_class=HTMLResponse)
def index():
    return HTML


HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>decisionr</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

  :root {
    --bg: #0f1117;
    --surface: #1a1d27;
    --surface2: #22263a;
    --border: #2e3148;
    --text: #e2e8f0;
    --muted: #8892a4;
    --accent: #7c6af7;
    --yes: #34d399;
    --no: #f87171;
    --radius: 10px;
  }

  body { background: var(--bg); color: var(--text); font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif; font-size: 14px; line-height: 1.6; display: flex; height: 100vh; overflow: hidden; }

  /* Sidebar */
  #sidebar { width: 300px; min-width: 300px; background: var(--surface); border-right: 1px solid var(--border); display: flex; flex-direction: column; overflow: hidden; }
  #sidebar h1 { padding: 20px; font-size: 18px; font-weight: 700; letter-spacing: -0.3px; color: var(--accent); border-bottom: 1px solid var(--border); }
  #sidebar h1 span { color: var(--muted); font-weight: 400; font-size: 13px; margin-left: 6px; }
  #list { overflow-y: auto; flex: 1; }
  .item { padding: 14px 18px; cursor: pointer; border-bottom: 1px solid var(--border); transition: background 0.15s; }
  .item:hover { background: var(--surface2); }
  .item.active { background: var(--surface2); border-left: 3px solid var(--accent); }
  .item-date { font-size: 11px; color: var(--muted); margin-bottom: 4px; font-family: monospace; }
  .item-q { font-size: 13px; font-weight: 500; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
  .item-tally { margin-top: 5px; display: flex; gap: 6px; }
  .badge { font-size: 11px; padding: 2px 7px; border-radius: 20px; font-weight: 600; }
  .badge.yes { background: #064e3b; color: var(--yes); }
  .badge.no  { background: #450a0a; color: var(--no); }

  /* Bias badges (research phase) — distinct from vote badges */
  .bias-badge { font-size: 11px; padding: 2px 7px; border-radius: 20px; font-weight: 600; margin-left: 8px; }
  .bias-badge.yes     { background: #1a3a2a; color: #6ee7b7; border: 1px solid #065f46; }
  .bias-badge.no      { background: #3a1a1a; color: #fca5a5; border: 1px solid #7f1d1d; }
  .bias-badge.neutral { background: #1e2235; color: #a5b4fc; border: 1px solid #3730a3; }

  /* Main */
  #main { flex: 1; overflow-y: auto; padding: 32px 40px; }
  #empty { display: flex; align-items: center; justify-content: center; height: 100%; color: var(--muted); font-size: 16px; }

  .section { margin-bottom: 28px; }
  .label { font-size: 11px; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase; color: var(--muted); margin-bottom: 8px; }

  .question-box { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px 20px; font-size: 16px; font-weight: 600; line-height: 1.5; }

  .decision-box { background: var(--surface2); border: 1px solid var(--border); border-left: 4px solid var(--accent); border-radius: var(--radius); padding: 16px 20px; font-size: 15px; font-weight: 500; }

  .rationale-box { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px 20px; color: #c4cedf; white-space: pre-wrap; font-size: 13.5px; }

  /* Vote tally bar */
  .tally-wrap { display: flex; align-items: center; gap: 14px; }
  .tally-bar { flex: 1; height: 10px; background: var(--border); border-radius: 99px; overflow: hidden; }
  .tally-fill { height: 100%; background: var(--yes); border-radius: 99px; transition: width 0.4s ease; }
  .tally-nums { font-size: 13px; white-space: nowrap; }
  .t-yes { color: var(--yes); font-weight: 700; }
  .t-no  { color: var(--no);  font-weight: 700; }

  /* Cards grid */
  .cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(280px, 1fr)); gap: 14px; }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); padding: 16px; }
  .card-header { display: flex; align-items: center; justify-content: space-between; margin-bottom: 10px; }
  .card-agent { font-weight: 700; font-size: 13px; }
  .card-model { font-size: 11px; color: var(--muted); margin-top: 2px; }
  .vote-badge { font-size: 13px; font-weight: 800; padding: 3px 10px; border-radius: 20px; }
  .vote-badge.yes { background: #064e3b; color: var(--yes); }
  .vote-badge.no  { background: #450a0a; color: var(--no); }
  .card-text { font-size: 13px; color: #c4cedf; line-height: 1.55; }

  /* Research accordion */
  details { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius); margin-bottom: 10px; overflow: hidden; }
  summary { padding: 13px 16px; cursor: pointer; font-weight: 600; display: flex; align-items: center; gap: 10px; list-style: none; user-select: none; }
  summary::-webkit-details-marker { display: none; }
  summary::before { content: '›'; font-size: 18px; color: var(--muted); transition: transform 0.2s; display: inline-block; }
  details[open] summary::before { transform: rotate(90deg); }
  .research-model { font-size: 11px; color: var(--muted); font-weight: 400; margin-left: auto; }
  .research-decision { margin: 0 16px 10px; padding: 10px 14px; background: var(--surface2); border-radius: 7px; font-weight: 500; font-size: 13px; }
  .research-rationale { margin: 0 16px 16px; font-size: 13px; color: #c4cedf; white-space: pre-wrap; line-height: 1.6; }

  ::-webkit-scrollbar { width: 6px; } ::-webkit-scrollbar-track { background: transparent; } ::-webkit-scrollbar-thumb { background: var(--border); border-radius: 3px; }
</style>
</head>
<body>

<nav id="sidebar">
  <h1>decisionr <span id="count"></span></h1>
  <div id="list"></div>
</nav>

<main id="main">
  <div id="empty">Select a decision from the sidebar</div>
  <div id="content" style="display:none"></div>
</main>

<script>
  let current = null;

  function fmtDate(s) {
    // s = "20260317_232634"
    const y = s.slice(0,4), mo = s.slice(4,6), d = s.slice(6,8);
    const h = s.slice(9,11), mi = s.slice(11,13), sec = s.slice(13,15);
    return `${y}-${mo}-${d} ${h}:${mi}:${sec}`;
  }

  async function loadList() {
    const res = await fetch('/api/decisions');
    const items = await res.json();
    document.getElementById('count').textContent = `${items.length} decision${items.length !== 1 ? 's' : ''}`;
    const list = document.getElementById('list');
    list.innerHTML = '';
    items.forEach(it => {
      const el = document.createElement('div');
      el.className = 'item';
      el.dataset.name = it.name;
      const yes = it.vote_tally.yes, no = it.vote_tally.no;
      el.innerHTML = `
        <div class="item-date">${fmtDate(it.generated_at)}</div>
        <div class="item-q">${esc(it.question)}</div>
        <div class="item-tally">
          <span class="badge yes">✓ ${yes} yes</span>
          <span class="badge no">✗ ${no} no</span>
        </div>`;
      el.addEventListener('click', () => selectItem(it.name, el));
      list.appendChild(el);
    });
    // auto-select first
    if (items.length) list.querySelector('.item').click();
  }

  async function selectItem(name, el) {
    document.querySelectorAll('.item').forEach(i => i.classList.remove('active'));
    el.classList.add('active');
    current = name;
    const res = await fetch(`/api/decisions/${name}`);
    const data = await res.json();
    render(data);
  }

  function esc(s) {
    return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
  }

  function render(d) {
    const fd = d.final_decision;
    const yes = fd.vote_tally.yes, total = fd.vote_tally.total, no = fd.vote_tally.no;
    const pct = total ? Math.round(yes / total * 100) : 0;

    const voteCards = d.vote_phase.map(v => `
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-agent">${esc(v.agent_id)}</div>
            <div class="card-model">${esc(v.model)}</div>
          </div>
          <span class="vote-badge ${v.vote}">${v.vote.toUpperCase()}</span>
        </div>
        <div class="card-text">${esc(v.reason)}</div>
      </div>`).join('');

    const researchItems = d.research_phase.map(r => `
      <details>
        <summary>
          ${esc(r.agent_id)}
          <span class="research-model">${esc(r.model)}</span>
          <span class="bias-badge ${r.bias || 'neutral'}">${(r.bias || 'neutral').toUpperCase()}</span>
        </summary>
        <div class="research-decision">${esc(r.suggested_decision)}</div>
        <div class="research-rationale">${esc(r.rationale)}</div>
      </details>`).join('');

    document.getElementById('content').innerHTML = `
      <div class="section">
        <div class="label">Question</div>
        <div class="question-box">${esc(d.question)}</div>
      </div>

      <div class="section">
        <div class="label">Synthesized Decision</div>
        <div class="decision-box">${esc(fd.decision)}</div>
      </div>

      <div class="section">
        <div class="label">Rationale</div>
        <div class="rationale-box">${esc(fd.rationale)}</div>
      </div>

      <div class="section">
        <div class="label">Vote — ${yes} yes / ${no} no</div>
        <div class="tally-wrap">
          <div class="tally-bar"><div class="tally-fill" style="width:${pct}%"></div></div>
          <div class="tally-nums"><span class="t-yes">${yes}</span> / <span class="t-no">${no}</span></div>
        </div>
      </div>

      <div class="section">
        <div class="label">Votes</div>
        <div class="cards">${voteCards}</div>
      </div>

      <div class="section">
        <div class="label">Research</div>
        ${researchItems}
      </div>
    `;

    document.getElementById('empty').style.display = 'none';
    document.getElementById('content').style.display = 'block';
  }

  loadList();
</script>
</body>
</html>
"""


def run():
    uvicorn.run("decisionr.viewer:app", host="127.0.0.1", port=8000, reload=True)


if __name__ == "__main__":
    run()
