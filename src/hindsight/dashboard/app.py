"""Self-contained HTML debugging dashboard.

Produces a single ``.html`` file (no server, no external assets) that lets you
browse recorded runs, see the execution graph and trace timeline, and inspect the
attribution verdict (counterfactual root-cause vs. ground truth) for each failure.
A summary of the evaluation results sits at the top.
"""

from __future__ import annotations

import json
from typing import List

from ..attribution.counterfactual import CounterfactualAttributor
from ..schema import Run


def _truncate(s: str, n: int = 160) -> str:
    s = str(s)
    return s if len(s) <= n else s[: n - 1] + "…"


def _run_payload(run: Run, cf) -> dict:
    gt = run.ground_truth
    step_by_id = {ev.id: ev.step_index for ev in run.ordered()}
    events = []
    for ev in run.ordered():
        events.append({
            "step": ev.step_index,
            "agent": ev.agent,
            "role": ev.name,
            "type": ev.type.value,
            "output": _truncate(ev.output),
            "decisive": bool(gt and ev.id == gt.decisive_event_id),
            "predicted": bool(ev.id == cf.predicted_event_id),
        })
    edges = []
    for ev in run.ordered():
        for c in ev.consumes:
            if c in step_by_id:
                edges.append([step_by_id[c], ev.step_index])
    return {
        "run_id": run.run_id,
        "task": run.task,
        "outcome": run.outcome.value,
        "fault_type": gt.fault_type if gt else None,
        "final": _truncate(run.final_output, 120),
        "expected": _truncate(run.expected_output, 120),
        "culprit_agent": gt.culprit_agent if gt else None,
        "decisive_step": gt.decisive_step_index if gt else None,
        "cf_agent": cf.predicted_agent,
        "cf_step": cf.predicted_step_index,
        "cf_correct": bool(gt and cf.predicted_agent == gt.culprit_agent),
        "cf_extra_runs": cf.extra_runs,
        "events": events,
        "edges": edges,
    }


def build_dashboard(runs: List[Run], eval_result=None, max_runs: int = 40) -> str:
    cf = CounterfactualAttributor()
    payload = [_run_payload(r, cf.attribute(r)) for r in runs[:max_runs]]

    eval_rows = []
    if eval_result is not None:
        for r in eval_result.rows:
            eval_rows.append({
                "method": r.method, "agent_acc": round(r.agent_acc, 3),
                "step_acc": round(r.step_acc, 3),
                "overhead_ms": round(r.avg_overhead_ms, 2),
                "extra_runs": round(r.avg_extra_runs, 1),
            })

    data = json.dumps({"runs": payload, "eval": eval_rows}, ensure_ascii=False)
    return _HTML_TEMPLATE.replace("/*DATA*/", data)


_HTML_TEMPLATE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Hindsight — multi-agent failure attribution</title>
<style>
  :root{ --bg:#0d1117; --panel:#161b22; --line:#30363d; --txt:#c9d1d9; --muted:#8b949e;
         --accent:#58a6ff; --good:#3fb950; --bad:#f85149; --warn:#d29922; }
  *{box-sizing:border-box} body{margin:0;background:var(--bg);color:var(--txt);
    font:14px/1.5 -apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif}
  header{padding:16px 22px;border-bottom:1px solid var(--line);display:flex;
    align-items:baseline;gap:14px}
  header h1{font-size:18px;margin:0;letter-spacing:.3px}
  header .tag{color:var(--muted);font-size:12px}
  .wrap{display:grid;grid-template-columns:300px 1fr;min-height:calc(100vh - 58px)}
  .side{border-right:1px solid var(--line);overflow:auto;max-height:calc(100vh - 58px)}
  .side h2{font-size:11px;text-transform:uppercase;color:var(--muted);
    padding:14px 16px 6px;margin:0;letter-spacing:.6px}
  .run{padding:9px 16px;border-bottom:1px solid var(--line);cursor:pointer}
  .run:hover{background:#1b2230} .run.active{background:#1f2937;
    border-left:3px solid var(--accent);padding-left:13px}
  .run .rid{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--muted)}
  .run .ft{font-weight:600}
  .badge{display:inline-block;padding:1px 7px;border-radius:10px;font-size:11px;
    border:1px solid var(--line)}
  .b-fail{color:var(--bad);border-color:#5d2626}.b-ok{color:var(--good);border-color:#1f4023}
  .main{padding:20px 26px;overflow:auto;max-height:calc(100vh - 58px)}
  .card{background:var(--panel);border:1px solid var(--line);border-radius:10px;
    padding:16px 18px;margin-bottom:18px}
  table{border-collapse:collapse;width:100%;font-size:13px}
  th,td{padding:6px 10px;border-bottom:1px solid var(--line);text-align:right}
  th:first-child,td:first-child{text-align:left}
  th{color:var(--muted);font-weight:600}
  tr.best td{color:var(--good);font-weight:600}
  .kv{color:var(--muted)} .mono{font-family:ui-monospace,Menlo,monospace}
  .verdict{display:flex;gap:24px;flex-wrap:wrap}
  .verdict div b{display:block;color:var(--muted);font-size:11px;text-transform:uppercase}
  .timeline{display:flex;flex-direction:column;gap:8px}
  .ev{display:grid;grid-template-columns:34px 110px 1fr;gap:10px;align-items:center;
    padding:8px 10px;border:1px solid var(--line);border-radius:8px;background:#0f141b}
  .ev .s{color:var(--muted);font-family:ui-monospace,monospace;text-align:center}
  .ev .a{font-weight:600}.ev .o{color:var(--muted);font-family:ui-monospace,monospace;
    font-size:12px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
  .ev.decisive{border-color:var(--bad);background:#1a1012;box-shadow:0 0 0 1px #5d262644}
  .ev.predicted{outline:2px dashed var(--accent);outline-offset:1px}
  .pill{font-size:10px;padding:1px 6px;border-radius:8px;margin-left:6px}
  .pill-gt{background:#3d1417;color:#ffb4ab}.pill-cf{background:#0d2c52;color:#9cd0ff}
  .legend{color:var(--muted);font-size:12px;margin-top:8px}
  svg{width:100%;height:auto;background:#0f141b;border:1px solid var(--line);border-radius:8px}
  .node text{font:11px ui-monospace,monospace}
</style></head>
<body>
<header>
  <h1>Hindsight</h1>
  <span class="tag">record &middot; replay &middot; counterfactual root-cause &middot; failure attribution</span>
</header>
<div class="wrap">
  <div class="side"><h2>Runs</h2><div id="runlist"></div></div>
  <div class="main">
    <div class="card" id="evalcard"><h3 style="margin:0 0 10px">Evaluation (held-out test)</h3>
      <div id="evaltable"></div>
      <div class="legend">Agent/step accuracy by method. Counterfactual replay is the
        oracle upper bound; the learned model approaches it in a single pass with no replay.</div>
    </div>
    <div id="detail"></div>
  </div>
</div>
<script>
const DATA = /*DATA*/;
const el = (h)=>{const t=document.createElement('template');t.innerHTML=h.trim();return t.content.firstChild;};
function renderEval(){
  const rows=DATA.eval; if(!rows||!rows.length){document.getElementById('evalcard').style.display='none';return;}
  const best=Math.max(...rows.map(r=>r.agent_acc));
  let h='<table><tr><th>Method</th><th>Agent acc</th><th>Step acc</th><th>Overhead (ms)</th><th>Extra runs</th></tr>';
  rows.slice().reverse().forEach(r=>{h+=`<tr class="${r.agent_acc===best?'best':''}"><td class="mono">${r.method}</td>`+
    `<td>${r.agent_acc.toFixed(3)}</td><td>${r.step_acc.toFixed(3)}</td>`+
    `<td>${r.overhead_ms.toFixed(2)}</td><td>${r.extra_runs.toFixed(1)}</td></tr>`;});
  document.getElementById('evaltable').innerHTML=h+'</table>';
}
function graphSVG(run){
  const evs=run.events, n=evs.length, rowH=34, padY=18, w=620, x0=60;
  const H=padY*2+(n-1)*rowH;
  const cy=i=>padY+i*rowH;
  let edges='';
  run.edges.forEach(([a,b])=>{
    const y1=cy(a),y2=cy(b);
    edges+=`<path d="M ${x0} ${y1} C ${x0-40} ${(y1+y2)/2}, ${x0-40} ${(y1+y2)/2}, ${x0} ${y2}" fill="none" stroke="#30363d" stroke-width="1.5" marker-end="url(#arr)"/>`;
  });
  let nodes='';
  evs.forEach((e,i)=>{
    const c=e.decisive?'#f85149':(e.predicted?'#58a6ff':'#3fb950');
    nodes+=`<g class="node"><circle cx="${x0}" cy="${cy(i)}" r="6" fill="${c}"/>`+
      `<text x="${x0+14}" y="${cy(i)+4}" fill="#c9d1d9">${e.step}. ${e.agent} · ${e.role}</text></g>`;
  });
  return `<svg viewBox="0 0 ${w} ${H}"><defs><marker id="arr" markerWidth="8" markerHeight="8" refX="7" refY="3" orient="auto"><path d="M0,0 L7,3 L0,6 Z" fill="#30363d"/></marker></defs>${edges}${nodes}</svg>`;
}
function renderDetail(run){
  const ok=run.cf_correct;
  let h=`<div class="card"><div class="verdict">
     <div><b>Task</b>${run.task}</div></div>
     <div class="verdict" style="margin-top:12px">
       <div><b>Outcome</b><span class="badge b-fail">${run.outcome}</span></div>
       <div><b>Fault type</b><span class="mono">${run.fault_type||'-'}</span></div>
       <div><b>Final</b><span class="mono">${run.final}</span></div>
       <div><b>Expected</b><span class="mono">${run.expected}</span></div>
     </div></div>`;
  h+=`<div class="card"><h3 style="margin:0 0 10px">Attribution</h3><div class="verdict">
     <div><b>Ground truth</b>${run.culprit_agent} <span class="mono">@ step ${run.decisive_step}</span></div>
     <div><b>Counterfactual</b>${run.cf_agent} <span class="mono">@ step ${run.cf_step}</span>
        <span class="badge ${ok?'b-ok':'b-fail'}">${ok?'correct':'miss'}</span></div>
     <div><b>Search cost</b>${run.cf_extra_runs} counterfactual replays</div>
     </div></div>`;
  h+=`<div class="card"><h3 style="margin:0 0 10px">Execution graph</h3>${graphSVG(run)}
      <div class="legend"><span style="color:#f85149">●</span> decisive step &nbsp;
      <span style="color:#58a6ff">●</span> predicted &nbsp;
      <span style="color:#3fb950">●</span> other</div></div>`;
  h+=`<div class="card"><h3 style="margin:0 0 10px">Trace timeline</h3><div class="timeline">`;
  run.events.forEach(e=>{
    const cls=(e.decisive?'decisive ':'')+(e.predicted?'predicted':'');
    const pills=(e.decisive?'<span class="pill pill-gt">ground truth</span>':'')+
                (e.predicted?'<span class="pill pill-cf">predicted</span>':'');
    h+=`<div class="ev ${cls}"><div class="s">${e.step}</div>
        <div class="a">${e.agent}${pills}<div class="kv" style="font-weight:400;font-size:11px">${e.role}</div></div>
        <div class="o" title="${(e.output||'').replace(/"/g,'&quot;')}">${e.output||''}</div></div>`;
  });
  h+='</div></div>';
  document.getElementById('detail').innerHTML=h;
}
function renderList(){
  const list=document.getElementById('runlist');
  DATA.runs.forEach((r,i)=>{
    const d=el(`<div class="run" data-i="${i}"><div class="ft">${r.fault_type||'run'} <span class="badge b-fail">fail</span></div><div class="rid">${r.run_id}</div></div>`);
    d.onclick=()=>{document.querySelectorAll('.run').forEach(x=>x.classList.remove('active'));d.classList.add('active');renderDetail(r);};
    list.appendChild(d);
  });
}
renderEval();renderList();
if(DATA.runs.length){document.querySelector('.run').classList.add('active');renderDetail(DATA.runs[0]);}
</script>
</body></html>"""
