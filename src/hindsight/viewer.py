"""Self-contained HTML trace viewer for the debugging workflow.

Renders one failing run as a single local HTML file: execution timeline, the suspected
culprit step, the evidence, the proposed patch with a before/after diff, the verified
replay result, and links to the exported JSON/Markdown report. No external assets.
"""

from __future__ import annotations

import html
import json
from typing import Any, Dict, Optional

from .schema import Run

_CSS = """
*{box-sizing:border-box} body{margin:0}
.tr{font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,sans-serif;
  color:#0f172a;background:#f1f5f9;padding:24px;line-height:1.45}
.tr h1{font-size:20px;margin:0 0 2px} .tr .sub{color:#64748b;font-size:13px;margin-bottom:16px}
.tr .grid{display:flex;gap:16px;align-items:flex-start;flex-wrap:wrap}
.tr .col{flex:1 1 380px;min-width:320px}
.tr .card{background:#fff;border:1px solid #e2e8f0;border-radius:12px;padding:14px 16px;
  margin-bottom:14px;box-shadow:0 1px 2px rgba(0,0,0,.04)}
.tr .card h2{font-size:13px;text-transform:uppercase;letter-spacing:.04em;color:#475569;margin:0 0 10px}
.tr .badge{display:inline-block;padding:2px 9px;border-radius:999px;font-size:12px;font-weight:600}
.tr .ok{background:#dcfce7;color:#166534} .tr .bad{background:#fee2e2;color:#991b1b}
.tr .info{background:#e0f2fe;color:#075985}
.tr .step{display:flex;gap:10px;padding:8px 10px;border-radius:9px;border:1px solid #eef2f7;margin-bottom:6px;
  background:#fff;font-size:13px}
.tr .step.culprit{border-color:#ef4444;background:#fef2f2;box-shadow:0 0 0 1px #fecaca inset}
.tr .step .n{color:#94a3b8;font-variant-numeric:tabular-nums;min-width:22px}
.tr .step .ag{font-weight:600;min-width:88px} .tr .step .role{color:#64748b;min-width:72px}
.tr .step .out{font-family:ui-monospace,SFMono-Regular,Menlo,monospace;color:#0f172a;
  white-space:pre-wrap;word-break:break-word}
.tr code,.tr .mono{font-family:ui-monospace,SFMono-Regular,Menlo,monospace}
.tr .diff{display:flex;gap:10px}.tr .diff>div{flex:1;padding:10px;border-radius:9px;font-size:13px}
.tr .before{background:#fef2f2;border:1px solid #fecaca}.tr .after{background:#ecfdf5;border:1px solid #a7f3d0}
.tr .kv{font-size:13px;margin:4px 0}.tr .kv b{color:#475569}
.tr .why{background:#fff7ed;border:1px solid #fed7aa;border-radius:9px;padding:10px;font-size:13px}
.tr .foot{color:#94a3b8;font-size:12px;margin-top:8px}
"""


def _short(x: Any, n: int = 140) -> str:
    s = x if isinstance(x, str) else json.dumps(x, default=str)
    s = str(s)
    return s if len(s) <= n else s[:n] + "…"


def build_trace_viewer(
    run: Run,
    diagnosis: Dict[str, Any],
    *,
    determinism: Optional[float] = None,
    replay: Optional[Dict[str, Any]] = None,
    repair: Optional[Dict[str, Any]] = None,
) -> str:
    e = html.escape
    culprit_id = diagnosis.get("decisive_event_id")
    oc = run.outcome.value
    outcome_style = "ok" if oc == "success" else "bad" if run.failed else "info"
    oc_badge = f'<span class="badge {outcome_style}">{e(oc)}</span>'
    if replay is not None:
        if replay.get("error"):
            replay_label = "Replay unavailable"
        else:
            replay_label = "Trace reproduced" if replay["deterministic"] else "Replay diverged"
    elif determinism is not None:
        replay_label = f"Replay agreement {determinism:.3f}"
    else:
        replay_label = "Replay unchecked"
    flips = diagnosis.get("fix_flips_outcome")
    if repair is not None and repair["verified"]:
        count = len(repair["attempts"])
        unit = "patch attempt" if count == 1 else "patch attempts"
        fix_badge = f'<span class="badge ok">Repair verified in {count} {unit}</span>'
    elif flips:
        fix_badge = '<span class="badge ok">Fix verified</span>'
    elif diagnosis.get("suggested_fix") is not None:
        fix_badge = '<span class="badge info">Fix proposed</span>'
    else:
        fix_badge = '<span class="badge info">No patch proposed</span>'
    repair_steps = ""
    if repair is not None and repair["attempts"]:
        items = "".join(
            f'<li><code>{e(item["call_id"])}</code> → '
            f'<code>{e(_short(item["replacement"]))}</code> ({e(item["outcome"])})</li>'
            for item in repair["attempts"]
        )
        repair_steps = f'<ol class="kv">{items}</ol>'

    steps = []
    for ev in run.ordered():
        cls = "step culprit" if ev.id == culprit_id else "step"
        steps.append(
            f'<div class="{cls}"><span class="n">{ev.step_index}</span>'
            f'<span class="ag">{e(ev.agent)}</span><span class="role">{e(ev.name)}</span>'
            f'<span class="out">{e(_short(ev.output))}</span></div>')

    diff = ""
    if diagnosis.get("suggested_fix") is not None:
        diff = (f'<div class="diff"><div class="before"><b>observed (buggy)</b><br>'
                f'<span class="mono">{e(_short(diagnosis.get("observed_output")))}</span></div>'
                f'<div class="after"><b>suggested fix</b><br>'
                f'<span class="mono">{e(_short(diagnosis.get("suggested_fix")))}</span></div></div>')

    body = f"""<div class="tr">
  <h1>Hindsight — failure debugger</h1>
  <div class="sub">run <code>{e(run.run_id)}</code> · {oc_badge}
    · <span class="badge info">{e(replay_label)}</span></div>
  <div class="card"><div class="kv"><b>Task:</b> {e(run.task)}</div>
    <div class="kv"><b>Final:</b> <span class="mono">{e(_short(run.final_output))}</span>
    &nbsp; <b>Expected:</b> <span class="mono">{e(_short(run.expected_output))}</span></div></div>
  <div class="grid">
    <div class="col"><div class="card"><h2>Execution timeline</h2>{''.join(steps)}</div></div>
    <div class="col">
      <div class="card"><h2>Root cause (non-oracle)</h2>
        <div class="kv"><b>Culprit:</b> <code>{e(str(diagnosis.get('culprit_agent')))}</code>
          @ step {e(str(diagnosis.get('decisive_step_index')))}</div>
        <div class="why">{e(str(diagnosis.get('reason') or 'n/a'))}</div></div>
      <div class="card"><h2>Proposed patch & verification</h2>{diff}
        <div style="margin-top:10px">{fix_badge}</div>{repair_steps}</div>
    </div>
  </div>
  <div class="foot">Exported alongside <code>{e(run.run_id)}.report.json</code> /
    <code>.report.md</code> · generated by hindsight.viewer</div>
</div>"""
    return f"<!doctype html><html><head><meta charset='utf-8'><title>Hindsight {e(run.run_id)}</title>" \
           f"<style>{_CSS}</style></head><body>{body}</body></html>"


def write_viewer(
    run: Run,
    diagnosis: Dict[str, Any],
    out_path: str,
    determinism: Optional[float] = None,
    *,
    replay: Optional[Dict[str, Any]] = None,
    repair: Optional[Dict[str, Any]] = None,
) -> str:
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(build_trace_viewer(run, diagnosis, determinism=determinism,
                                   replay=replay, repair=repair))
    return out_path
