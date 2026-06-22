"""OpenTelemetry-style import/export — the framework-agnostic ingestion path.

Hindsight's recorder is OTel-inspired, so any agent already emitting OTel spans can be
debugged here without a bespoke adapter: export a recorded :class:`Run` to OTLP-style
JSON spans, or import spans (from LangSmith/Arize/Phoenix/OTel collectors, etc.) into a
``Run`` that the attribution / replay-attribution / viewer stack consumes.

This is a pragmatic JSON mapping (one trace per run; one span per event) — not a protobuf
client — so it has zero extra dependencies and round-trips losslessly for our schema.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from .schema import Event, EventType, Run


def _attr(d: Dict[str, Any]) -> List[Dict[str, Any]]:
    out = []
    for k, v in d.items():
        if isinstance(v, bool):
            out.append({"key": k, "value": {"boolValue": v}})
        elif isinstance(v, (int, float)):
            out.append({"key": k, "value": {"doubleValue": float(v)}})
        else:
            out.append({"key": k, "value": {"stringValue": v if isinstance(v, str)
                                            else json.dumps(v, default=str)}})
    return out


def _attr_get(attrs: List[Dict[str, Any]], key: str, default=None):
    for a in attrs or []:
        if a.get("key") == key:
            val = a.get("value", {})
            return val.get("stringValue", val.get("doubleValue", val.get("boolValue", default)))
    return default


def run_to_otel(run: Run) -> Dict[str, Any]:
    """Export a Run to an OTLP-style spans document (one span per event)."""
    spans = []
    for ev in run.ordered():
        spans.append({
            "traceId": run.run_id,
            "spanId": ev.id,
            "parentSpanId": ev.parent_id or "",
            "name": f"{ev.agent}.{ev.name}",
            "kind": ev.type.value,
            "startTimeUnixNano": int((ev.start_ts or 0) * 1e9),
            "endTimeUnixNano": int((ev.end_ts or 0) * 1e9),
            "attributes": _attr({
                "hindsight.agent": ev.agent,
                "hindsight.role": ev.name,
                "hindsight.event_type": ev.type.value,
                "hindsight.call_id": ev.metadata.get("call_id", "")
                or ((ev.inputs or {}).get("tags", {}) or {}).get("call_id", ""),
                # JSON-encode structured fields so types (number/list/dict/str) round-trip
                "hindsight.output": json.dumps(ev.output, default=str),
                "hindsight.inputs": json.dumps(ev.inputs, default=str),
                "hindsight.consumes": json.dumps(ev.consumes),
                "hindsight.step_index": ev.step_index,
            }),
        })
    return {"resourceSpans": [{
        "resource": {"attributes": _attr({"service.name": "hindsight",
                                          "hindsight.task": run.task,
                                          "hindsight.outcome": run.outcome.value,
                                          "hindsight.app": run.metadata.get("app", ""),
                                          "hindsight.final_output": run.final_output,
                                          "hindsight.expected_output": run.expected_output,
                                          "hindsight.params": run.metadata.get("params", {})})},
        "scopeSpans": [{"scope": {"name": "hindsight"}, "spans": spans}]}]}


def otel_to_run(doc: Dict[str, Any]) -> Run:
    """Import an OTLP-style spans document into a Run (inverse of run_to_otel)."""
    rs = doc["resourceSpans"][0]
    res = rs.get("resource", {}).get("attributes", [])
    spans = rs["scopeSpans"][0]["spans"]
    trace_id = spans[0]["traceId"] if spans else "imported"
    run = Run.create(task=_attr_get(res, "hindsight.task", ""), run_id=trace_id)
    from .schema import Outcome
    try:
        run.outcome = Outcome(_attr_get(res, "hindsight.outcome", "unknown"))
    except ValueError:
        run.outcome = Outcome.UNKNOWN
    for key in ("final_output", "expected_output", "params"):
        raw = _attr_get(res, f"hindsight.{key}")
        if raw:
            try:
                setattr(run, key, json.loads(raw)) if key != "params" else \
                    run.metadata.__setitem__("params", json.loads(raw))
            except (json.JSONDecodeError, TypeError):
                pass
    run.metadata["app"] = _attr_get(res, "hindsight.app", "") or None
    for sp in sorted(spans, key=lambda s: int(_attr_get(s["attributes"], "hindsight.step_index", 0))):
        a = sp["attributes"]
        out_raw = _attr_get(a, "hindsight.output")
        inp_raw = _attr_get(a, "hindsight.inputs")
        cons_raw = _attr_get(a, "hindsight.consumes")
        try:
            etype = EventType(_attr_get(a, "hindsight.event_type", "agent_step"))
        except ValueError:
            etype = EventType.AGENT_STEP
        ev = Event(
            id=sp["spanId"], run_id=trace_id,
            step_index=int(_attr_get(a, "hindsight.step_index", 0)),
            type=etype, agent=_attr_get(a, "hindsight.agent", "system"),
            name=_attr_get(a, "hindsight.role", ""),
            inputs=json.loads(inp_raw) if inp_raw else {},
            output=json.loads(out_raw) if out_raw not in (None, "") else None,
            parent_id=sp.get("parentSpanId") or None,
            consumes=json.loads(cons_raw) if cons_raw else [],
        )
        cid = _attr_get(a, "hindsight.call_id")
        if cid:
            ev.metadata["call_id"] = cid
        run.add_event(ev)
    return run
