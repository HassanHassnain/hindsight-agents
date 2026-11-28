"""OpenTelemetry-style import/export — the framework-agnostic ingestion path.

Hindsight's recorder is OTel-inspired, so any agent already emitting OTel spans can be
debugged here without a bespoke adapter: export a recorded :class:`Run` to OTLP-style
JSON spans, or import spans (from LangSmith/Arize/Phoenix/OTel collectors, etc.) into a
``Run`` that the attribution / replay-attribution / viewer stack consumes.

The JSON mapping uses one trace per run and one span per event. Hindsight exports
the fields needed to compare a trace and replay recorded model requests.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List

from .replay.boundary import TOOL_CAPTURE
from .schema import Event, EventType, Outcome, Run

_MODEL_FIELDS = ("request_key", "model", "finish_reason", "prompt_tokens", "completion_tokens")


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


def _json_attr(attrs: List[Dict[str, Any]], key: str, default=None):
    value = _attr_get(attrs, f"hindsight.{key}", default)
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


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
                "hindsight.error": json.dumps(ev.error),
                "hindsight.cache_key": json.dumps(ev.cache_key),
                "hindsight.model_response": json.dumps({
                    field: ev.metadata[field] for field in _MODEL_FIELDS if field in ev.metadata
                }),
                **({"hindsight.tool_replay": json.dumps(ev.metadata[TOOL_CAPTURE])}
                   if TOOL_CAPTURE in ev.metadata else {}),
                "hindsight.step_index": ev.step_index,
            }),
        })
    resource_attributes = {
        "service.name": "hindsight",
        "hindsight.task": run.task,
        "hindsight.outcome": run.outcome.value,
        "hindsight.app": run.metadata.get("app", ""),
        "hindsight.final_output": json.dumps(run.final_output, default=str),
        "hindsight.expected_output": json.dumps(run.expected_output, default=str),
        "hindsight.params": run.metadata.get("params", {}),
        "hindsight.seed": json.dumps(run.metadata.get("seed", 0)),
        "hindsight.fault_spec": run.metadata.get("fault_spec"),
    }
    return {"resourceSpans": [{
        "resource": {"attributes": _attr(resource_attributes)},
        "scopeSpans": [{"scope": {"name": "hindsight"}, "spans": spans}]}]}


def otel_to_run(doc: Dict[str, Any]) -> Run:
    """Import an OTLP-style spans document into a Run (inverse of run_to_otel)."""
    rs = doc["resourceSpans"][0]
    res = rs.get("resource", {}).get("attributes", [])
    spans = rs["scopeSpans"][0]["spans"]
    trace_id = spans[0]["traceId"] if spans else "imported"
    run = Run.create(task=_attr_get(res, "hindsight.task", ""), run_id=trace_id)
    try:
        run.outcome = Outcome(_attr_get(res, "hindsight.outcome", "unknown"))
    except ValueError:
        run.outcome = Outcome.UNKNOWN
    run.metadata["app"] = _attr_get(res, "hindsight.app", "") or None
    run.final_output = _json_attr(res, "final_output")
    run.expected_output = _json_attr(res, "expected_output")
    run.metadata["params"] = _json_attr(res, "params", {})
    run.metadata["seed"] = _json_attr(res, "seed", 0)
    run.metadata["fault_spec"] = _json_attr(res, "fault_spec")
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
            error=_json_attr(a, "error"),
            cache_key=_json_attr(a, "cache_key"),
            metadata=_json_attr(a, "model_response", {}),
        )
        cid = _attr_get(a, "hindsight.call_id")
        if cid:
            ev.metadata["call_id"] = cid
        tool_capture = _json_attr(a, "tool_replay")
        if tool_capture is not None:
            ev.metadata[TOOL_CAPTURE] = tool_capture
        run.add_event(ev)
    return run
