#!/usr/bin/env bash
# 60-second tour of Hindsight — all offline, zero API cost.
set -e
cd "$(dirname "$0")"
PY=./.venv/bin/python
HS=./.venv/bin/hindsight
echo "## 1) record -> deterministic replay -> non-oracle root cause -> verified fix"
$PY examples/nonoracle_debug.py | tail -12
echo; echo "## 2) realistic case-study suite (RAG / code-repair / config / writer-critic)"
$PY examples/case_studies_demo.py | tail -8
echo; echo "## 3) real LangGraph app (record->replay->attribute->verified fix)"
$PY examples/langgraph_demo.py | grep -E 'replay reproduced|culprit:|fix WORKS'
echo; echo "## 4) non-LangGraph crew imported via OpenTelemetry"
$PY examples/otel_import_demo.py | grep -E 'culprit:|fix WORKS|wrote'
echo; echo "## 5) applicability detector (which modes does a trace support?)"
$HS applicable --run samples/sample_tool_run.jsonl | sed -n '1,18p'
echo; echo "Artifacts: samples/  |  External benchmarks: python analysis/external_eval.py"
