import json
from pathlib import Path

from hindsight.eval.swebench_gold_ceiling import (
    GOLD_MODEL_NAME,
    build_gold_predictions,
    find_run_summary,
    parse_resolved_ids,
    write_jsonl,
)


def test_build_gold_predictions_uses_dataset_patch_and_reports_missing():
    ids = ["a__a-1", "b__b-2", "c__c-3"]
    records = {
        "a__a-1": {"patch": "diff --git a/f b/f\n--- a/f\n+++ b/f\n@@ -1 +1 @@\n-x\n+y\n"},
        "b__b-2": {"patch": "   "},  # whitespace-only -> treated as missing
        # c__c-3 absent entirely
    }

    predictions, missing = build_gold_predictions(ids, records)

    assert [p["instance_id"] for p in predictions] == ["a__a-1"]
    assert predictions[0]["model_name_or_path"] == GOLD_MODEL_NAME
    assert predictions[0]["model_patch"].startswith("diff --git")
    assert missing == ["b__b-2", "c__c-3"]


def test_write_jsonl_roundtrip(tmp_path):
    rows = [{"instance_id": "a__a-1", "model_name_or_path": GOLD_MODEL_NAME, "model_patch": "diff"}]
    out = Path(tmp_path) / "nested" / "predictions.jsonl"

    write_jsonl(rows, out)

    lines = out.read_text().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0]) == rows[0]


def test_parse_resolved_ids(tmp_path):
    report = Path(tmp_path) / "gold.gold_ceiling.json"
    report.write_text(json.dumps({"resolved_ids": ["a__a-1", "b__b-2"], "resolved_instances": 2}))

    assert parse_resolved_ids(report) == ["a__a-1", "b__b-2"]


def test_find_run_summary_prefers_file_with_resolved_ids(tmp_path):
    eval_cwd = Path(tmp_path)
    # A decoy json without resolved_ids must be ignored.
    (eval_cwd / "other.gold_ceiling.json").write_text(json.dumps({"foo": 1}))
    summary = eval_cwd / "model.gold_ceiling.json"
    summary.write_text(json.dumps({"resolved_ids": ["a__a-1"]}))

    found = find_run_summary(eval_cwd, "gold_ceiling")

    assert found is not None
    assert parse_resolved_ids(found) == ["a__a-1"]


def test_find_run_summary_returns_none_when_absent(tmp_path):
    assert find_run_summary(Path(tmp_path), "gold_ceiling") is None
