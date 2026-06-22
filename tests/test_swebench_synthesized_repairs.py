import json
import importlib.util
import sys
from pathlib import Path

MODULE_PATH = Path(__file__).resolve().parents[1] / "analysis" / "swebench_synthesized_repairs.py"
SPEC = importlib.util.spec_from_file_location("swebench_synthesized_repairs", MODULE_PATH)
assert SPEC and SPEC.loader
synth = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = synth
SPEC.loader.exec_module(synth)


def test_synthesized_repairs_are_valid_relative_unified_diffs():
    assert len(synth.REPAIRS) >= 5
    for repair in synth.REPAIRS:
        result = synth.validate_unified_diff(repair.patch)
        assert result["valid_unified_diff"], repair.instance_id
        assert result["relative_paths"], repair.instance_id
        assert result["files"], repair.instance_id


def test_prediction_records_use_official_swebench_shape(tmp_path):
    out = tmp_path / "predictions.jsonl"
    synth.write_predictions(synth.REPAIRS[:2], out)

    rows = [json.loads(line) for line in out.read_text().splitlines()]
    assert rows == [synth.prediction_record(repair) for repair in synth.REPAIRS[:2]]
    assert set(rows[0]) == {"instance_id", "model_name_or_path", "model_patch"}
    assert rows[0]["model_name_or_path"] == synth.MODEL_NAME
