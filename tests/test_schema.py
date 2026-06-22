from hindsight.schema import Event, EventType, GroundTruth, Outcome, Run


def test_run_roundtrip():
    run = Run.create(task="t")
    run.add_event(Event(id="e1", run_id=run.run_id, step_index=0,
                         type=EventType.LLM_CALL, agent="planner", output="hi"))
    run.outcome = Outcome.FAILURE
    run.ground_truth = GroundTruth(culprit_agent="planner", decisive_event_id="e1",
                                   decisive_step_index=0, fault_type="x")
    d = run.to_dict()
    run2 = Run.from_dict(d)
    assert run2.run_id == run.run_id
    assert run2.outcome == Outcome.FAILURE
    assert run2.events[0].type == EventType.LLM_CALL
    assert run2.ground_truth.culprit_agent == "planner"


def test_jsonl_roundtrip(tmp_path):
    from hindsight.schema import dump_runs, load_runs

    run = Run.create(task="t")
    run.add_event(Event(id="e1", run_id=run.run_id, step_index=0, type=EventType.TOOL_CALL))
    p = tmp_path / "r.jsonl"
    dump_runs([run], str(p))
    loaded = load_runs(str(p))
    assert len(loaded) == 1 and loaded[0].events[0].id == "e1"
