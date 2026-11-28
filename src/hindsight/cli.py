"""``hindsight`` command-line interface.

    hindsight demo                 # record -> replay -> attribute one seeded bug
    hindsight corpus --n 300       # generate the labeled seeded-bug corpus
    hindsight eval --n 300         # compare all attributors -> results table
    hindsight replay --run R.jsonl # replay a recorded run, report determinism
    hindsight attribute --run R.jsonl --method counterfactual
    hindsight dashboard --n 60     # build the self-contained HTML dashboard

Everything runs offline with zero API cost by default.
"""

from __future__ import annotations

import argparse
import json
import os
from importlib import import_module
from typing import List

from .corpus import generate
from .schema import dump_runs, load_runs


def _eval_lineup():
    """The standard, reproducible evaluation line-up (incl. the ablation)."""
    from .attribution import (
        ConsistencyAttributor,
        CounterfactualAttributor,
        HeuristicAttributor,
        LearnedAttributor,
        LLMJudgeAttributor,
    )

    return [
        HeuristicAttributor("random"),
        HeuristicAttributor("last"),
        HeuristicAttributor("first"),
        LLMJudgeAttributor(strategy="all_at_once"),
        LearnedAttributor(model="gbm", feature_set="structural"),  # ablation
        LearnedAttributor(model="logreg", feature_set="all"),
        LearnedAttributor(model="gbm", feature_set="all"),
        ConsistencyAttributor(strict=True),   # non-oracle, training-free
        ConsistencyAttributor(),              # + source-outlier heuristic
        CounterfactualAttributor(),           # oracle upper bound
    ]


def _load_or_generate(args) -> list:
    if getattr(args, "corpus", None):
        try:
            runs = load_runs(args.corpus)
        except OSError as error:
            raise SystemExit(f"Could not read corpus {args.corpus!r}. {error}") from error
        if not runs:
            raise SystemExit(f"No recorded runs in corpus {args.corpus!r}")
        return runs
    return generate(getattr(args, "n", 300), seed=getattr(args, "seed", 0))


def cmd_demo(args) -> None:
    from .attribution import ConsistencyAttributor, CounterfactualAttributor
    from .replay import replay

    runs = generate(max(args.n, 6), seed=args.seed)
    cand = [r for r in runs if r.ground_truth]
    # Prefer a case where the non-oracle method can suggest AND verify a fix (most
    # illustrative); fall back to any labeled failure.
    diag = ConsistencyAttributor()
    run = next((r for r in cand if diag.diagnose(r).get("suggested_fix") is not None), cand[0])
    print(f"Recorded run {run.run_id}: outcome={run.outcome.value}")
    print(f"  task: {run.task}")
    print(f"  final={run.final_output}  expected={run.expected_output}")

    rr = replay(run)
    print(f"\nReplay reproduced={rr.is_deterministic} model_agreement={rr.determinism:.3f} "
          f"hits={rr.hits} misses={rr.misses}")

    gt = run.ground_truth
    cf = CounterfactualAttributor().attribute(run)
    ok = "OK" if cf.predicted_agent == gt.culprit_agent else "MISS"
    print(f"\nCounterfactual root-cause (oracle) [{ok}]:")
    print(f"  predicted culprit={cf.predicted_agent} step={cf.predicted_step_index} "
          f"(searched {cf.extra_runs} counterfactual replays)")

    # The practical, non-oracle workflow: localize + suggest a fix + verify it.
    from .report import failure_report
    rep = failure_report(run)
    rc = rep["root_cause"]
    ok2 = "OK" if rc["culprit_agent"] == gt.culprit_agent else "MISS"
    print(f"\nNon-oracle root-cause (consistency, no oracle/training) [{ok2}]:")
    print(f"  culprit={rc['culprit_agent']} step={rc['decisive_step_index']}  why: {rc['reason']}")
    print(f"  suggested fix: {rc['suggested_fix']}")
    print(f"  fix verified by counterfactual replay -> outcome flips: {rc['fix_flips_outcome']}")
    print(f"\n  ground truth: culprit={gt.culprit_agent} step={gt.decisive_step_index} "
          f"fault={gt.fault_type}")

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        path = os.path.join(args.out, f"{run.run_id}.jsonl")
        dump_runs([run], path)
        from .report import write_report_files
        paths = write_report_files(rep, args.out)
        print(f"\nSaved run -> {path}")
        print(f"Saved failure report -> {paths['markdown']}, {paths['json']}")


def cmd_corpus(args) -> None:
    runs = generate(args.n, seed=args.seed)
    n = dump_runs(runs, args.out)
    print(f"Generated {n} labeled failing runs -> {args.out}")
    from collections import Counter
    print("fault types:", dict(Counter(r.ground_truth.fault_type for r in runs)))


def cmd_eval(args) -> None:
    from .eval import evaluate

    runs = _load_or_generate(args)
    res = evaluate(runs, attributors=_eval_lineup(), train_frac=args.train_frac,
                   seed=args.seed, breakdown_methods=["counterfactual", "learned_gbm"])
    print(f"corpus={len(runs)}  train={res.train_size}  test={res.test_size}\n")
    print(res.to_table())

    if args.out:
        os.makedirs(args.out, exist_ok=True)
        with open(os.path.join(args.out, "results.json"), "w") as f:
            json.dump(res.to_dict(), f, indent=2)
        with open(os.path.join(args.out, "results.md"), "w") as f:
            f.write("# Hindsight evaluation\n\n")
            f.write(f"Corpus: {len(runs)} labeled failures "
                    f"(train={res.train_size}, test={res.test_size}, seed={args.seed}).\n\n")
            f.write(res.to_markdown() + "\n")
        print(f"\nWrote results -> {args.out}/results.json, results.md")


def cmd_replay(args) -> int:
    from .replay import replay_check

    runner = None
    if args.runner:
        module, _, name = args.runner.partition(":")
        if not module or not name:
            raise SystemExit("--runner must be an importable module:function")
        try:
            runner = getattr(import_module(module), name)
        except (ImportError, AttributeError) as error:
            raise SystemExit(f"Could not load replay runner {args.runner!r}. {error}") from error
        if not callable(runner):
            raise SystemExit(f"Replay runner {args.runner!r} must be callable")

    results = []
    for path in args.run:
        try:
            runs = load_runs(path)
        except (OSError, ValueError, KeyError, TypeError) as error:
            raise SystemExit(f"Could not read traces from {path!r}. {error}") from error
        if not runs:
            raise SystemExit(f"No recorded runs in {path!r}")
        results.extend({"path": path, "run_id": run.run_id,
                        **replay_check(run, runner=runner, recorded_tools=args.recorded_tools)}
                       for run in runs)

    if args.json:
        print(json.dumps(results, indent=2, ensure_ascii=False))
    else:
        for result in results:
            prefix = result["run_id"]
            if result.get("error"):
                print(f"{prefix} replay error: {result['error']}")
                continue
            tool_hits = result["recorded_tool_hits"]
            tool_evidence = f" recorded_tool_hits={tool_hits}" if tool_hits is not None else ""
            print(f"{prefix} determinism={result['determinism']:.3f} "
                  f"hits={result['cache_hits']} misses={result['cache_misses']} "
                  f"outcome_match={result['outcome_match']} "
                  f"final_output_match={result['final_output_match']} "
                  f"expected_output_match={result['expected_output_match']} "
                  f"deterministic={result['deterministic']}{tool_evidence}")
            for difference in result["event_differences"][:10]:
                fields = ", ".join(difference["fields"])
                print(f"  step {difference['recorded_step']} → {difference['replayed_step']}: "
                      f"{fields}")
            if len(result["event_differences"]) > 10:
                print(f"  {len(result['event_differences']) - 10} more differences (see --json)")
    return int(args.check and any(not result["deterministic"] for result in results))


def cmd_attribute(args) -> None:
    from .attribution import get_attributor

    run = load_runs(args.run)[0]
    attr = get_attributor(args.method)
    a = attr.attribute(run)
    print(json.dumps({
        "method": a.method,
        "predicted_agent": a.predicted_agent,
        "predicted_step_index": a.predicted_step_index,
        "extra_runs": a.extra_runs,
        "ground_truth": run.ground_truth.to_dict() if run.ground_truth else None,
    }, indent=2))


def cmd_report(args) -> None:
    from .report import failure_report, render_markdown, write_report_files

    run = load_runs(args.run)[0]
    report = failure_report(run)
    print(render_markdown(report))
    if args.out:
        paths = write_report_files(report, args.out)
        print(f"\nWrote report -> {paths['markdown']}, {paths['json']}")


def cmd_view(args) -> None:
    from .report import failure_report
    from .viewer import write_viewer

    run = load_runs(args.run)[0]
    report = failure_report(run)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    path = write_viewer(run, report["root_cause"], args.out, replay=report["replay"],
                        repair=report.get("repair"))
    print(f"Wrote trace viewer -> {path}")


def cmd_applicable(args) -> None:
    from .applicability import applicability, render_markdown
    run = load_runs(args.run)[0]
    rep = applicability(run)
    if args.json:
        print(json.dumps(rep, indent=2, default=str))
    else:
        print(render_markdown(rep))


def cmd_patch(args) -> None:
    """Human-in-the-loop: manually patch one step's output and replay (mode E)."""
    from .corpus.agents import get_call_id, has_applied_patch, rerun_app

    run = load_runs(args.run)[0]
    if not any(get_call_id(event) == args.step for event in run.events):
        raise SystemExit(f"No call with ID {args.step!r} in run {run.run_id!r}")
    value = json.loads(args.value)
    patched = rerun_app(run, overrides={args.step: value})
    applied = has_applied_patch(patched, args.step, value)
    print(f"original outcome: {run.outcome.value}  (final={run.final_output})")
    print(f"patched  outcome: {patched.outcome.value}  (final={patched.final_output})")
    fixed = run.failed and patched.outcome.value == "success" and applied
    print(f"override {args.step} = {value}  applied={applied}  verified_fix={fixed}")


def cmd_dashboard(args) -> None:
    from .dashboard import build_dashboard
    from .eval import evaluate

    runs = _load_or_generate(args)
    res = evaluate(runs, attributors=_eval_lineup(), train_frac=args.train_frac, seed=args.seed)
    html = build_dashboard(runs, eval_result=res, max_runs=args.max_runs)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"Wrote dashboard -> {args.out}  ({len(runs)} runs)")


def cmd_train(args) -> None:
    print("GNN / LM-tracer training runs on GPU. See docs/ROADMAP.md and configs/.")
    print("  python -m hindsight.training.train_gnn --corpus data/corpus/corpus.jsonl")


def main(argv: List[str] = None) -> None:
    p = argparse.ArgumentParser(prog="hindsight", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("demo", help="record -> replay -> attribute one seeded bug")
    sp.add_argument("--n", type=int, default=6)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default="data/runs")
    sp.set_defaults(func=cmd_demo)

    sp = sub.add_parser("corpus", help="generate the labeled seeded-bug corpus")
    sp.add_argument("--n", type=int, default=300)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--out", default="data/corpus/corpus.jsonl")
    sp.set_defaults(func=cmd_corpus)

    sp = sub.add_parser("eval", help="evaluate all attributors on the corpus")
    sp.add_argument("--corpus", default=None)
    sp.add_argument("--n", type=int, default=300)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--train-frac", dest="train_frac", type=float, default=0.6)
    sp.add_argument("--out", default="data/results")
    sp.set_defaults(func=cmd_eval)

    sp = sub.add_parser("replay", help="replay a recorded run and report determinism")
    sp.add_argument("--run", required=True, action="append", help="JSONL traces (repeatable)")
    sp.add_argument("--runner", help="trusted workflow to import as module:function")
    sp.add_argument("--recorded-tools", action="store_true",
                    help="use captured tool results and stop on the first mismatched request")
    sp.add_argument("--check", action="store_true", help="exit 1 if any run fails to reproduce")
    sp.add_argument("--json", action="store_true", help="emit per-run replay evidence as JSON")
    sp.set_defaults(func=cmd_replay)

    sp = sub.add_parser("attribute", help="attribute a single run")
    sp.add_argument("--run", required=True)
    sp.add_argument("--method", default="counterfactual")
    sp.set_defaults(func=cmd_attribute)

    sp = sub.add_parser("report", help="build a reproducible failure report (JSON + Markdown)")
    sp.add_argument("--run", required=True)
    sp.add_argument("--out", default=None, help="dir to write {run}.report.{json,md}")
    sp.set_defaults(func=cmd_report)

    sp = sub.add_parser("view", help="render a self-contained HTML trace viewer for a run")
    sp.add_argument("--run", required=True)
    sp.add_argument("--out", default="dashboard_out/trace_viewer.html")
    sp.set_defaults(func=cmd_view)

    sp = sub.add_parser("patch", help="(human-in-the-loop) patch one step and replay")
    sp.add_argument("--run", required=True)
    sp.add_argument("--step", required=True, help="call_id to override, e.g. calc:0")
    sp.add_argument("--value", required=True, help="JSON value to inject")
    sp.set_defaults(func=cmd_patch)

    sp = sub.add_parser("applicable", help="report which Hindsight modes a trace supports")
    sp.add_argument("--run", required=True)
    sp.add_argument("--json", action="store_true", help="emit JSON instead of Markdown")
    sp.set_defaults(func=cmd_applicable)

    sp = sub.add_parser("dashboard", help="build the self-contained HTML dashboard")
    sp.add_argument("--corpus", default=None)
    sp.add_argument("--n", type=int, default=60)
    sp.add_argument("--seed", type=int, default=0)
    sp.add_argument("--train-frac", dest="train_frac", type=float, default=0.6)
    sp.add_argument("--max-runs", dest="max_runs", type=int, default=40)
    sp.add_argument("--out", default="dashboard_out/index.html")
    sp.set_defaults(func=cmd_dashboard)

    sp = sub.add_parser("train", help="(GPU) train the GNN / LM tracer")
    sp.set_defaults(func=cmd_train)

    args = p.parse_args(argv)
    status = args.func(args)
    if status:
        raise SystemExit(status)


if __name__ == "__main__":
    main()
