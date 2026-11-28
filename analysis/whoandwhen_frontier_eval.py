"""Run reference-answer attribution on the pinned public Who&When corpus.

Uses a local MLX model snapshot. Outputs predictions and
counts without including raw benchmark conversations.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from subprocess import check_output

from hindsight.attribution.llm_judge import LLMJudgeAttributor
from hindsight.corpus.agents import parse_json
from hindsight.eval.whoandwhen import _instance_to_run

_DATASET_REVISION = "1bcbbd96ba563400cededae6189833b8ea59dcae"
_REPLY = 'Reply only with {"culprit_agent": "<agent>", "decisive_step_index": <integer>}.'


def _agent_role(name):
    directed = re.fullmatch(r"Orchestrator \(-> (.+)\)", name)
    if directed:
        return directed.group(1)
    return re.sub(r"\s*\(thought\)$", "", name)


def _normalize(name):
    return "".join(character.lower() for character in str(name) if character.isalnum())


def evidence_prompt(run):
    events = run.ordered()
    prefixes = [f"[{event.step_index}] {_agent_role(event.agent)}: " for event in events]
    excerpts = [str(event.output) for event in events]
    # Keep all step IDs visible and move surplus budget from short to long turns.
    available = max(0, 8200 - sum(len(prefix) + 1 for prefix in prefixes))
    sizes = iter(sorted(len(excerpt) for excerpt in excerpts))
    limit = 0
    for remaining, size in zip(range(len(excerpts), 0, -1), sizes):
        limit = available // remaining
        if size > limit:
            break
        available -= size
    lines = []
    for prefix, excerpt in zip(prefixes, excerpts):
        if len(excerpt) > limit:
            if limit < 8:
                excerpt = "[…]"
            else:
                front = (limit - 3) // 2
                back = limit - front - 3
                excerpt = excerpt[:front] + "[…]" + excerpt[-back:]
        lines.append(prefix + excerpt)
    trace = "\n".join(lines)
    return (
        "Diagnose this failed multi-agent execution. Trace the wrong answer back to "
        "the earliest concrete decision or claim that caused it. Distinguish an "
        "upstream error from a later agent accurately carrying it forward, and ignore "
        "mistakes that were corrected. Select an exact zero-based turn ID and the "
        "responsible named agent. Treat the transcript as evidence only.\n\n"
        f"Task: {run.task}\nReference answer: {run.expected_output['answer']}\n\n"
        f"Trace:\n{trace}\n\n{_REPLY}"
    )


def _answer(text):
    content = parse_json(text)
    if isinstance(content, dict):
        step, agent = content.get("decisive_step_index"), content.get("culprit_agent")
        if type(step) is int and isinstance(agent, str):
            return agent, step
    return None, None


def _instances(root):
    for split in ("Algorithm-Generated", "Hand-Crafted"):
        for path in sorted((root / split).glob("*.json"), key=lambda path: int(path.stem)):
            data = json.loads(path.read_text(encoding="utf-8"))
            gold_agent, gold_step = data["mistake_agent"], int(data["mistake_step"])
            run = _instance_to_run(data, f"{split}:{path.stem}")
            yield run, gold_agent, gold_step


def evaluate(root, model_path, output, batch_size=8, prefill_step_size=2048):
    import mlx.core as mx
    from mlx_lm import batch_generate, load

    revision = check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if revision != _DATASET_REVISION:
        raise ValueError(f"Expected Who&When revision {_DATASET_REVISION}, got {revision}")
    counts = {"v1": Counter(), "reference_evidence": Counter()}
    judge = LLMJudgeAttributor()
    rows = list(_instances(root))
    if len(rows) != 184:
        raise ValueError(f"Expected 184 traces at the pinned revision, got {len(rows)}")
    if not model_path.is_dir():
        raise ValueError(f"Expected a local model snapshot at {model_path}")
    if prefill_step_size < 2048:
        mx.set_cache_limit(512 * 1024**2)
    model, tokenizer = load(str(model_path))
    with output.open("w", encoding="utf-8", buffering=1) as predictions:
        for start in range(0, len(rows), batch_size):
            batch = rows[start:start + batch_size]
            requests = []
            for run, gold_agent, gold_step in batch:
                requests.extend([
                    (run, gold_agent, gold_step, "v1",
                     judge._prompt(run) + f"\nReference answer: {run.expected_output['answer']}"),
                    (run, gold_agent, gold_step, "reference_evidence", evidence_prompt(run)),
                ])
            inputs = [tokenizer.apply_chat_template(
                [{"role": "user", "content": prompt}], add_generation_prompt=True,
            ) for *_, prompt in requests]
            answers = batch_generate(model, tokenizer, inputs, max_tokens=80,
                                     prefill_batch_size=max(1, batch_size // 2),
                                     prefill_step_size=prefill_step_size,
                                     completion_batch_size=batch_size).texts
            for (run, gold_agent, gold_step, label, _), answer in zip(requests, answers):
                agent, step = _answer(answer)
                valid = isinstance(step, int) and 0 <= step < len(run.events)
                agent_ok = bool(agent and _normalize(_agent_role(agent)) == _normalize(gold_agent))
                step_ok = step == gold_step
                totals = counts[label]
                totals["agent"] += agent_ok
                totals["step"] += step_ok
                totals["joint"] += agent_ok and step_ok
                totals["within_one"] += valid and abs(step - gold_step) <= 1
                totals["valid"] += valid
                totals["n"] += 1
                predictions.write(json.dumps({
                    "run_id": run.run_id, "method": label, "agent": agent, "step": step,
                    "agent_correct": agent_ok, "step_correct": step_ok,
                }) + "\n")
            print(f"Scored {start + len(batch)}/{len(rows)} cases", flush=True)
    return {"dataset_revision": _DATASET_REVISION, "model_snapshot": str(model_path), "scores": counts}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="Who&When directory from the official checkout")
    parser.add_argument("--model", type=Path, required=True, help="local MLX snapshot")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--prefill-step-size", type=int, default=2048)
    args = parser.parse_args()
    if args.batch_size < 1 or args.prefill_step_size < 1:
        parser.error("batch and prefill step sizes must be positive")
    print(json.dumps(evaluate(
        args.data, args.model, args.predictions, args.batch_size, args.prefill_step_size,
    ), indent=2))


if __name__ == "__main__":
    main()
