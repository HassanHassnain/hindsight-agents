"""Evaluate the fine-tuned LM tracer on the held-out split (GPU tier).

Loads the QLoRA adapter on top of the base model, runs greedy generation over the
held-out test runs, parses the JSON the tracer emits, and scores it with the SAME
agent-/step-level metrics as every other attributor — so the number drops straight
into the results table.

    python -m hindsight.training.eval_tracer --corpus data/corpus/corpus_5k.jsonl \
        --adapter data/results_5k/tracer --base Qwen/Qwen2.5-7B-Instruct
"""

from __future__ import annotations

import argparse
import json
import re
import time

from ..attribution.base import Attribution
from ..eval.harness import stratified_split
from ..eval.metrics import score
from ..eval.splits import fault_type_holdout
from .dataset import load_corpus, trace_to_text

_JSON_RE = re.compile(r"\{[^{}]*\}", re.S)
_AGENT_RE = re.compile(r'culprit_agent"?\s*[:=]\s*"?([a-zA-Z_]+)')
_STEP_RE = re.compile(r'decisive_step_index"?\s*[:=]\s*"?(-?\d+)')


def parse_prediction(text: str):
    """Extract (culprit_agent, decisive_step_index) from generated text; robust to noise."""
    agent, step = None, None
    m = _JSON_RE.search(text)
    if m:
        try:
            obj = json.loads(m.group(0))
            agent = obj.get("culprit_agent")
            step = obj.get("decisive_step_index")
        except Exception:
            pass
    if agent is None:
        ma = _AGENT_RE.search(text)
        agent = ma.group(1) if ma else None
    if step is None:
        ms = _STEP_RE.search(text)
        step = int(ms.group(1)) if ms else None
    try:
        step = int(step) if step is not None else None
    except (TypeError, ValueError):
        step = None
    return agent, step


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--adapter", required=True, help="LoRA adapter dir (from train_tracer)")
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--train-frac", dest="train_frac", type=float, default=0.6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-faults", default=None,
                    help="eval ONLY on these held-out fault types (generalization split)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-new", type=int, default=40)
    ap.add_argument("--limit", type=int, default=0, help="subsample the test set for speed")
    ap.add_argument("--no-4bit", action="store_true")
    args = ap.parse_args()

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    runs = load_corpus(args.corpus)
    if args.holdout_faults:
        hold = [s.strip() for s in args.holdout_faults.split(",") if s.strip()]
        _, test = fault_type_holdout(runs, hold)
        print(f"eval on HELD-OUT fault types: {hold}")
    else:
        _, test = stratified_split(runs, train_frac=args.train_frac, seed=args.seed)
    test = [r for r in test if r.ground_truth]
    if args.limit:
        test = test[: args.limit]

    tok = AutoTokenizer.from_pretrained(args.adapter)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"  # left-pad for batched generation

    load_kwargs = dict(dtype=torch.bfloat16, device_map={"": 0})
    if not args.no_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
    base = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
    model = PeftModel.from_pretrained(base, args.adapter)
    model.eval()

    attributions = []
    t0 = time.time()
    n = len(test)
    for i in range(0, n, args.batch):
        batch = test[i : i + args.batch]
        prompts = [trace_to_text(r) + "\n" for r in batch]
        enc = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        gen = out[:, enc["input_ids"].shape[1]:]
        texts = tok.batch_decode(gen, skip_special_tokens=True)
        for r, txt in zip(batch, texts):
            agent, step = parse_prediction(txt)
            attributions.append(Attribution(
                run_id=r.run_id, method="lm_tracer",
                predicted_agent=agent, predicted_step_index=step,
                overhead_s=(time.time() - t0) / max(1, len(attributions) + 1),
            ))
        if (i // args.batch) % 10 == 0:
            print(f"  ...{min(i + args.batch, n)}/{n}", flush=True)

    s = score("lm_tracer", attributions, test)
    dt = time.time() - t0
    print(f"\nlm_tracer  agent_acc={s.agent_acc:.3f}  step_acc={s.step_acc:.3f}  "
          f"(test={s.n}, {dt:.1f}s, {1000 * dt / max(1, s.n):.1f} ms/run)")

    # agent confusion (true culprit -> predicted agent) + parse-failure count
    by_id = {r.run_id: r for r in test}
    conf = {}
    n_unparsed = 0
    for a in attributions:
        true = by_id[a.run_id].ground_truth.culprit_agent
        pred = a.predicted_agent if a.predicted_agent is not None else "<none>"
        if a.predicted_agent is None:
            n_unparsed += 1
        conf[(true, pred)] = conf.get((true, pred), 0) + 1
    preds_seen = sorted({p for (_, p) in conf})
    trues_seen = sorted({t for (t, _) in conf})
    print(f"unparsed predictions: {n_unparsed}/{s.n}")
    print("confusion (true\\pred): " + "  ".join(preds_seen))
    for t in trues_seen:
        print(f"  {t:<12}" + "  ".join(f"{conf.get((t, p), 0):>{max(3, len(p))}}" for p in preds_seen))

    print(json.dumps({"method": "lm_tracer", "n": s.n, "agent_acc": s.agent_acc,
                      "step_acc": s.step_acc, "holdout": args.holdout_faults,
                      "unparsed": n_unparsed}))


if __name__ == "__main__":
    main()
