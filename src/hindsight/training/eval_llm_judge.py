"""Real local-LLM-as-judge baseline (GPU tier).

Runs the *actual* Who&When-style "judge the whole trace" prompt through a local
open model (batched, chat-templated) instead of the offline mock — so the LLM-judge
row in the results table is a genuine model, not the recency-bias fallback. Scored
with the same agent-/step-level metrics, on the same splits (incl. fault-type
holdout), so it drops straight into the comparison.

    export CUDA_VISIBLE_DEVICES=GPU-<free-uuid>
    python -m hindsight.training.eval_llm_judge --corpus data/corpus/corpus_5k.jsonl \
        --base Qwen/Qwen2.5-7B-Instruct [--holdout-faults writer_misreport,critic_overcorrect]
"""

from __future__ import annotations

import argparse
import json
import time

from ..attribution.base import Attribution
from ..attribution.llm_judge import LLMJudgeAttributor
from ..corpus.agents import parse_json
from ..eval.harness import stratified_split
from ..eval.metrics import score
from ..eval.splits import fault_type_holdout
from .dataset import load_corpus


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--corpus", required=True)
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--strategy", default="all_at_once")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--holdout-faults", default=None)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--max-len", type=int, default=2048)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    runs = load_corpus(args.corpus)
    if args.holdout_faults:
        hold = [s.strip() for s in args.holdout_faults.split(",") if s.strip()]
        _, test = fault_type_holdout(runs, hold)
        print(f"eval on HELD-OUT fault types: {hold}")
    else:
        _, test = stratified_split(runs, train_frac=0.6, seed=args.seed)
    test = [r for r in test if r.ground_truth]
    if args.limit:
        test = test[: args.limit]

    judge = LLMJudgeAttributor(strategy=args.strategy)  # reuse the exact prompt + fallback

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "left"
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(args.base, quantization_config=bnb,
                                                 dtype=torch.bfloat16, device_map={"": 0})
    model.eval()

    attributions, n_fallback = [], 0
    t0 = time.time()
    for i in range(0, len(test), args.batch):
        batch = test[i:i + args.batch]
        chats = [tok.apply_chat_template([{"role": "user", "content": judge._prompt(r)}],
                                         tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(chats, return_tensors="pt", padding=True, truncation=True,
                  max_length=args.max_len).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=args.max_new, do_sample=False,
                                 pad_token_id=tok.pad_token_id)
        texts = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, txt in zip(batch, texts):
            parsed = parse_json(txt)
            agent, step = parsed.get("culprit_agent"), parsed.get("decisive_step_index")
            if agent in r.agents and isinstance(step, int):
                ev = next((e for e in r.ordered() if e.step_index == step), None)
                attributions.append(Attribution(run_id=r.run_id, method="llm_judge_local",
                                                 predicted_agent=agent, predicted_event_id=ev.id if ev else None,
                                                 predicted_step_index=step))
            else:
                n_fallback += 1
                fb = judge._fallback(r)  # recency bias when the model won't answer cleanly
                fb.run_id = r.run_id
                attributions.append(fb)
        if (i // args.batch) % 10 == 0:
            print(f"  ...{min(i + args.batch, len(test))}/{len(test)}", flush=True)

    s = score("llm_judge_local", attributions, test)
    dt = time.time() - t0
    print(f"\nllm_judge_local({args.strategy})  agent_acc={s.agent_acc:.3f}  step_acc={s.step_acc:.3f}  "
          f"(test={s.n}, {dt:.1f}s, fell back to recency-bias on {n_fallback}/{s.n})")
    print(json.dumps({"method": f"llm_judge_local_{args.strategy}", "n": s.n,
                      "agent_acc": s.agent_acc, "step_acc": s.step_acc,
                      "holdout": args.holdout_faults, "fallback": n_fallback}))


if __name__ == "__main__":
    main()
