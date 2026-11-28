"""External validation on the PUBLIC Who&When benchmark (Zhang et al., ICML 2025).

Runs only the modes that are FAIR on logged NL conversations with no replayable tools:
heuristics, a real local LLM-judge, and a learned GBM (structural features). Reports
agent/step accuracy against the original paper's results, and an unsupported-mode table for
the modes that need replayable tools / checkable invariants.

    export CUDA_VISIBLE_DEVICES=GPU-<free-uuid> HF_HOME=/media/data1/.../_hf_cache
    python analysis/whoandwhen_eval.py [algorithm|handcrafted] [judge_base]
"""
from __future__ import annotations

import sys

from hindsight.attribution import HeuristicAttributor, LearnedAttributor
from hindsight.attribution.llm_judge import LLMJudgeAttributor
from hindsight.corpus.agents import parse_json
from hindsight.eval.harness import stratified_split
from hindsight.eval.metrics import score
from hindsight.eval.whoandwhen import load_whoandwhen

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "algorithm"
BASE = sys.argv[2] if len(sys.argv) > 2 else "Qwen/Qwen2.5-7B-Instruct"
runs = load_whoandwhen(SPLIT)
print(f"Who&When [{SPLIT}]: {len(runs)} failure traces, "
      f"avg {sum(len(r.events) for r in runs)/len(runs):.1f} steps, "
      f"avg {sum(len(r.agents) for r in runs)/len(runs):.1f} agents/trace")
print("Original Who&When study best results: agent ~0.535 / step ~0.142\n")


def report(name, attr, test):
    s = score(name, attr.attribute_many(test), test)
    print(f"  {name:<26} agent_acc={s.agent_acc:.3f}  step_acc={s.step_acc:.3f}  (n={s.n})")
    return s


print("=== heuristic baselines (whole set) ===")
for strat in ("random", "first", "last"):
    report(f"heuristic_{strat}", HeuristicAttributor(strat), runs)

print("\n=== learned GBM (60/40 split, generic features) ===")
train, test = stratified_split(runs, train_frac=0.6, seed=0)
gbm = LearnedAttributor(model="gbm", feature_set="all").fit(train)
report("learned_gbm", gbm, test)

print("\n=== real local LLM-judge (all-at-once) — the paper's method, run locally ===")
try:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(BASE)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb,
                                                 dtype=torch.bfloat16, device_map={"": 0}).eval()
    judge = LLMJudgeAttributor(strategy="all_at_once")
    from hindsight.attribution.base import Attribution
    preds, nfb = [], 0
    B = 8
    for i in range(0, len(runs), B):
        batch = runs[i:i + B]
        chats = [tok.apply_chat_template([{"role": "user", "content": judge._prompt(r)}],
                                         tokenize=False, add_generation_prompt=True) for r in batch]
        enc = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=3072).to(model.device)
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=64, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, txt in zip(batch, tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)):
            p = parse_json(txt)
            ag, st = p.get("culprit_agent"), p.get("decisive_step_index")
            if ag in r.agents and isinstance(st, int):
                ev = next((e for e in r.ordered() if e.step_index == st), None)
                preds.append(Attribution(r.run_id, "llm_judge_local", predicted_agent=ag,
                                         predicted_event_id=ev.id if ev else None, predicted_step_index=st))
            else:
                nfb += 1
                fb = judge._fallback(r)
                fb.run_id = r.run_id
                preds.append(fb)
    s = score("llm_judge_local", preds, runs)
    print(f"  llm_judge_local({BASE.split('/')[-1]})  agent_acc={s.agent_acc:.3f}  "
          f"step_acc={s.step_acc:.3f}  (n={s.n}, fell back {nfb})")
except Exception as e:  # pragma: no cover
    print(f"  [skipped — no GPU / model: {type(e).__name__}: {str(e)[:80]}]")

print("\n=== UNSUPPORTED modes on Who&When (why) ===")
print("  consistency / tool_verified : N/A — NL conversation, no checkable numeric invariant")
print("  counterfactual (oracle CF)  : N/A — no replayable environment/tools to re-execute")
print("  verified-fix workflow       : N/A — cannot replay a patched step")
print("  => On non-replayable real traces, Hindsight's distinctive non-oracle modes do")
print("     not apply; it provides the same LLM-judge baseline + its record/report infra.")
