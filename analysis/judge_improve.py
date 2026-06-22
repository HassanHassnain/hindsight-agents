"""Improve the local LLM-judge on Who&When without paid APIs — report before/after.

Techniques: few-shot exemplars (held out from scoring) + chain-of-evidence (reason first,
then emit structured JSON) + self-consistency (sample N, majority-vote the agent). Honest:
if it stays weak, we keep the number.
"""
from __future__ import annotations

import collections
import re

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from hindsight.attribution.base import Attribution
from hindsight.attribution.llm_judge import LLMJudgeAttributor, _render_trace
from hindsight.corpus.agents import parse_json
from hindsight.eval.metrics import score
from hindsight.eval.whoandwhen import load_whoandwhen

BASE = "Qwen/Qwen2.5-7B-Instruct"
runs = load_whoandwhen("algorithm")
shots, test = runs[:3], runs[3:]      # 3 exemplars held out from scoring

tok = AutoTokenizer.from_pretrained(BASE)
tok.padding_side = "left"
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb,
                                             dtype=torch.bfloat16, device_map={"": 0}).eval()


def gen(prompts, n=1, max_new=96, cot=False):
    chats = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in prompts]
    enc = tok(chats, return_tensors="pt", padding=True, truncation=True, max_length=3072).to(model.device)
    kw = dict(max_new_tokens=max_new, pad_token_id=tok.pad_token_id)
    kw.update(dict(do_sample=True, temperature=0.7, top_p=0.95, num_return_sequences=n) if n > 1
              else dict(do_sample=False))
    with torch.no_grad():
        out = model.generate(**enc, **kw)
    dec = tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return [dec[i * n:(i + 1) * n] for i in range(len(prompts))]


def parse(txt, run):
    p = parse_json(txt)
    ag, stp = p.get("culprit_agent"), p.get("decisive_step_index")
    if ag not in run.agents:
        ag = None
    if not isinstance(stp, int):
        m = re.search(r'decisive_step_index"?\s*[:=]\s*(\d+)', txt)
        stp = int(m.group(1)) if m else None
    return ag, stp


def attribution(run, ag, stp):
    if ag is None:
        fb = LLMJudgeAttributor()._fallback(run)
        fb.run_id = run.run_id
        return fb
    ev = next((e for e in run.ordered() if e.step_index == stp), None)
    return Attribution(run.run_id, "judge", predicted_agent=ag,
                       predicted_event_id=ev.id if ev else None, predicted_step_index=stp)


# ---- baseline (plain all-at-once) ----
judge = LLMJudgeAttributor(strategy="all_at_once")
base_preds = []
for i in range(0, len(test), 8):
    for r, outs in zip(test[i:i + 8], gen([judge._prompt(r) for r in test[i:i + 8]])):
        base_preds.append(attribution(r, *parse(outs[0], r)))
b = score("baseline", base_preds, test)
print(f"baseline judge:              agent={b.agent_acc:.3f} step={b.step_acc:.3f}")

# ---- improved: few-shot + chain-of-evidence + self-consistency (N=5 majority) ----
shot_txt = "\n\n".join(
    f"EXAMPLE {i+1}:\n{_render_trace(s)[:900]}\nDecisive error: agent={s.ground_truth.culprit_agent}, "
    f"step={s.ground_truth.decisive_step_index}" for i, s in enumerate(shots))


def improved_prompt(run):
    return (
        "You find the decisive error in a failed multi-agent run.\n\n"
        f"{shot_txt}\n\n--- NOW ANALYZE THIS RUN ---\n"
        f"Agents: {', '.join(run.agents)}\n{_render_trace(run)}\n\n"
        "First, in one sentence, state which step first introduced the error that caused the "
        "final failure (consider that early mistakes propagate). Then end with EXACTLY:\n"
        'FINAL: {"culprit_agent": "<agent>", "decisive_step_index": <int>}')


imp_preds = []
for i in range(0, len(test), 8):
    batch = test[i:i + 8]
    gens = gen([improved_prompt(r) for r in batch], n=5, max_new=128, cot=True)
    for r, outs in zip(batch, gens):
        votes = [parse(o.split("FINAL:")[-1], r) for o in outs]
        agents = [a for a, _ in votes if a]
        steps = [s for _, s in votes if s is not None]
        ag = collections.Counter(agents).most_common(1)[0][0] if agents else None
        stp = collections.Counter(steps).most_common(1)[0][0] if steps else None
        imp_preds.append(attribution(r, ag, stp))
m = score("improved", imp_preds, test)
print(f"improved judge (fs+cot+sc5): agent={m.agent_acc:.3f} step={m.step_acc:.3f}  (n={m.n})")
print(f"\nDelta: agent {b.agent_acc:.3f} -> {m.agent_acc:.3f}  step {b.step_acc:.3f} -> {m.step_acc:.3f}")
