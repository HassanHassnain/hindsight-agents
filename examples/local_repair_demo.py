"""Mode D: local-LLM repair counterfactual, verified by replay (GPU, zero API cost).

    export CUDA_VISIBLE_DEVICES=GPU-<free-uuid>
    python examples/local_repair_demo.py [n]

Loads a local model, and for a sample of failing runs asks it to PROPOSE the corrected
output of the step the non-oracle detector flags, then verifies the proposal by replay.
Reports the replay-verified repair rate. (For deterministic steps the rule/tool modes
already give exact fixes; this is the fallback for non-deterministic ones.)
"""

import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

import hindsight.toolbench as tb  # noqa: F401
from hindsight.toolbench import generate_toolbench
from hindsight.toolbench.repair import LocalRepairAttributor

N = int(sys.argv[1]) if len(sys.argv) > 1 else 20
BASE = "Qwen/Qwen2.5-7B-Instruct"

tok = AutoTokenizer.from_pretrained(BASE)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                         bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb,
                                             dtype=torch.bfloat16, device_map={"": 0}).eval()


def make_propose(n_candidates: int):
    def propose(prompt: str):
        chat = tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
        enc = tok(chat, return_tensors="pt", truncation=True, max_length=2048).to(model.device)
        kw = dict(max_new_tokens=32, pad_token_id=tok.eos_token_id)
        if n_candidates > 1:
            kw.update(do_sample=True, temperature=0.8, top_p=0.95, num_return_sequences=n_candidates)
        else:
            kw.update(do_sample=False)
        with torch.no_grad():
            out = model.generate(**enc, **kw)
        return tok.batch_decode(out[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return propose


runs = generate_toolbench(N, seed=11)
for n_cand in (1, 8):                     # before (greedy, 1) vs after (8 candidates, replay-verified)
    rep = LocalRepairAttributor(make_propose(n_cand))
    verified = sum(1 for r in runs if rep.repair(r)["verified"])
    print(f"local_repair (mode D, {BASE}, N={n_cand}): n={len(runs)}  "
          f"replay-verified repair rate={verified/len(runs):.3f}")
