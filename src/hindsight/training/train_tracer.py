"""QLoRA fine-tuning of a small LM "failure tracer" (GPU tier).

Distills the corpus's labels into an instruction-tuned model that reads a trace
and emits the culprit agent + decisive step — the open analogue of AgenTracer-8B.
Designed for the 3-x-RTX-3090 box via 4-bit QLoRA + 🤗 accelerate (DDP).

    # 1) build the SFT data (train split only; eval on the held-out split)
    python -m hindsight.training.build_tracer_data --corpus data/corpus/corpus_5k.jsonl

    # 2) launch (multi-GPU). Mask the FREE gpus by UUID so a busy GPU is never
    #    touched; gpu_ids:all then uses exactly the masked set.
    export CUDA_VISIBLE_DEVICES=GPU-aaaa...,GPU-bbbb...,GPU-cccc...
    accelerate launch --config_file configs/accelerate_3x3090.yaml --num_processes 3 \
        -m hindsight.training.train_tracer --data data/corpus/tracer_train.jsonl \
        --base Qwen/Qwen2.5-7B-Instruct --out data/results/tracer

Then serve it with vLLM and point Hindsight's LLM-judge at it (zero API cost).

Notes on the multi-GPU recipe:
* Each DDP process loads the FULL 4-bit model onto its OWN gpu via
  ``device_map={"": LOCAL_RANK}`` (NOT ``device_map="auto"``, which would try to
  shard one model across GPUs and conflict with data-parallel training).
* ``prepare_model_for_kbit_training`` + ``use_cache=False`` are required so
  gradients flow through the frozen 4-bit base with gradient checkpointing.
"""

from __future__ import annotations

import argparse
import os


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="tracer JSONL (prompt/completion pairs)")
    ap.add_argument("--base", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="data/results/tracer")
    ap.add_argument("--epochs", type=float, default=3)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--warmup-ratio", type=float, default=0.03)
    ap.add_argument("--max-steps", type=int, default=-1, help="cap steps (smoke tests)")
    ap.add_argument("--limit", type=int, default=0, help="cap #examples (smoke tests)")
    ap.add_argument("--no-4bit", action="store_true", help="full-precision LoRA (tiny models)")
    args = ap.parse_args()

    try:
        import torch
        from datasets import load_dataset
        from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
        from transformers import (
            AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig,
            DataCollatorForLanguageModeling, Trainer, TrainingArguments,
        )
    except ImportError as e:  # pragma: no cover - optional dep
        raise SystemExit(
            "Tracer training needs: pip install 'hindsight-agents[train]'"
        ) from e

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    world_size = int(os.environ.get("WORLD_SIZE", 1))
    is_main = local_rank == 0

    tok = AutoTokenizer.from_pretrained(args.base)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    load_kwargs = dict(dtype=torch.bfloat16)
    if not args.no_4bit:
        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True,
        )
    # Each DDP rank holds the full model on its own GPU (data-parallel, not sharded).
    load_kwargs["device_map"] = {"": local_rank}
    model = AutoModelForCausalLM.from_pretrained(args.base, **load_kwargs)
    model.config.use_cache = False
    if not args.no_4bit:
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    lora = LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
    )
    model = get_peft_model(model, lora)
    if is_main:
        model.print_trainable_parameters()

    ds = load_dataset("json", data_files=args.data, split="train")
    if args.limit:
        ds = ds.select(range(min(args.limit, len(ds))))

    def fmt(ex):
        text = ex["prompt"] + "\n" + ex["completion"] + tok.eos_token
        return tok(text, truncation=True, max_length=args.max_len)

    ds = ds.map(fmt, remove_columns=ds.column_names)
    collator = DataCollatorForLanguageModeling(tok, mlm=False)

    targs = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=args.warmup_ratio,
        lr_scheduler_type="cosine",
        bf16=True,
        logging_steps=5,
        save_strategy="no",
        report_to=[],
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        ddp_find_unused_parameters=False,
        optim="paged_adamw_8bit" if not args.no_4bit else "adamw_torch",
    )
    trainer = Trainer(model=model, args=targs, train_dataset=ds, data_collator=collator)
    trainer.train()

    if is_main:
        model.save_pretrained(args.out)
        tok.save_pretrained(args.out)
        print(f"Saved LoRA tracer -> {args.out}  (train_examples={len(ds)}, world_size={world_size})")


if __name__ == "__main__":
    main()
