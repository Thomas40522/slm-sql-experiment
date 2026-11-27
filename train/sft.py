"""Supervised fine-tuning of the repair step with TRL.

Data: sft/data/train.jsonl and tune.jsonl from sft/filter_and_build.py, in
TRL's prompt-completion format. Loss is computed on the completion only (the
diagnosis + corrected SQL), not on the long schema prompt.

Full fine-tune (SLM-SQL-0.5B):
  python -m train.sft --model <slm-sql checkpoint> --output-dir checkpoints/slm_sft
LoRA (small checkpoints, e.g. SLM-SQL-0.5B or CodeLlama-7B):
  python -m train.sft --model cycloneboy/SLM-SQL-0.5B --lora \
    --learning-rate 1e-4 --output-dir checkpoints/sft_lora
SQL-only ablation: add --train-file sft/data/train_sqlonly.jsonl
                   --eval-file sft/data/tune_sqlonly.jsonl

Saved results:
  full fine-tune  <output-dir>/final is a full model.
  --lora          <output-dir>/final holds only the LoRA adapter (a few MB to
                  a few hundred MB) plus the tokenizer. generate/run_model.py
                  loads an adapter folder directly (base model + adapter), so
                  run_regenerate.py --model <output-dir>/final works unchanged.
                  Add --merge-final to also write a full merged model to
                  <output-dir>/final_merged.
Intermediate checkpoints hold only the weights (no optimizer state) unless
--no-save-only-model is given; train/sft.py does not resume from them anyway.
To merge an intermediate LoRA checkpoint into a full model:
  python -m train.sft --model <base> --merge <output-dir>/checkpoint-400
"""

import argparse
import json
from pathlib import Path

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent


def load_tokenizer(model_name):
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        # Prefer <unk> so the end-of-sequence token stays a real target.
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token
    return tokenizer


def load_base(model_name):
    return AutoModelForCausalLM.from_pretrained(
        model_name, dtype=torch.bfloat16, attn_implementation="sdpa"
    )


def merge(args):
    from peft import PeftModel

    adapter_dir = Path(args.merge)
    output = adapter_dir.parent / f"{adapter_dir.name}-merged"
    model = PeftModel.from_pretrained(load_base(args.model), adapter_dir)
    model.merge_and_unload().save_pretrained(output)
    load_tokenizer(args.model).save_pretrained(output)
    print(f"Merged model saved to {output}")


def drop_overlong(dataset, tokenizer, max_length, name):
    """Drop (never truncate) examples whose prompt + completion is too long:
    a truncated example could lose the SQL the model must learn to write."""
    def length(example):
        ids = tokenizer.apply_chat_template(
            example["prompt"] + example["completion"], tokenize=True
        )
        return {"n_tokens": len(ids)}

    dataset = dataset.map(length)
    lengths = sorted(dataset["n_tokens"])
    kept = dataset.filter(lambda example: example["n_tokens"] <= max_length)
    print(f"{name}: {len(dataset)} examples | tokens p50={lengths[len(lengths) // 2]} "
          f"p95={lengths[int(len(lengths) * 0.95)]} max={lengths[-1]} | "
          f"dropped {len(dataset) - len(kept)} longer than {max_length}")
    return kept.select_columns(["prompt", "completion"])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True,
                        help="Base model: Hugging Face ID or local path.")
    parser.add_argument("--train-file", type=Path, default=ROOT / "sft" / "data" / "train.jsonl")
    parser.add_argument("--eval-file", type=Path, default=ROOT / "sft" / "data" / "tune.jsonl")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "checkpoints" / "sft")
    parser.add_argument("--epochs", type=float, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--max-length", type=int, default=4096)
    parser.add_argument("--eval-steps", type=int, default=200)
    parser.add_argument("--lora", action="store_true", help="Train LoRA adapters.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank.")
    parser.add_argument("--lora-alpha", type=int, default=None,
                        help="LoRA scaling alpha (default: 2 x rank).")
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--merge-final", action="store_true",
                        help="With --lora: also save a full merged model to "
                             "<output-dir>/final_merged.")
    parser.add_argument("--save-only-model", action=argparse.BooleanOptionalAction,
                        default=True,
                        help="Checkpoints without optimizer state (much smaller). "
                             "Default: on.")
    parser.add_argument("--seed", type=int, default=6604)
    parser.add_argument("--merge", help="Only merge this LoRA checkpoint into --model.")
    args = parser.parse_args()

    if args.merge:
        merge(args)
        return

    from trl import SFTConfig, SFTTrainer

    tokenizer = load_tokenizer(args.model)
    data = load_dataset("json", data_files={
        "train": str(args.train_file), "eval": str(args.eval_file)
    })
    train_set = drop_overlong(data["train"], tokenizer, args.max_length, "train")
    eval_set = drop_overlong(data["eval"], tokenizer, args.max_length, "eval")

    config = SFTConfig(
        output_dir=str(args.output_dir),
        num_train_epochs=args.epochs,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        max_length=args.max_length,
        completion_only_loss=True,      # loss on the answer, not the prompt
        bf16=True,
        gradient_checkpointing=True,
        eval_strategy="steps",
        eval_steps=args.eval_steps,
        save_strategy="steps",
        save_steps=args.eval_steps,
        save_total_limit=5,
        save_only_model=args.save_only_model,
        logging_steps=20,
        report_to="none",
        seed=args.seed,
    )

    peft_config = None
    if args.lora:
        from peft import LoraConfig
        peft_config = LoraConfig(
            r=args.lora_r,
            lora_alpha=args.lora_alpha or 2 * args.lora_r,
            lora_dropout=args.lora_dropout,
            target_modules="all-linear", task_type="CAUSAL_LM",
        )

    trainer = SFTTrainer(
        model=load_base(args.model),
        args=config,
        train_dataset=train_set,
        eval_dataset=eval_set,
        processing_class=tokenizer,
        peft_config=peft_config,
    )
    trainer.train()

    final_dir = args.output_dir / "final"
    # With --lora, trainer.model is a PEFT model: this saves only the adapter.
    trainer.model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    (final_dir / "sft_args.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2)
    )
    kind = "LoRA adapter" if args.lora else "Final model"
    print(f"{kind} saved to {final_dir}")

    if args.lora and args.merge_final:
        merged_dir = args.output_dir / "final_merged"
        trainer.model.merge_and_unload().save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"Merged full model saved to {merged_dir}")


if __name__ == "__main__":
    main()
