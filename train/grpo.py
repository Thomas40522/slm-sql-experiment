"""GRPO on the repair turn with TRL (Method 2, stage 2).

The policy reads the oracle-repair prompt (question, schema, the wrong first
query y1 and its execution result) and writes a reflection and a new query y2.
Each prompt gets --num-generations sampled completions; the reward
(grpo/reward.py) executes y2 against the database.

Data: grpo/build_dataset.py output (prompt, db_id, gold_sql, y1_sql, y1_correct).

Starting point. With --init-adapter (the SFT LoRA), the adapter is first merged
into the base model and saved to <output-dir>/init_merged; GRPO then trains a
NEW LoRA on top of that merged model. So:
  - the KL term (--beta) pulls toward the SFT model, not the untrained base
    (TRL takes "the model with the adapter switched off" as the reference);
  - <output-dir>/checkpoint-N and <output-dir>/final hold only the GRPO adapter,
    and their adapter_config.json names <output-dir>/init_merged as the base.
    generate/run_model.py loads such a folder directly, so
    run_regenerate.py --model <output-dir>/final works. Keep init_merged next
    to the checkpoints, and run from the repository root with a relative
    --output-dir so the stored path works on every machine.
Without --init-adapter, --base itself is the starting point and the reference.

Example:
  python -m train.grpo \
    --init-adapter checkpoints/sft_lora/final \
    --train-file grpo/data/sft/train.jsonl \
    --eval-file grpo/data/sft/tune.jsonl \
    --db-root train_databases \
    --output-dir checkpoints/grpo

Batch layout: --batch-size counts completions per forward pass and
--grad-accum forward passes make one update, so one update uses
batch-size * grad-accum / num-generations prompts (8 * 4 / 8 = 4 by default).

Non-finite gradients. If the backward pass of one forward pass (one prompt's
completions) leaves a gradient that is NaN or infinite, that forward pass is
dropped: the gradients accumulated before it are restored and the update goes
on with the rest. The first few such batches are saved to
<output-dir>/nan_batches for inspection, and the total is printed at the end.
Without this, one NaN gradient turns every weight into NaN at the next step.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

# torch, transformers and trl are imported inside the functions: the reward's
# worker processes import this file when they start and do not need them.


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_start_model(args):
    """Return the model path GRPO starts from (see the module docstring)."""
    if args.init_adapter is None:
        return args.base

    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    init_dir = args.output_dir / "init_merged"
    info_path = init_dir / "init_info.json"
    info = {
        "base": args.base,
        "adapter": args.init_adapter.as_posix(),
        "adapter_sha256": sha256_file(args.init_adapter / "adapter_model.safetensors"),
    }

    if info_path.exists():
        if json.loads(info_path.read_text(encoding="utf-8")) != info:
            raise SystemExit(
                f"{init_dir} was built from a different base or adapter. "
                "Use another --output-dir."
            )
        print(f"Reusing merged start model in {init_dir}")
        return init_dir.as_posix()

    print(f"Merging {args.init_adapter} into {args.base} -> {init_dir}")
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16)
    model = PeftModel.from_pretrained(model, args.init_adapter).merge_and_unload()
    model.save_pretrained(init_dir)

    has_tokenizer = (args.init_adapter / "tokenizer_config.json").is_file()
    tokenizer = AutoTokenizer.from_pretrained(
        args.init_adapter if has_tokenizer else args.base
    )
    tokenizer.save_pretrained(init_dir)
    info_path.write_text(json.dumps(info, indent=2), encoding="utf-8")
    del model
    return init_dir.as_posix()


def load_prompts(path, tokenizer, args, name, limit=0):
    """Load a dataset file and drop (never truncate) prompts that are too long:
    a truncated prompt would lose its instructions and the previous query."""
    from datasets import load_dataset

    dataset = load_dataset("json", data_files=str(path), split="train")

    def length(example):
        ids = tokenizer.apply_chat_template(
            example["prompt"], tokenize=True, add_generation_prompt=True
        )
        return {"n_tokens": len(ids)}

    dataset = dataset.map(length)
    lengths = sorted(dataset["n_tokens"])
    kept = dataset.filter(lambda example: example["n_tokens"] <= args.max_prompt_length)
    print(f"{name}: {len(dataset)} prompts | tokens p50={lengths[len(lengths) // 2]} "
          f"p95={lengths[int(len(lengths) * 0.95)]} max={lengths[-1]} | "
          f"dropped {len(dataset) - len(kept)} longer than {args.max_prompt_length}")

    for db_id in sorted(set(kept["db_id"])):
        db_path = args.db_root / db_id / f"{db_id}.sqlite"
        if not db_path.is_file():
            raise FileNotFoundError(f"Database not found: {db_path}")

    kept = kept.select_columns(
        ["prompt", "id", "db_id", "gold_sql", "y1_sql", "y1_correct"]
    )
    if limit:
        kept = kept.shuffle(seed=args.seed).select(range(min(limit, len(kept))))
        print(f"{name}: using {len(kept)} prompts (--limit)")
    return kept


def check_sampling(model, trainer, args):
    """Stop if generation would not sample with the settings in the loss.

    TRL builds its own GenerationConfig, and transformers fills every field
    left at the library default from the model's generation_config.json.
    SLM-SQL ships temperature 0.7, top_p 0.8 and repetition_penalty 1.05
    there, while the loss computes log-probabilities at --temperature.
    main() clears those model defaults; this confirms the result.
    """
    effective, _ = model._prepare_generation_config(trainer.generation_config)
    actual = {
        "do_sample": effective.do_sample,
        "temperature": effective.temperature,
        "top_p": effective.top_p,
        "top_k": effective.top_k,
        "repetition_penalty": effective.repetition_penalty,
        "max_new_tokens": effective.max_new_tokens,
    }
    expected = {
        "do_sample": True,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "repetition_penalty": 1.0,
        "max_new_tokens": args.max_completion_length,
    }
    print(f"Sampling settings used for generation: {actual}")
    if actual != expected:
        raise SystemExit(f"Sampling settings differ from the requested {expected}.")


def make_guarded_trainer(trainer_class):
    """Return a GRPOTrainer subclass that drops a forward pass whose gradients
    are not finite (see the module docstring)."""
    import torch

    class GuardedGRPOTrainer(trainer_class):
        nan_dropped = 0
        nan_saved_limit = 5
        generation_chunk = 0

        def _generate_single_turn(self, prompts):
            # Sample in chunks of generation_chunk completions to lower peak GPU
            # memory. The results are unpadded lists, so joining them gives the
            # same inputs to scoring and to the loss as one large call.
            size = self.generation_chunk
            if size <= 0 or len(prompts) <= size:
                return super()._generate_single_turn(prompts)
            prompt_ids = []
            completion_ids = []
            logprobs = []
            for start in range(0, len(prompts), size):
                chunk = prompts[start:start + size]
                ids, completions, chunk_logprobs, extra = super()._generate_single_turn(chunk)
                if extra:
                    raise RuntimeError("--generation-chunk does not support extra generation fields.")
                prompt_ids.extend(ids)
                completion_ids.extend(completions)
                if chunk_logprobs is None:
                    logprobs = None
                elif logprobs is not None:
                    logprobs.extend(chunk_logprobs)
            return prompt_ids, completion_ids, logprobs, {}

        def _compute_loss(self, model, inputs):
            self._guard_inputs = inputs
            return super()._compute_loss(model, inputs)

        def training_step(self, model, inputs, num_items_in_batch=None):
            params = [p for p in model.parameters() if p.requires_grad]
            before = [None if p.grad is None else p.grad.clone() for p in params]

            loss = super().training_step(model, inputs, num_items_in_batch)

            total = loss.detach().float()
            for param in params:
                if param.grad is not None:
                    total = total + param.grad.sum()
            if torch.isfinite(total):
                return loss

            self.nan_dropped += 1
            update = self.state.global_step + 1
            bad = [
                name for name, param in model.named_parameters()
                if param.grad is not None and not torch.isfinite(param.grad).all()
            ]
            print(f"Non-finite gradient in update {update}: loss={loss.item()}, "
                  f"{len(bad)} parameter tensors affected. Dropping this forward "
                  f"pass ({self.nan_dropped} dropped so far).", flush=True)

            if self.nan_dropped <= self.nan_saved_limit:
                folder = Path(self.args.output_dir) / "nan_batches"
                folder.mkdir(parents=True, exist_ok=True)
                path = folder / f"update{update}_drop{self.nan_dropped}.pt"
                torch.save({
                    "update": update,
                    "loss": loss.detach().float().cpu(),
                    "bad_params": bad,
                    "inputs": {
                        key: value.detach().cpu()
                        for key, value in self._guard_inputs.items()
                        if torch.is_tensor(value)
                    },
                    "num_items_in_batch": self._guard_inputs.get("num_items_in_batch"),
                    "lora": {
                        name: param.detach().cpu()
                        for name, param in model.named_parameters()
                        if param.requires_grad
                    },
                }, path)
                print(f"Saved the batch and the LoRA weights to {path}", flush=True)

            for param, grad in zip(params, before):
                param.grad = grad
            return torch.zeros_like(loss)

    return GuardedGRPOTrainer


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--base", default="cycloneboy/SLM-SQL-0.5B",
                        help="Base model: Hugging Face ID or a full local model.")
    parser.add_argument("--init-adapter", type=Path,
                        help="SFT LoRA adapter folder to start from.")
    parser.add_argument("--train-file", type=Path, required=True)
    parser.add_argument("--eval-file", type=Path,
                        help="Optional tune file, scored every --eval-steps updates.")
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints") / "grpo")

    # Reward: R = r(y2) + alpha * (r(y2) - r(y1)) - lam * copied - no_sql
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--sql-timeout", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=100000)
    parser.add_argument("--reward-workers", type=int, default=8)

    # GRPO
    parser.add_argument("--num-generations", type=int, default=8)
    parser.add_argument("--beta", type=float, default=0.04,
                        help="KL weight toward the starting model (0 = no KL).")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=None)
    parser.add_argument("--max-prompt-length", type=int, default=4096)
    parser.add_argument("--max-completion-length", type=int, default=384)

    # Optimization
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--max-steps", type=int, default=-1,
                        help="Stop after this many updates (overrides --epochs).")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--batch-size", type=int, default=8,
                        help="Completions per forward pass.")
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--gradient-checkpointing",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--lora-alpha", type=int, default=None,
                        help="LoRA scaling alpha (default: 2 x rank).")

    # Logging and checkpoints
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--eval-limit", type=int, default=0,
                        help="Use only this many tune prompts (0 = all).")
    parser.add_argument("--limit", type=int, default=0,
                        help="Use only this many training prompts (0 = all).")
    parser.add_argument("--merge-final", action="store_true",
                        help="Also save a full merged model to <output-dir>/final_merged.")
    parser.add_argument("--seed", type=int, default=6604)
    parser.add_argument("--cuda-memory-fraction", type=float, default=None,
                        help="Cap PyTorch's share of GPU memory (e.g. 0.8). On Windows the "
                             "driver spills past full GPU memory into system RAM instead of "
                             "failing, so the allocator never frees its cache; the cap makes "
                             "it free cached blocks first.")
    parser.add_argument("--generation-chunk", type=int, default=0,
                        help="Sample at most this many completions per generate() call "
                             "(0 = all of an update's completions at once). Lowers peak GPU "
                             "memory; the loss and its normalization are unchanged.")
    parser.add_argument("--sdpa-repeat-kv", action="store_true",
                        help="Expand the key/value heads before attention instead of passing "
                             "enable_gqa to SDPA. Without FlashAttention (Windows builds of "
                             "PyTorch) an unpadded batch otherwise falls back to the math kernel, "
                             "whose memory grows with the square of the prompt length.")
    args = parser.parse_args()

    if (args.batch_size * args.grad_accum) % args.num_generations != 0:
        parser.error("batch-size * grad-accum must be a multiple of num-generations.")

    import torch
    if args.cuda_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    if args.sdpa_repeat_kv:
        from transformers.integrations import sdpa_attention

        def never_use_gqa(attention_mask, key):
            return False

        sdpa_attention.use_gqa_in_sdpa = never_use_gqa
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
    from trl import GRPOConfig, GRPOTrainer

    from grpo.reward import RepairReward, make_reward_funcs

    args.output_dir.mkdir(parents=True, exist_ok=True)
    start_path = prepare_start_model(args)

    tokenizer = AutoTokenizer.from_pretrained(start_path)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.unk_token or tokenizer.eos_token

    train_set = load_prompts(args.train_file, tokenizer, args, "train", args.limit)
    eval_set = None
    if args.eval_file is not None:
        eval_set = load_prompts(args.eval_file, tokenizer, args, "tune", args.eval_limit)

    model = AutoModelForCausalLM.from_pretrained(
        start_path, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    # Keep only the token ids, so that the sampling settings below are the
    # ones used (see check_sampling). The original is restored before saving.
    model_generation_config = model.generation_config
    model.generation_config = GenerationConfig(
        bos_token_id=model_generation_config.bos_token_id,
        eos_token_id=model_generation_config.eos_token_id,
        pad_token_id=model_generation_config.pad_token_id,
    )

    scorer = RepairReward(
        args.db_root, alpha=args.alpha, lam=args.lam, timeout=args.sql_timeout,
        max_rows=args.max_rows, workers=args.reward_workers,
    )
    holder = {}      # filled once the trainer exists

    def current_split():
        return "train" if holder["trainer"].model.training else "eval"

    reward_funcs, reward_weights = make_reward_funcs(
        scorer, log_path=args.output_dir / "completions.jsonl",
        get_split=current_split,
    )

    evaluate = eval_set is not None
    config = GRPOConfig(
        output_dir=str(args.output_dir),
        # GRPO
        num_generations=args.num_generations,
        max_prompt_length=args.max_prompt_length,
        max_completion_length=args.max_completion_length,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        repetition_penalty=1.0,
        beta=args.beta,
        reward_weights=reward_weights,
        # Optimization
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.learning_rate,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        gradient_checkpointing=args.gradient_checkpointing,
        bf16=True,
        # Logging and checkpoints
        logging_steps=args.logging_steps,
        save_strategy="steps",
        save_steps=args.save_steps,
        save_total_limit=10,
        save_only_model=True,
        eval_strategy="steps" if evaluate else "no",
        eval_steps=args.eval_steps if evaluate else None,
        per_device_eval_batch_size=2 * args.num_generations,
        report_to="none",
        seed=args.seed,
    )

    # No dropout: completions are sampled with the model in training mode, and
    # their log-probabilities in the loss must come from the same network.
    lora = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha or 2 * args.lora_r,
        lora_dropout=0.0,
        target_modules="all-linear", task_type="CAUSAL_LM",
    )

    trainer = make_guarded_trainer(GRPOTrainer)(
        model=model,
        reward_funcs=reward_funcs,
        args=config,
        train_dataset=train_set,
        eval_dataset=eval_set,
        processing_class=tokenizer,
        peft_config=lora,
    )
    trainer.generation_chunk = args.generation_chunk
    holder["trainer"] = trainer
    check_sampling(model, trainer, args)

    (args.output_dir / "grpo_args.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2),
        encoding="utf-8",
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = time.time()
    try:
        trainer.train()
    finally:
        scorer.close()
    minutes = (time.time() - started) / 60
    print(f"Training took {minutes:.1f} min for {trainer.state.global_step} updates.")
    if torch.cuda.is_available():
        print(f"Peak GPU memory: {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB")
    if scorer.pool_restarts:
        print(f"Reward worker pool restarted {scorer.pool_restarts} time(s).")
    print(f"Forward passes dropped for non-finite gradients: {trainer.nan_dropped}")

    final_dir = args.output_dir / "final"
    trainer.model.save_pretrained(final_dir)       # the GRPO adapter only
    tokenizer.save_pretrained(final_dir)
    print(f"GRPO adapter saved to {final_dir} (base: {start_path})")

    if args.merge_final:
        merged_dir = args.output_dir / "final_merged"
        merged = trainer.model.merge_and_unload()
        merged.generation_config = model_generation_config
        merged.save_pretrained(merged_dir)
        tokenizer.save_pretrained(merged_dir)
        print(f"Merged full model saved to {merged_dir}")


if __name__ == "__main__":
    main()
