"""Sample several repairs per prompt from a model and score them. No training.

Uses:
  1. Before GRPO: find the prompts worth training on. A prompt whose samples
     all get the same reward gives GRPO no signal (its advantages are zero).
     --write-mixed saves the prompts with at least two different rewards.
  2. After GRPO: compare checkpoints on the tune file (fix rate, copy rate).

Input: a file from grpo/build_dataset.py. --model is a Hugging Face ID, a full
local model, or an adapter folder (SFT or GRPO; see generate/run_model.py).

Output: one JSON line per prompt (id, db_id, y1_status, and for each sample
its status, copied flag, reward and SQL) and <output>.summary.json. A rerun
with the same --output continues where it stopped.

Sampling defaults match train/grpo.py (temperature 1.0, no top-p, no top-k,
no repetition penalty). --eval-sampling uses run_regenerate.py's settings
instead (temperature 0.7, top-p 0.95, the model's own top-k and repetition
penalty), which is how second calls are sampled at evaluation time.

On a 16 GB Windows GPU: --batch-prompts 2 (16 sequences per generate call),
--cuda-memory-fraction 0.8 and --sdpa-repeat-kv, as for train/grpo.py.

Example:
  python -m grpo.probe \
    --model checkpoints/sft_lora/final \
    --data grpo/data/sft/train.jsonl \
    --db-root train_databases \
    --output outputs/grpo/probe_train.jsonl \
    --write-mixed grpo/data/sft/train_mixed.jsonl
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

from tqdm import tqdm

from grpo.reward import EXECUTION_FAILURES, RepairReward


def load_jsonl(path):
    with path.open(encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]


def stable_seed(base_seed, example_ids):
    value = f"{base_seed}:{json.dumps(example_ids)}".encode()
    return int.from_bytes(hashlib.sha256(value).digest()[:4], "big")


def summarize(results, settings):
    samples = [sample for result in results for sample in result["samples"]]
    scored = [result for result in results
              if result["samples"][0]["reward"] is not None]

    def rate(count, total):
        return round(count / total, 4) if total else None

    def is_mixed(result):
        return len({sample["reward"] for sample in result["samples"]}) > 1

    return {
        **settings,
        "prompts": len(results),
        "prompts_reference_failed": len(results) - len(scored),
        "samples_per_prompt": len(results[0]["samples"]) if results else 0,
        "sample_status_counts": dict(Counter(s["status"] for s in samples)),
        "fix_rate_per_sample": rate(
            sum(s["status"] == "correct" for s in samples), len(samples)),
        "copy_rate_per_sample": rate(sum(s["copied"] for s in samples), len(samples)),
        "no_sql_rate_per_sample": rate(
            sum(s["status"] == "missing_sql" for s in samples), len(samples)),
        "exec_failed_rate_per_sample": rate(
            sum(s["status"] in EXECUTION_FAILURES for s in samples), len(samples)),
        "prompts_with_a_fix": rate(
            sum(any(s["status"] == "correct" for s in r["samples"]) for r in scored),
            len(scored)),
        "prompts_all_fixed": rate(
            sum(all(s["status"] == "correct" for s in r["samples"]) for r in scored),
            len(scored)),
        "prompts_with_mixed_rewards": rate(
            sum(is_mixed(r) for r in scored), len(scored)),
        "mean_reward": (
            round(sum(s["reward"] for r in scored for s in r["samples"])
                  / max(1, sum(len(r["samples"]) for r in scored)), 4)
        ),
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model", required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--db-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--write-mixed", type=Path,
                        help="Save the --data lines whose samples got at least "
                             "two different rewards.")
    parser.add_argument("--samples", type=int, default=8)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--eval-sampling", action="store_true",
                        help="Sample as run_regenerate.py does (see above).")
    parser.add_argument("--max-prompt-length", type=int, default=4096)
    parser.add_argument("--max-completion-length", type=int, default=384)
    parser.add_argument("--batch-prompts", type=int, default=4,
                        help="Prompts generated together (x --samples sequences).")
    parser.add_argument("--limit", type=int, default=0,
                        help="Use only the first N prompts (0 = all).")
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--lam", type=float, default=0.1)
    parser.add_argument("--sql-timeout", type=float, default=5.0)
    parser.add_argument("--max-rows", type=int, default=100000)
    parser.add_argument("--reward-workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=6604)
    parser.add_argument("--cuda-memory-fraction", type=float, default=None,
                        help="Cap PyTorch's share of GPU memory (e.g. 0.8); see the same "
                             "option in train/grpo.py. For Windows.")
    parser.add_argument("--sdpa-repeat-kv", action="store_true",
                        help="Expand the key/value heads before attention instead of passing "
                             "enable_gqa to SDPA; see the same option in train/grpo.py. "
                             "For PyTorch builds without FlashAttention (Windows).")
    args = parser.parse_args()

    if args.eval_sampling:
        args.temperature, args.top_p = 0.7, 0.95
        top_k, repetition_penalty = None, None      # the model's own values
    else:
        top_k, repetition_penalty = 0, 1.0          # off, as in train/grpo.py

    settings = {
        "model": args.model,
        "data": str(args.data),
        "samples": args.samples,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "eval_sampling": args.eval_sampling,
        "max_prompt_length": args.max_prompt_length,
        "max_completion_length": args.max_completion_length,
        "batch_prompts": args.batch_prompts,
        "alpha": args.alpha,
        "lam": args.lam,
        "sql_timeout": args.sql_timeout,
        "max_rows": args.max_rows,
        "seed": args.seed,
    }
    summary_path = args.output.with_name(args.output.name + ".summary.json")

    examples = load_jsonl(args.data)
    if args.limit:
        examples = examples[:args.limit]

    results = []
    if args.output.exists() and args.output.stat().st_size > 0:
        saved = (json.loads(summary_path.read_text(encoding="utf-8"))
                 if summary_path.exists() else {})
        if any(saved.get(key) != value for key, value in settings.items()):
            raise SystemExit(
                f"{args.output} was made with different settings. "
                "Choose another --output."
            )
        results = load_jsonl(args.output)
        print(f"Already scored: {len(results)} prompts")
    done = {result["draft_id"] for result in results}

    # Heavy imports after the cheap checks.
    import torch
    if args.cuda_memory_fraction is not None:
        torch.cuda.set_per_process_memory_fraction(args.cuda_memory_fraction)
    if args.sdpa_repeat_kv:
        from transformers.integrations import sdpa_attention

        def never_use_gqa(attention_mask, key):
            return False

        sdpa_attention.use_gqa_in_sdpa = never_use_gqa

    from generate.run_model import generate_responses, load_model

    model, tokenizer = load_model(args.model)

    def n_tokens(example):
        return len(tokenizer.apply_chat_template(
            example["prompt"], tokenize=True, add_generation_prompt=True
        ))

    too_long = 0
    remaining = []
    for example in examples:
        if example["draft_id"] in done:
            continue
        if n_tokens(example) > args.max_prompt_length:
            too_long += 1
            continue
        remaining.append(example)
    print(f"Prompts: {len(examples)} | to score: {len(remaining)} | "
          f"skipped as longer than {args.max_prompt_length} tokens: {too_long}")

    scorer = RepairReward(
        args.db_root, alpha=args.alpha, lam=args.lam, timeout=args.sql_timeout,
        max_rows=args.max_rows, workers=args.reward_workers,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(settings, indent=2), encoding="utf-8")

    try:
        with (
            args.output.open("a", encoding="utf-8", newline="\n") as output_file,
            tqdm(total=len(remaining), desc="Probing", unit="prompt") as progress,
        ):
            for start in range(0, len(remaining), args.batch_prompts):
                batch = remaining[start:start + args.batch_prompts]
                # Each prompt appears --samples times in a row.
                repeated = [example for example in batch for _ in range(args.samples)]
                responses = generate_responses(
                    model, tokenizer,
                    [example["prompt"][-1]["content"] for example in repeated],
                    do_sample=True,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    top_k=top_k,
                    repetition_penalty=repetition_penalty,
                    seed=stable_seed(args.seed, [e["draft_id"] for e in batch]),
                    max_new_tokens=args.max_completion_length,
                )
                records = scorer.score(
                    [response for response, _ in responses],
                    [example["gold_sql"] for example in repeated],
                    [example["db_id"] for example in repeated],
                    [example["y1_sql"] for example in repeated],
                    [example["y1_correct"] for example in repeated],
                )
                for index, example in enumerate(batch):
                    group = slice(index * args.samples, (index + 1) * args.samples)
                    result = {
                        "id": example["id"],
                        "draft_id": example["draft_id"],
                        "db_id": example["db_id"],
                        "y1_status": example["y1_status"],
                        "samples": [
                            {**record, "hit_token_limit": cut}
                            for record, (_, cut) in zip(records[group], responses[group])
                        ],
                    }
                    results.append(result)
                    output_file.write(json.dumps(result, ensure_ascii=False) + "\n")
                output_file.flush()
                progress.update(len(batch))
    finally:
        scorer.close()

    summary = summarize(results, settings)
    summary["prompts_skipped_too_long"] = too_long
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))
    if torch.cuda.is_available():
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"Peak GPU memory allocated: {peak:.1f} GiB")

    if args.write_mixed is not None:
        mixed = {
            result["draft_id"] for result in results
            if len({sample["reward"] for sample in result["samples"]}) > 1
        }
        kept = [example for example in examples if example["draft_id"] in mixed]
        args.write_mixed.parent.mkdir(parents=True, exist_ok=True)
        with args.write_mixed.open("w", encoding="utf-8", newline="\n") as file:
            for example in kept:
                file.write(json.dumps(example, ensure_ascii=False) + "\n")
        print(f"Saved {len(kept)} of {len(examples)} prompts with mixed rewards "
              f"to {args.write_mixed}")


if __name__ == "__main__":
    main()
