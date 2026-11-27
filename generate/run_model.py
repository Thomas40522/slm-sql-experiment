import json
import re
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)


# ---------- Settings ----------

MODEL_NAME = "cycloneboy/SLM-SQL-0.5B"
MAX_NEW_TOKENS = 1024
# Stored in run metadata; a run can only be resumed by the same version.
# v2: generation no longer falls back to the model's own sampling defaults
# (see generate_responses), so greedy decoding is really greedy.
GENERATION_VERSION = "batched-v2"
OUTPUT_PATH = Path(__file__).parent / "outputs" / "prediction.json"

# A small built-in example lets us test without downloading BIRD yet.
EXAMPLE = {
    "schema": """
CREATE TABLE students (
    student_id INTEGER PRIMARY KEY,
    name TEXT,
    age INTEGER
);
""".strip(),
    "question": "What are the names of students older than 20?",
    "evidence": "",
}


# ---------- Load the model ----------

def load_model(model_name=MODEL_NAME, attn_implementation="sdpa"):
    """Load a Hugging Face model ID or a local checkpoint directory.

    A LoRA adapter folder (it has adapter_config.json, e.g. the output of
    train/sft.py --lora) is loaded as its base model plus the adapter, merged
    in memory, so the rest of the code sees an ordinary model.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    else:
        dtype = torch.float32

    print(f"Loading {model_name} on {device}...")

    adapter_config = Path(model_name) / "adapter_config.json"
    base_name = model_name
    if adapter_config.is_file():
        base_name = json.loads(adapter_config.read_text(encoding="utf-8"))[
            "base_model_name_or_path"
        ]
        print(f"LoRA adapter on base model {base_name}")

    # train/sft.py saves the tokenizer next to the adapter; fall back to the base.
    has_tokenizer = (Path(model_name) / "tokenizer_config.json").is_file()
    tokenizer = AutoTokenizer.from_pretrained(
        model_name if has_tokenizer or base_name == model_name else base_name
    )
    tokenizer.padding_side = "left"

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        base_name,
        dtype=dtype,
        attn_implementation=attn_implementation,
    )
    if base_name != model_name:
        from peft import PeftModel  # only needed for adapter folders
        model = PeftModel.from_pretrained(model, model_name).merge_and_unload()
    model.to(device)
    model.eval()

    return model, tokenizer


# ---------- Prepare the prompt ----------

def build_prompt(example):
    return f"""Write a SQLite query that answers the question.

Database schema:
{example["schema"]}

Additional evidence:
{example.get("evidence") or "None"}

Question:
{example["question"]}

You may reason inside <think>...</think>.
Put your final SQL query inside <answer>...</answer>.
"""


# ---------- Generate responses ----------

def generate_responses(
    model,
    tokenizer,
    prompts,
    *,
    do_sample=False,
    temperature=0.7,
    top_p=0.95,
    seed=None,
    max_new_tokens=MAX_NEW_TOKENS,
    skip_special_tokens=True,
    chat_template_kwargs=None,
    top_k=None,
    repetition_penalty=None,
):
    """Generate one response for each prompt in a batch.

    The last three settings default to the original behaviour. The teacher
    step changes them for gpt-oss, which writes its reasoning and its final
    answer in separate channels marked by special tokens.
    """
    if not prompts:
        return []

    if seed is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

    tokenizer.padding_side = "left"

    # Render each chat independently, then pad the rendered prompts together.
    rendered_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **(chat_template_kwargs or {}),
        )
        for prompt in prompts
    ]

    inputs = tokenizer(
        rendered_prompts,
        padding=True,
        truncation=False,
        add_special_tokens=False,
        return_tensors="pt",
    ).to(model.device)

    # All output sequences begin after this padded input width.
    input_width = inputs["input_ids"].shape[1]
    context_limit = model.config.max_position_embeddings

    if input_width + max_new_tokens > context_limit:
        raise ValueError(
            f"Context overflow: {input_width} + {max_new_tokens} "
            f"> {context_limit}. No prompt was truncated."
        )

    eos_ids = model.generation_config.eos_token_id
    if eos_ids is None:
        eos_ids = tokenizer.eos_token_id

    config = GenerationConfig(
        do_sample=do_sample,
        temperature=temperature if do_sample else 1.0,
        top_p=top_p if do_sample else 1.0,
        num_beams=1,
        max_new_tokens=max_new_tokens,
        eos_token_id=eos_ids,
        pad_token_id=tokenizer.pad_token_id,
        use_cache=True,
    )

    if do_sample:
        # Unless given, sampling keeps the model's own top-k and repetition
        # penalty (what earlier sampled runs used); temperature and top-p are
        # the arguments. top_k=0 turns top-k off.
        defaults = model.generation_config
        config.top_k = defaults.top_k if top_k is None else top_k
        config.repetition_penalty = (
            defaults.repetition_penalty
            if repetition_penalty is None
            else repetition_penalty
        )

    with torch.inference_mode():
        # use_model_defaults=False: without it, transformers >= 4.50 replaces
        # every field left at the library default with the value from the
        # model's own generation_config.json. SLM-SQL ships do_sample=True,
        # temperature=0.7, top_p=0.8, so do_sample=False silently became
        # sampling, and a requested temperature or top_p of 1.0 became 0.7 or
        # 0.8. With the flag, the config above is used exactly as written.
        outputs = model.generate(
            **inputs,
            generation_config=config,
            use_model_defaults=False,
        )

    generated_rows = outputs[:, input_width:].cpu().tolist()

    if eos_ids is None:
        eos_set = set()
    elif isinstance(eos_ids, int):
        eos_set = {eos_ids}
    else:
        eos_set = set(eos_ids)

    results = []

    for tokens in generated_rows:
        # Finished rows are padded while longer rows continue generating.
        # Stop at the first EOS so padding doesn't affect diagnostics.
        eos_position = next(
            (index for index, token in enumerate(tokens) if token in eos_set),
            None,
        )

        if eos_position is not None:
            tokens = tokens[:eos_position + 1]

        response = tokenizer.decode(
            tokens,
            skip_special_tokens=skip_special_tokens,
        )

        hit_token_limit = (
            eos_position is None
            and len(tokens) >= max_new_tokens
        )

        results.append((response, hit_token_limit))

    return results


def generate_response(
    model,
    tokenizer,
    prompt,
    *,
    do_sample=False,
    temperature=0.7,
    top_p=0.95,
    seed=None,
):
    """Compatibility wrapper for one prompt."""
    return generate_responses(
        model,
        tokenizer,
        [prompt],
        do_sample=do_sample,
        temperature=temperature,
        top_p=top_p,
        seed=seed,
    )[0]


# ---------- Extract the final SQL ----------

def extract_sql(response):
    """Return the final SQL candidate from a model response, if found."""
    text = response.strip()

    # An unfinished reasoning section may contain an incomplete query.
    if "<think>" in text.lower() and "</think>" not in text.lower():
        return None

    # Prefer the content of the last <answer> block, if present.
    answers = re.findall(
        r"<answer>(.*?)</answer>",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    if answers:
        text = answers[-1].strip()

    # Collect SQL-looking fenced blocks. Use the last one because some
    # responses repeat the final query after explaining it.
    blocks = re.findall(
        r"```(?:sql|sqlite)?\s*(.*?)```",
        text,
        flags=re.DOTALL | re.IGNORECASE,
    )
    sql_blocks = [
        block.strip()
        for block in blocks
        if re.match(r"^(SELECT|WITH)\b", block.strip(), flags=re.IGNORECASE)
    ]
    if sql_blocks:
        return sql_blocks[-1]

    # Fallback for a response containing bare SQL instead of a code block.
    candidates = re.findall(
        r"(?im)^\s*((?:SELECT|WITH)\b.*)",
        text,
    )
    if candidates:
        return candidates[-1].strip()

    return None


# ---------- Run the example ----------

def main():
    model, tokenizer = load_model()
    prompt = build_prompt(EXAMPLE)

    print("\nGenerating...")
    response, hit_token_limit = generate_response(
        model, tokenizer, prompt
    )
    sql = extract_sql(response)

    print("\nFull model response:")
    print(response)

    print("\nExtracted SQL:")
    print(sql if sql is not None else "Could not extract SQL; inspect the response.")

    if hit_token_limit:
        print("\nWarning: generation reached MAX_NEW_TOKENS.")

    result = {
        "model": MODEL_NAME,
        "example": EXAMPLE,
        "prompt": prompt,
        "raw_response": response,
        "sql": sql,
        "hit_token_limit": hit_token_limit,
        "generation_settings": {
            "do_sample": False,
            "max_new_tokens": MAX_NEW_TOKENS,
        },
    }

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.write_text(
        json.dumps(result, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(f"\nSaved to {OUTPUT_PATH}")


if __name__ == "__main__":
    main()