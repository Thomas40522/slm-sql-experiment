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

def load_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if device == "cuda":
        dtype = (
            torch.bfloat16
            if torch.cuda.is_bf16_supported()
            else torch.float16
        )
    else:
        dtype = torch.float32

    print(f"Loading {MODEL_NAME} on {device}...")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=dtype,
    )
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


# ---------- Generate one response ----------

def generate_response(model, tokenizer, prompt):
    messages = [
        {"role": "user", "content": prompt}
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    input_length = inputs["input_ids"].shape[1]

    # Do not silently truncate the schema or question.
    context_limit = model.config.max_position_embeddings
    if input_length + MAX_NEW_TOKENS > context_limit:
        raise ValueError("The prompt and output budget exceed the context limit.")

    # Greedy decoding is a simple default for this initial smoke test.
    # These are not claimed to be the paper's decoding settings.
    generation_config = GenerationConfig(
        do_sample=False,
        num_beams=1,
        max_new_tokens=MAX_NEW_TOKENS,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    with torch.inference_mode():
        outputs = model.generate(
            **inputs,
            generation_config=generation_config,
        )

    # Only decode newly generated tokens, excluding the input prompt.
    generated_tokens = outputs[0, input_length:]
    response = tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True,
    )

    eos_ids = generation_config.eos_token_id
    if not isinstance(eos_ids, list):
        eos_ids = [eos_ids]

    hit_token_limit = (
        len(generated_tokens) == MAX_NEW_TOKENS
        and generated_tokens[-1].item() not in eos_ids
    )

    return response, hit_token_limit


# ---------- Extract the final SQL ----------

def extract_sql(response):
    # Never extract SQL from an unfinished reasoning block.
    if "<think>" in response and "</think>" not in response:
        return None

    answer_text = response.rsplit("</think>", 1)[-1].strip()

    # Prefer the model's expected answer tags.
    answers = re.findall(
        r"<answer>(.*?)</answer>",
        answer_text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if len(answers) == 1:
        answer_text = answers[0].strip()
    elif len(answers) > 1 or "<answer>" in answer_text.lower():
        return None

    # Also accept a single SQL code block.
    blocks = re.findall(
        r"```(?:sql|sqlite)?\s*(.*?)```",
        answer_text,
        flags=re.DOTALL | re.IGNORECASE,
    )

    if len(blocks) == 1:
        answer_text = blocks[0].strip()
    elif len(blocks) > 1:
        return None

    # This extracts text; it does not validate SQL syntax or correctness.
    if re.match(r"^(SELECT|WITH)\b", answer_text, flags=re.IGNORECASE):
        return answer_text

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