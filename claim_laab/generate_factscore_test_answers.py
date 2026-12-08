import argparse
import json
import os
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def read_jsonl(path: str) -> List[Dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: str, rows: List[Dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def unique_responses(rows: List[Dict]) -> List[Dict]:
    """
    FActScore claim_splits/test.jsonl is claim-level.
    This function recovers unique response/topic entries.
    """
    seen = set()
    out = []

    for row in rows:
        rid = str(row.get("response_id", row.get("topic", "")))
        if rid in seen:
            continue
        seen.add(rid)

        topic = row.get("topic", "")
        question = row.get("question", f"Question: Tell me a bio of {topic}.")

        out.append(
            {
                "response_id": rid,
                "topic": topic,
                "question": question,
            }
        )

    return out


def load_llm(model_name_or_path: str, device: str = "auto"):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name_or_path,
        trust_remote_code=True,
        use_fast=False,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    tokenizer.padding_side = "left"

    kwargs = {
        "trust_remote_code": True,
        "torch_dtype": torch.float16 if torch.cuda.is_available() else torch.float32,
    }

    if device == "auto":
        kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(model_name_or_path, **kwargs)

    if device != "auto":
        model.to(device)

    model.eval()
    return tokenizer, model


def model_device(model):
    device = getattr(model, "device", None)
    if device is None:
        device = next(model.parameters()).device
    return device


def build_prompt(topic: str, question: str) -> str:
    return (
        "You are a helpful assistant. Answer the user's question with a concise but informative biography.\n"
        "Write 5-8 sentences. Include concrete factual details when relevant.\n\n"
        f"{question}\n"
    )


@torch.no_grad()
def generate_batch(
    tokenizer,
    model,
    prompts: List[str],
    max_new_tokens: int,
    max_length: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
) -> List[str]:
    rendered_prompts = []

    if hasattr(tokenizer, "apply_chat_template") and tokenizer.chat_template:
        for prompt in prompts:
            messages = [{"role": "user", "content": prompt}]
            rendered = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
            rendered_prompts.append(rendered)
    else:
        rendered_prompts = prompts

    encoded = tokenizer(
        rendered_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_length,
    )
    encoded = {k: v.to(model_device(model)) for k, v in encoded.items()}

    input_len = encoded["input_ids"].shape[1]

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "do_sample": do_sample,
    }

    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    output_ids = model.generate(**encoded, **gen_kwargs)

    decoded = tokenizer.batch_decode(
        output_ids[:, input_len:],
        skip_special_tokens=True,
    )

    return [x.strip() for x in decoded]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--test_claim_path", default="local/FActScore/data/claim_splits/test.jsonl")
    parser.add_argument("--output_path", default="outputs/factscore_generated_answers/test_generated_answers.jsonl")
    parser.add_argument("--model_name_or_path", default="local/models/LLM-Research/Meta-Llama-3-8B-Instruct")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_new_tokens", type=int, default=256)
    parser.add_argument("--max_length", type=int, default=2048)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()

    rows = read_jsonl(args.test_claim_path)
    items = unique_responses(rows)

    if args.limit and args.limit > 0:
        items = items[: args.limit]

    print(f"Unique test topics/responses: {len(items)}")

    tokenizer, model = load_llm(args.model_name_or_path, args.device)

    out_rows = []

    for start in tqdm(range(0, len(items), args.batch_size), desc="generate"):
        batch = items[start : start + args.batch_size]
        prompts = [build_prompt(x["topic"], x["question"]) for x in batch]

        generations = generate_batch(
            tokenizer=tokenizer,
            model=model,
            prompts=prompts,
            max_new_tokens=args.max_new_tokens,
            max_length=args.max_length,
            temperature=args.temperature,
            top_p=args.top_p,
            do_sample=args.do_sample,
        )

        for item, prompt, answer in zip(batch, prompts, generations):
            out_rows.append(
                {
                    "response_id": item["response_id"],
                    "topic": item["topic"],
                    "question": item["question"],
                    "generation_prompt": prompt,
                    "generated_answer": answer,
                    "generator_model": args.model_name_or_path,
                }
            )

        write_jsonl(args.output_path, out_rows)

    print(f"Saved: {args.output_path}")
    print(f"Rows: {len(out_rows)}")


if __name__ == "__main__":
    main()