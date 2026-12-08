#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


def ensure_dir(path):
    if path:
        os.makedirs(path, exist_ok=True)


def read_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def parse_label(text: str):
    t = text.strip().lower()

    # Prefer exact early labels.
    first_line = t.splitlines()[0].strip() if t.splitlines() else t

    if re.search(r"\bunsupported\b", first_line):
        return 0, True
    if re.search(r"\bsupported\b", first_line):
        return 1, True

    # Fallback over entire output.
    if re.search(r"\bunsupported\b", t):
        return 0, True
    if re.search(r"\bsupported\b", t):
        return 1, True

    return -1, False


def build_messages(prompt):
    return [
        {
            "role": "system",
            "content": "You are a strict factuality judge. Follow the user's requested output format exactly.",
        },
        {
            "role": "user",
            "content": prompt,
        },
    ]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_jsonl", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--max_new_tokens", type=int, default=8)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_input_length", type=int, default=4096)
    parser.add_argument("--dtype", choices=["auto", "bf16", "fp16"], default="bf16")
    args = parser.parse_args()

    rows = read_jsonl(args.input_jsonl)

    dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float16 if args.dtype == "fp16" else "auto"

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_name_or_path,
        trust_remote_code=True,
        use_fast=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_name_or_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()

    outputs = []

    for start in tqdm(range(0, len(rows), args.batch_size), desc="LLM judging"):
        batch = rows[start:start + args.batch_size]

        prompts = []
        for r in batch:
            messages = build_messages(r["judge_prompt"])
            if hasattr(tokenizer, "apply_chat_template"):
                text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            else:
                text = messages[0]["content"] + "\n\n" + messages[1]["content"] + "\nAnswer:"
            prompts.append(text)

        enc = tokenizer(
            prompts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=args.max_input_length,
        ).to(model.device)

        with torch.no_grad():
            gen = model.generate(
                **enc,
                do_sample=False,
                max_new_tokens=args.max_new_tokens,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        # Decode only generated continuation.
        input_len = enc["input_ids"].shape[1]
        cont = gen[:, input_len:]
        decoded = tokenizer.batch_decode(cont, skip_special_tokens=True)

        for r, out in zip(batch, decoded):
            pred, ok = parse_label(out)
            outputs.append({
                "id": r["id"],
                "dataset": r.get("dataset", ""),
                "label": int(r["label"]),
                "llm_pred": int(pred),
                "parse_ok": bool(ok),
                "raw_output": out.strip(),
            })

    ensure_dir(os.path.dirname(args.output_csv))

    import pandas as pd
    df = pd.DataFrame(outputs)
    df.to_csv(args.output_csv, index=False)

    print("=" * 80)
    print("Saved:", args.output_csv)
    print("num rows:", len(df))
    print("parse_ok:")
    print(df["parse_ok"].value_counts(dropna=False))
    print("pred counts:")
    print(df["llm_pred"].value_counts(dropna=False))
    print("=" * 80)


if __name__ == "__main__":
    main()
