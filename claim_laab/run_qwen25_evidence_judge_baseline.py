#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
import json
import os
import re
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoModelForCausalLM, AutoTokenizer


SUPPORTED_LABELS = {"SUPPORTED", "SUPPORT", "TRUE", "FACTUAL"}
UNSUPPORTED_LABELS = {"UNSUPPORTED", "NOT_SUPPORTED", "REFUTED", "FALSE", "HALLUCINATED"}
NEI_LABELS = {"NOT_ENOUGH_INFO", "NEI", "UNKNOWN", "INSUFFICIENT_EVIDENCE"}


QUERY_FIELDS = [
    "query", "question", "topic", "prompt", "input", "task",
]

UNIT_FIELDS = [
    "unit", "claim", "claim_text", "span", "segment", "statement",
    "sentence", "text", "target", "target_text",
]

CONTEXT_FIELDS = [
    "context", "local_context", "response", "answer", "generation",
    "model_response", "agent_answer",
]

EVIDENCE_FIELDS = [
    "evidence", "evidences", "retrieved_evidence", "wiki_evidence",
    "source", "source_context", "reference", "references", "passages",
    "compact_evidence", "evidence_text", "docs", "document",
]

LABEL_FIELDS = [
    "label", "gold", "gold_label", "y", "supported", "is_supported",
]


def ensure_dir(path: str):
    os.makedirs(path, exist_ok=True)


def read_jsonl(path: str) -> pd.DataFrame:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return pd.DataFrame(rows)


def read_table(path: str) -> pd.DataFrame:
    if path.endswith(".csv"):
        return pd.read_csv(path)
    if path.endswith(".jsonl"):
        return read_jsonl(path)
    if path.endswith(".json"):
        with open(path, "r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        return pd.DataFrame(obj["data"])
    raise ValueError(f"Unsupported input format: {path}")


def stringify_value(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and np.isnan(x):
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, list):
        parts = []
        for item in x:
            parts.append(stringify_value(item))
        return "\n".join([p for p in parts if p])
    if isinstance(x, dict):
        # Prefer common text fields.
        for k in ["text", "content", "passage", "evidence", "sentence"]:
            if k in x:
                return stringify_value(x[k])
        return json.dumps(x, ensure_ascii=False)
    return str(x)


def find_first_field(row: pd.Series, candidates: List[str]) -> str:
    for c in candidates:
        if c in row.index:
            v = stringify_value(row[c]).strip()
            if v:
                return v
    return ""


def normalize_gold_label(x, supported_label: int = 1) -> int:
    """
    Return supported label: supported=1, hallucinated/unsupported=0.
    """
    if isinstance(x, str):
        s = x.strip().upper()
        if s in SUPPORTED_LABELS:
            return 1
        if s in UNSUPPORTED_LABELS or s in NEI_LABELS:
            return 0
        if s in {"1", "SUPPORTED=1", "TRUE=1"}:
            return 1
        if s in {"0", "FALSE=0"}:
            return 0

    try:
        return 1 if int(x) == supported_label else 0
    except Exception:
        raise ValueError(f"Cannot parse gold label: {x}")


def parse_qwen_label(text: str) -> str:
    raw = text.strip()

    # JSON-style output.
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict):
            lab = str(obj.get("label", "")).strip().upper()
            lab = lab.replace(" ", "_").replace("-", "_")
            if lab in SUPPORTED_LABELS:
                return "SUPPORTED"
            if lab in UNSUPPORTED_LABELS:
                return "UNSUPPORTED"
            if lab in NEI_LABELS:
                return "NOT_ENOUGH_INFO"
    except Exception:
        pass

    upper = raw.upper()
    upper = upper.replace("-", "_")

    # Prefer exact label patterns.
    m = re.search(r'"?LABEL"?\s*[:=]\s*"?([A-Z_ ]+)"?', upper)
    if m:
        lab = m.group(1).strip().replace(" ", "_")
        if lab in SUPPORTED_LABELS:
            return "SUPPORTED"
        if lab in UNSUPPORTED_LABELS:
            return "UNSUPPORTED"
        if lab in NEI_LABELS:
            return "NOT_ENOUGH_INFO"

    # Fallback keyword matching.
    if "NOT_ENOUGH_INFO" in upper or "INSUFFICIENT" in upper:
        return "NOT_ENOUGH_INFO"
    if "UNSUPPORTED" in upper or "NOT SUPPORTED" in upper or "REFUTED" in upper:
        return "UNSUPPORTED"
    if "SUPPORTED" in upper:
        return "SUPPORTED"

    return "PARSE_ERROR"


def build_prompt(query: str, unit: str, evidence: str, context: str = "") -> List[Dict[str, str]]:
    system = (
        "You are a strict factuality evaluator. "
        "Your task is to decide whether the target unit is fully supported by the provided evidence. "
        "Use only the evidence. Do not use external knowledge."
    )

    user = f"""Given a query/topic, an optional local context, a target unit, and evidence, judge whether the target unit is supported.

Label definitions:
- SUPPORTED: the evidence fully supports the target unit.
- UNSUPPORTED: the evidence contradicts the target unit or shows it is false.
- NOT_ENOUGH_INFO: the evidence is missing, irrelevant, or insufficient to verify the target unit.

Query/Topic:
{query}

Local Context:
{context}

Target Unit:
{unit}

Evidence:
{evidence}

Return only a JSON object:
{{"label": "SUPPORTED" | "UNSUPPORTED" | "NOT_ENOUGH_INFO", "reason": "brief reason"}}
"""
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


@torch.no_grad()
def judge_one(
    model,
    tokenizer,
    query: str,
    unit: str,
    evidence: str,
    context: str,
    max_input_tokens: int,
    max_new_tokens: int,
) -> Dict[str, str]:
    messages = build_prompt(query, unit, evidence, context)

    prompt = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=max_input_tokens,
    )

    inputs = {k: v.to(model.device) for k, v in inputs.items()}

    output_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id,
    )

    gen_ids = output_ids[0][inputs["input_ids"].shape[1]:]
    output = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
    label = parse_qwen_label(output)

    return {
        "judge_raw_output": output,
        "judge_label": label,
    }


def compute_metrics(df: pd.DataFrame) -> Dict[str, float]:
    gold_supported = df["gold_supported"].astype(int).to_numpy()
    pred_supported = df["pred_supported"].astype(int).to_numpy()

    y_hallu = 1 - gold_supported
    pred_hallu = 1 - pred_supported

    macro_f1 = f1_score(y_hallu, pred_hallu, average="macro")
    hallu_f1 = f1_score(y_hallu, pred_hallu, pos_label=1)

    hallu_mask = y_hallu == 1
    miss_rate = (
        float(((pred_hallu == 0) & hallu_mask).sum() / hallu_mask.sum())
        if hallu_mask.sum() > 0 else 0.0
    )

    acc = float((gold_supported == pred_supported).mean())

    return {
        "accuracy": acc,
        "macro_f1": float(macro_f1),
        "hallu_f1": float(hallu_f1),
        "miss_rate": float(miss_rate),
        "n": int(len(df)),
        "num_hallu": int(y_hallu.sum()),
        "num_supported": int(gold_supported.sum()),
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--input", required=True, help="CSV/JSONL/JSON containing id, label, unit, evidence fields.")
    parser.add_argument("--join_jsonl", default=None, help="Optional JSONL file joined by id to add text/evidence fields.")
    parser.add_argument("--output_dir", required=True)

    parser.add_argument(
        "--model_path",
        default="local/models/Qwen/Qwen2.5-7B-Instruct",
    )
    parser.add_argument("--dataset_name", default="dataset")
    parser.add_argument("--supported_label", type=int, default=1)

    parser.add_argument("--max_input_tokens", type=int, default=8192)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--limit", type=int, default=-1)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--trust_remote_code", action="store_true")

    args = parser.parse_args()
    ensure_dir(args.output_dir)

    df = read_table(args.input)
    df["id"] = df["id"].astype(str) if "id" in df.columns else [str(i) for i in range(len(df))]

    if args.join_jsonl:
        extra = read_jsonl(args.join_jsonl)
        if "id" not in extra.columns:
            raise ValueError("--join_jsonl must contain an id column.")
        extra["id"] = extra["id"].astype(str)

        # Avoid overwriting existing columns.
        add_cols = [c for c in extra.columns if c != "id" and c not in df.columns]
        df = df.merge(extra[["id"] + add_cols], on="id", how="left")

    if args.limit > 0:
        df = df.iloc[:args.limit].copy()

    label_field = None
    for c in LABEL_FIELDS:
        if c in df.columns:
            label_field = c
            break
    if label_field is None:
        raise ValueError(f"No gold label field found. Available columns: {df.columns.tolist()}")

    df["gold_supported"] = df[label_field].apply(lambda x: normalize_gold_label(x, args.supported_label))

    pred_path = os.path.join(args.output_dir, f"{args.dataset_name}_qwen25_judge_predictions.csv")
    done_ids = set()
    rows = []

    if args.resume and os.path.exists(pred_path):
        old = pd.read_csv(pred_path)
        rows = old.to_dict("records")
        done_ids = set(old["id"].astype(str).tolist())
        print(f"[Resume] Loaded {len(done_ids)} existing predictions.")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_path,
        trust_remote_code=args.trust_remote_code,
    )

    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    dtype = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=dtype,
        device_map="auto",
        trust_remote_code=args.trust_remote_code,
    )
    model.eval()

    print("=" * 100)
    print("Qwen2.5 evidence judge baseline")
    print("Input:", args.input)
    print("Model:", args.model_path)
    print("Output:", args.output_dir)
    print("Num examples:", len(df))
    print("Columns:", df.columns.tolist())
    print("=" * 100)

    for idx, row in df.iterrows():
        ex_id = str(row["id"])
        if ex_id in done_ids:
            continue

        query = find_first_field(row, QUERY_FIELDS)
        unit = find_first_field(row, UNIT_FIELDS)
        context = find_first_field(row, CONTEXT_FIELDS)
        evidence = find_first_field(row, EVIDENCE_FIELDS)

        if not unit:
            raise ValueError(
                f"No target unit field found for id={ex_id}. "
                f"Available columns: {df.columns.tolist()}"
            )
        if not evidence:
            print(f"[Warning] Empty evidence for id={ex_id}")

        out = judge_one(
            model=model,
            tokenizer=tokenizer,
            query=query,
            unit=unit,
            evidence=evidence,
            context=context,
            max_input_tokens=args.max_input_tokens,
            max_new_tokens=args.max_new_tokens,
        )

        pred_label = out["judge_label"]
        pred_supported = 1 if pred_label == "SUPPORTED" else 0

        item = {
            "id": ex_id,
            "gold_supported": int(row["gold_supported"]),
            "pred_supported": int(pred_supported),
            "judge_label": pred_label,
            "query": query,
            "unit": unit,
            "evidence": evidence,
            "judge_raw_output": out["judge_raw_output"],
        }
        rows.append(item)

        if (len(rows) % 20) == 0:
            pd.DataFrame(rows).to_csv(pred_path, index=False)
            print(f"Saved {len(rows)} predictions to {pred_path}")

    pred_df = pd.DataFrame(rows)
    pred_df.to_csv(pred_path, index=False)
    print(f"Saved predictions: {pred_path}")

    metrics = compute_metrics(pred_df)
    metrics_path = os.path.join(args.output_dir, f"{args.dataset_name}_qwen25_judge_metrics.json")
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2)
    print(f"Saved metrics: {metrics_path}")

    summary_path = os.path.join(args.output_dir, f"{args.dataset_name}_qwen25_judge_summary.txt")
    with open(summary_path, "w", encoding="utf-8") as f:
        f.write(f"Dataset: {args.dataset_name}\n")
        f.write(f"Model: {args.model_path}\n")
        for k, v in metrics.items():
            f.write(f"{k}: {v}\n")
        f.write("\nLaTeX row:\n")
        f.write(
            f"Qwen2.5-7B Judge & 100\\% & "
            f"{metrics['macro_f1']:.3f} & {metrics['hallu_f1']:.3f} & "
            f"{metrics['miss_rate']:.3f} & -- & -- \\\\\n"
        )

    print("=" * 100)
    print(json.dumps(metrics, indent=2))
    print("LaTeX row:")
    print(
        f"Qwen2.5-7B Judge & 100\\% & "
        f"{metrics['macro_f1']:.3f} & {metrics['hallu_f1']:.3f} & "
        f"{metrics['miss_rate']:.3f} & -- & -- \\\\"
    )


if __name__ == "__main__":
    main()