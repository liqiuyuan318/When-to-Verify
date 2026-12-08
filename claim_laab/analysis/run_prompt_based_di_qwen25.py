#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Generate prompt-based no-evidence D_i predictions with Qwen2.5-Instruct.

The prompt follows the same no-evidence boundary as the supervised intrinsic
detector: it may use topic/domain, local sentence, and target claim/segment, but
it must not use retrieved evidence, references, or source documents.

The model is asked for a JSON label and confidence. The supported probability is
derived as:
  p_i_supported = confidence       if label == SUPPORTED
  p_i_supported = 1 - confidence   otherwise

Use --dry_run_prompts_only to materialize prompts without loading the LLM.
"""

import argparse
import json
import math
import os
import re
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


DEFAULT_DATASETS = {
    "FActScore": {
        "dev": "outputs/factscore_selective_all_policies_same_eval/dev/merged_di_de_predictions.csv",
        "test": "outputs/factscore_selective_all_policies_same_eval/test/merged_di_de_predictions.csv",
    },
    "FELM": {
        "dev": "outputs/outputs/felm_selective_retrieval_l00_v2/dev/merged_di_de_predictions.csv",
        "test": "outputs/outputs/felm_selective_retrieval_l00_v2/test/merged_di_de_predictions.csv",
    },
}

SUPPORTED = {"SUPPORTED", "SUPPORT", "TRUE", "FACTUAL", "YES"}
UNSUPPORTED = {
    "UNSUPPORTED",
    "NOT_SUPPORTED",
    "NOT ENOUGH INFO",
    "NOT_ENOUGH_INFO",
    "HALLUCINATED",
    "FALSE",
    "NO",
    "REFUTED",
    "UNKNOWN",
}


def safe_str(x) -> str:
    if x is None:
        return ""
    if isinstance(x, float) and math.isnan(x):
        return ""
    return str(x).strip()


def first_nonempty(row: pd.Series, keys: Iterable[str]) -> str:
    for key in keys:
        if key in row.index:
            val = safe_str(row[key])
            if val:
                return val
    return ""


def get_intrinsic_fields(row: pd.Series, dataset: str):
    topic = first_nonempty(row, ["topic", "title", "entity", "domain", "task_type"])
    sentence = first_nonempty(row, ["sentence", "source_sentence", "segment"])
    claim = first_nonempty(row, ["claim", "atomic_claim", "fact"])
    if not claim:
        claim = sentence
    return topic, sentence, claim


def build_no_evidence_messages(row: pd.Series, dataset: str) -> List[Dict[str, str]]:
    topic, sentence, claim = get_intrinsic_fields(row, dataset)

    parts = [
        "Decide whether the target statement is factually supported without using retrieved evidence, references, source documents, or web search.",
        "Use only the intrinsic content shown below.",
    ]
    if dataset:
        parts.append(f"Dataset/domain: {dataset}")
    if topic:
        parts.append(f"Topic/domain: {topic}")
    if sentence and sentence != claim:
        parts.append(f"Local sentence: {sentence}")
    parts.append(f"Target statement: {claim}")
    parts.append(
        'Return exactly one JSON object and nothing else: {"label": "SUPPORTED" or "UNSUPPORTED", "confidence": a number from 0.5 to 1.0}.'
    )

    system = (
        "You are a strict no-evidence factuality detector. "
        "Do not rely on retrieved evidence, references, source documents, or web search. "
        "If the statement appears unsupported, unverifiable, contradictory, or likely hallucinated from the intrinsic text alone, choose UNSUPPORTED. "
        "Never output markdown, HTML, XML, explanations, bullet points, or extra text."
    )
    user = "\n\n".join(parts)
    return [{"role": "system", "content": system}, {"role": "user", "content": user}]


def parse_label_and_confidence(text: str):
    raw = safe_str(text)
    label = "PARSE_ERROR"
    confidence = np.nan

    candidates = [raw]
    match = re.search(r"\{.*?\}", raw, flags=re.S)
    if match:
        candidates.insert(0, match.group(0))

    def normalize_label(lab: str) -> str:
        lab = safe_str(lab).upper()
        lab = re.sub(r"[^A-Z0-9_ ]+", "", lab)
        lab = lab.replace("-", "_").replace(" ", "_")
        lab = re.sub(r"_+", "_", lab).strip("_")
        if lab in UNSUPPORTED or lab.startswith("UNSUPPORTED") or lab.startswith("NOT_SUPPORTED"):
            return "UNSUPPORTED"
        if lab in SUPPORTED or lab.startswith("SUPPORTED"):
            return "SUPPORTED"
        return "PARSE_ERROR"

    try:
        for candidate in candidates:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                norm = {re.sub(r"[^a-z0-9]+", "", safe_str(k).lower()): v for k, v in obj.items()}
                lab = norm.get("label", norm.get("verdict", norm.get("answer", norm.get("prediction", ""))))
                conf = norm.get("confidence", norm.get("conf", norm.get("probability", np.nan)))
                parsed_label = normalize_label(lab)
                if parsed_label != "PARSE_ERROR":
                    label = parsed_label
                confidence = float(conf)
                break
    except Exception:
        pass

    upper = raw.upper().replace("-", "_")
    compact_upper = re.sub(r"[^A-Z_]+", "", upper)
    if label == "PARSE_ERROR":
        m = re.search(r'"?LABEL"?\s*[:=]\s*"?([A-Z_ ]+)"?', upper)
        if m:
            lab = m.group(1).strip().replace(" ", "_")
            if lab in SUPPORTED:
                label = "SUPPORTED"
            elif lab in UNSUPPORTED:
                label = "UNSUPPORTED"
        if label == "PARSE_ERROR" and (
            "UNSUPPORTED" in upper or "NOT_SUPPORTED" in upper or "HALLUCINATED" in upper
        ):
            label = "UNSUPPORTED"
        elif label == "PARSE_ERROR" and "SUPPORTED" in upper:
            label = "SUPPORTED"
        elif label == "PARSE_ERROR" and (
            "UNSUPPORTED" in compact_upper or "NOTSUPPORTED" in compact_upper or "HALLUCINATED" in compact_upper
        ):
            label = "UNSUPPORTED"
        elif label == "PARSE_ERROR" and "SUPPORTED" in compact_upper:
            label = "SUPPORTED"

    if not np.isfinite(confidence):
        m = re.search(r'"?CONFIDENCE"?\s*[:=]\s*([0-9]*\.?[0-9]+)', upper)
        if m:
            try:
                confidence = float(m.group(1))
            except Exception:
                confidence = np.nan
    if not np.isfinite(confidence):
        m = re.search(r"CONFIDENCE[^0-9]*([0-9][0-9!.,]*)", upper)
        if m:
            cleaned = re.sub(r"[^0-9.]", "", m.group(1))
            cleaned = cleaned.strip(".")
            try:
                confidence = float(cleaned)
            except Exception:
                confidence = np.nan

    if not np.isfinite(confidence):
        confidence = 0.75

    if confidence > 1.0:
        confidence = confidence / 100.0
    confidence = float(np.clip(confidence, 0.5, 1.0))

    if label == "SUPPORTED":
        p_supported = confidence
    elif label == "UNSUPPORTED":
        p_supported = 1.0 - confidence
    else:
        p_supported = 0.5

    return label, confidence, float(np.clip(p_supported, 1e-6, 1.0 - 1e-6))


def load_dataset_paths(path_or_json):
    if path_or_json is None:
        return DEFAULT_DATASETS
    p = Path(path_or_json)
    if p.exists():
        return json.load(p.open("r", encoding="utf-8"))
    return json.loads(path_or_json)


def load_done(path: Path):
    if not path.exists():
        return [], set()
    old = pd.read_csv(path)
    if "judge_label" in old.columns:
        old = old[old["judge_label"].astype(str) != "DRY_RUN"].copy()
    if "parse_ok" in old.columns:
        old = old[old["parse_ok"].fillna(False).astype(bool)].copy()
    if "p_i_supported" in old.columns:
        old["p_i_supported"] = pd.to_numeric(old["p_i_supported"], errors="coerce")
        old = old[old["p_i_supported"].notna()].copy()
    return old.to_dict("records"), set(old["id"].astype(str).tolist())


def render_prompts(tokenizer, messages_list, max_input_tokens):
    prompts = []
    for messages in messages_list:
        if tokenizer is None:
            prompts.append(json.dumps(messages, ensure_ascii=False))
        else:
            prompts.append(
                tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            )
    return prompts


@torch.no_grad()
def generate_batch(model, tokenizer, messages_list, max_input_tokens, max_new_tokens):
    prompts = render_prompts(tokenizer, messages_list, max_input_tokens)
    inputs = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=max_input_tokens,
    )
    inputs = {k: v.to(model.device) for k, v in inputs.items()}
    out = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        temperature=None,
        top_p=None,
        pad_token_id=tokenizer.eos_token_id,
    )
    generations = []
    input_len = inputs["input_ids"].shape[1]
    for seq in out:
        gen_ids = seq[input_len:]
        generations.append(tokenizer.decode(gen_ids, skip_special_tokens=True).strip())
    return prompts, generations


def make_base_record(row: pd.Series, dataset: str, prompt: str) -> Dict:
    topic, sentence, claim = get_intrinsic_fields(row, dataset)
    return {
        "id": safe_str(row.get("id", "")),
        "dataset": dataset,
        "label": int(row["label"]),
        "topic": topic,
        "sentence": sentence,
        "claim": claim,
        "prompt_no_evidence": prompt,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset_csvs_json", default=None)
    ap.add_argument("--output_dir", default="outputs/reviewer_extra_experiments/prompt_based_di/qwen25_no_evidence_predictions")
    ap.add_argument("--model_path", default="local/models/Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--max_input_tokens", type=int, default=2048)
    ap.add_argument("--max_new_tokens", type=int, default=64)
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--limit_per_dataset", type=int, default=-1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--trust_remote_code", action="store_true")
    ap.add_argument("--dry_run_prompts_only", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dataset_paths = load_dataset_paths(args.dataset_csvs_json)

    tokenizer = None
    model = None
    if not args.dry_run_prompts_only:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)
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
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=args.trust_remote_code)

    manifest = {
        "model_path": args.model_path,
        "max_input_tokens": args.max_input_tokens,
        "max_new_tokens": args.max_new_tokens,
        "batch_size": args.batch_size,
        "dry_run_prompts_only": args.dry_run_prompts_only,
        "datasets": dataset_paths,
        "no_evidence_boundary": "topic/domain + local sentence + target claim/segment only; no evidence/reference/source/web search",
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

    for dataset, split_paths in dataset_paths.items():
        if isinstance(split_paths, str):
            split_paths = {"test": split_paths}
        for split, csv_path in split_paths.items():
            df = pd.read_csv(csv_path)
            if args.limit_per_dataset > 0:
                df = df.iloc[: args.limit_per_dataset].copy()

            safe_name = dataset.lower().replace("-", "_")
            out_path = out_dir / f"{safe_name}_{split}_prompt_di_predictions.csv"
            rows, done = load_done(out_path) if args.resume else ([], set())
            prompt_audit_path = out_dir / f"{safe_name}_{split}_prompt_audit.jsonl"

            pending = []
            for _, row in df.iterrows():
                ex_id = safe_str(row.get("id", ""))
                if ex_id in done:
                    continue
                messages = build_no_evidence_messages(row, dataset)
                pending.append((row, messages))

            with prompt_audit_path.open("w", encoding="utf-8") as f:
                for _, row in df.iterrows():
                    messages = build_no_evidence_messages(row, dataset)
                    prompt = render_prompts(tokenizer, [messages], args.max_input_tokens)[0]
                    rec = make_base_record(row, dataset, prompt)
                    rec["split"] = split
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")

            if args.dry_run_prompts_only:
                dry_rows = []
                for row, messages in pending:
                    prompt = render_prompts(tokenizer, [messages], args.max_input_tokens)[0]
                    rec = make_base_record(row, dataset, prompt)
                    rec.update(
                        {
                            "split": split,
                            "judge_label": "DRY_RUN",
                            "judge_confidence": np.nan,
                            "p_i_supported": np.nan,
                            "h_i": np.nan,
                            "uncertainty_i": np.nan,
                            "judge_raw_output": "",
                            "parse_ok": False,
                        }
                    )
                    dry_rows.append(rec)
                pd.DataFrame(rows + dry_rows).to_csv(out_path, index=False)
                print(f"[dry-run] saved prompts/prediction skeleton: {out_path}")
                continue

            for start in range(0, len(pending), args.batch_size):
                batch = pending[start : start + args.batch_size]
                batch_rows = [x[0] for x in batch]
                messages_list = [x[1] for x in batch]
                prompts, generations = generate_batch(
                    model,
                    tokenizer,
                    messages_list,
                    args.max_input_tokens,
                    args.max_new_tokens,
                )
                for row, prompt, gen in zip(batch_rows, prompts, generations):
                    label, conf, p_supported = parse_label_and_confidence(gen)
                    rec = make_base_record(row, dataset, prompt)
                    rec.update(
                        {
                            "split": split,
                            "judge_label": label,
                            "judge_confidence": conf,
                            "p_i_supported": p_supported,
                            "h_i": 1.0 - p_supported,
                            "uncertainty_i": 1.0 - abs(2.0 * p_supported - 1.0),
                            "judge_raw_output": gen,
                            "parse_ok": label in {"SUPPORTED", "UNSUPPORTED"},
                        }
                    )
                    rows.append(rec)
                if len(rows) % 20 == 0:
                    pd.DataFrame(rows).to_csv(out_path, index=False)
                    print(f"[{dataset}/{split}] saved {len(rows)} completed rows -> {out_path}")

            pd.DataFrame(rows).to_csv(out_path, index=False)
            print(f"[{dataset}/{split}] saved final predictions: {out_path}")


if __name__ == "__main__":
    main()
