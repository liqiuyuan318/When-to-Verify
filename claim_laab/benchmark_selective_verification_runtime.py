#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Benchmark wall-clock efficiency of selective evidence verification.

The script measures, without including model-loading time:
  1. D_i inference on all units;
  2. routing-score construction and Top-K selection;
  3. D_e inference on either all units or the selected subset;
  4. end-to-end latency, throughput, verifier-side savings, and speedup.

Supported routing policies:
  - random
  - risk:        1 - p_i(supported)
  - uncertainty: 1 - |2 p_i(supported) - 1|
  - learned:     a fitted/loaded scikit-learn Learned-Benefit router

For exact timing, use the same text serialization as the original detector
inference. The safest option is to provide pre-built columns through
--di_text_col and --de_text_col. Otherwise, the script constructs generic
query/local/unit/evidence strings from the specified columns.

Example:
CUDA_VISIBLE_DEVICES=6 python -u benchmark_selective_verification_runtime.py \
  --input_csv /path/to/factscore_test.csv \
  --di_model_dir /path/to/di_checkpoint \
  --de_model_dir /path/to/de_checkpoint \
  --di_text_col di_input_text \
  --de_text_col de_input_text \
  --router_joblib /path/to/learned_benefit_lr.joblib \
  --budget 0.5 \
  --di_batch_size 32 \
  --de_batch_size 16 \
  --repeats 5 \
  --output_dir /path/to/runtime_results

If the LR router has not been saved, it can be fitted once outside the timed
region from an existing target-ablation CSV:
  --router_train_csv /path/to/train_target_ablation_data.csv \
  --router_target_col target_verification_benefit \
  --router_feature_set full
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import statistics
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from torch.utils.data import DataLoader, Dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
)

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


SCORE_FEATURES = [
    "di_score_supported",
    "di_score_hallucination",
    "di_risk",
    "di_uncertainty",
    "di_confidence",
    "di_entropy",
]

TEXT_FEATURES = [
    "segment_len_chars",
    "segment_len_words",
    "claim_len_words",
    "has_number",
    "has_unit",
    "has_step_marker",
    "has_modal",
    "segment_index",
]

METADATA_FEATURES = [
    "task_type",
    "domain",
    "source",
    "model",
    "quality",
]


@dataclass
class TimedRun:
    tokenize_seconds: float
    forward_seconds: float
    total_seconds: float
    peak_gpu_memory_mb: float


class TokenizedDataset(Dataset):
    def __init__(self, encodings: Dict[str, List[List[int]]]):
        self.encodings = encodings
        self.length = len(next(iter(encodings.values()))) if encodings else 0

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> Dict[str, List[int]]:
        return {key: value[idx] for key, value in self.encodings.items()}


def parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        formatter_class=argparse.ArgumentDefaultsHelpFormatter
    )
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--di_model_dir", required=True)
    ap.add_argument("--de_model_dir", required=True)

    ap.add_argument("--id_col", default="id")
    ap.add_argument("--di_text_col", default=None)
    ap.add_argument("--de_text_col", default=None)
    ap.add_argument("--query_col", default=None)
    ap.add_argument("--local_col", default=None)
    ap.add_argument("--unit_col", default=None)
    ap.add_argument("--evidence_col", default=None)

    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument(
        "--budget_rounding",
        choices=["nearest", "floor", "ceil"],
        default="nearest",
    )
    ap.add_argument(
        "--policies",
        default="random,risk,uncertainty,learned",
        help="Comma-separated policies.",
    )
    ap.add_argument("--random_seed", type=int, default=42)

    ap.add_argument("--di_batch_size", type=int, default=32)
    ap.add_argument("--de_batch_size", type=int, default=16)
    ap.add_argument("--di_max_length", type=int, default=256)
    ap.add_argument("--de_max_length", type=int, default=512)
    ap.add_argument("--positive_label_index", type=int, default=1)
    ap.add_argument("--device", default="auto")
    ap.add_argument(
        "--precision",
        choices=["fp32", "fp16", "bf16"],
        default="fp16",
    )
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--warmup_batches", type=int, default=3)
    ap.add_argument("--num_workers", type=int, default=0)

    ap.add_argument("--router_joblib", default=None)
    ap.add_argument("--router_train_csv", default=None)
    ap.add_argument(
        "--router_target_col",
        default="target_verification_benefit",
    )
    ap.add_argument(
        "--router_feature_set",
        choices=["score_only", "score_text", "full"],
        default="full",
    )
    ap.add_argument(
        "--router_class_weight",
        choices=["balanced", "none"],
        default="balanced",
    )

    ap.add_argument(
        "--local_files_only",
        action="store_true",
        help="Require all Hugging Face files to exist locally.",
    )
    return ap.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def resolve_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def resolve_dtype(precision: str, device: torch.device) -> torch.dtype:
    if precision == "fp16":
        if device.type != "cuda":
            print("[Warning] fp16 requested on CPU; using fp32 instead.")
            return torch.float32
        return torch.float16
    if precision == "bf16":
        if device.type == "cuda" and not torch.cuda.is_bf16_supported():
            print("[Warning] bf16 is unsupported on this GPU; using fp32 instead.")
            return torch.float32
        return torch.bfloat16
    return torch.float32


def read_table(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix in {".tsv", ".tab"}:
        return pd.read_csv(path, sep="\t")
    if suffix == ".jsonl":
        return pd.read_json(path, lines=True)
    return pd.read_csv(path)


def first_existing(df: pd.DataFrame, candidates: Sequence[str]) -> Optional[str]:
    for col in candidates:
        if col in df.columns:
            return col
    return None


def clean_text(value: Any) -> str:
    if value is None or (isinstance(value, float) and math.isnan(value)):
        return ""
    return str(value).strip()


def infer_input_columns(df: pd.DataFrame, args: argparse.Namespace) -> Dict[str, Optional[str]]:
    query_col = args.query_col or first_existing(
        df, ["question", "query", "prompt", "topic", "task"]
    )
    local_col = args.local_col or first_existing(
        df, ["segment", "sentence", "source_sentence", "local_sentence", "context"]
    )
    unit_col = args.unit_col or first_existing(
        df, ["claim", "atomic_claim", "span", "target", "segment", "sentence"]
    )
    evidence_col = args.evidence_col or first_existing(
        df,
        [
            "evidence",
            "retrieved_evidence",
            "source_evidence",
            "reference_context",
            "passages",
            "document",
            "context_evidence",
        ],
    )
    return {
        "query_col": query_col,
        "local_col": local_col,
        "unit_col": unit_col,
        "evidence_col": evidence_col,
    }


def build_input_texts(
    df: pd.DataFrame,
    text_col: Optional[str],
    mode: str,
    columns: Dict[str, Optional[str]],
) -> List[str]:
    if text_col:
        if text_col not in df.columns:
            raise ValueError(f"Requested {mode} text column not found: {text_col}")
        texts = df[text_col].fillna("").astype(str).tolist()
        empty = sum(not t.strip() for t in texts)
        if empty:
            raise ValueError(f"{mode}: {empty}/{len(texts)} rows have empty input text")
        return texts

    unit_col = columns["unit_col"]
    if unit_col is None:
        raise ValueError(
            f"Cannot infer a target-unit column for {mode}. "
            "Pass --unit_col or a pre-built --di_text_col/--de_text_col."
        )
    if mode == "D_e" and columns["evidence_col"] is None:
        raise ValueError(
            "Cannot infer an evidence column for D_e. Pass --evidence_col "
            "or a pre-built --de_text_col."
        )

    texts: List[str] = []
    for _, row in df.iterrows():
        parts: List[str] = []
        query_col = columns["query_col"]
        local_col = columns["local_col"]
        evidence_col = columns["evidence_col"]

        if query_col:
            query = clean_text(row.get(query_col))
            if query:
                parts.append(f"Query: {query}")
        if local_col and local_col != unit_col:
            local = clean_text(row.get(local_col))
            if local:
                parts.append(f"Local context: {local}")

        unit = clean_text(row.get(unit_col))
        if not unit:
            raise ValueError(f"{mode}: encountered an empty target unit")
        parts.append(f"Target unit: {unit}")

        if mode == "D_e":
            evidence = clean_text(row.get(evidence_col))
            if not evidence:
                raise ValueError("D_e: encountered an empty evidence field")
            parts.append(f"Evidence: {evidence}")

        texts.append("\n".join(parts))
    return texts


def add_router_features(df: pd.DataFrame, di_scores: np.ndarray) -> pd.DataFrame:
    if len(df) != len(di_scores):
        raise ValueError("Router dataframe and D_i scores have different lengths")
    out = df.copy()
    p = np.clip(np.asarray(di_scores, dtype=float), 1e-6, 1.0 - 1e-6)
    out["di_score_supported"] = p
    out["di_score_hallucination"] = 1.0 - p
    out["di_risk"] = 1.0 - p
    out["di_uncertainty"] = 1.0 - np.abs(2.0 * p - 1.0)
    out["di_confidence"] = np.maximum(p, 1.0 - p)
    out["di_entropy"] = -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))

    text_col = first_existing(
        out, ["segment", "claim", "sentence", "source_sentence", "span", "target"]
    )
    if text_col is None:
        text = pd.Series([""] * len(out), index=out.index)
    else:
        text = out[text_col].fillna("").astype(str)
    claim_col = first_existing(out, ["claim", "atomic_claim", "target", "span"])
    claim = out[claim_col].fillna("").astype(str) if claim_col else text

    out["segment_len_chars"] = text.str.len()
    out["segment_len_words"] = text.str.split().map(len)
    out["claim_len_words"] = claim.str.split().map(len)
    out["has_number"] = text.str.contains(r"\d", regex=True).astype(int)
    out["has_unit"] = text.str.contains(
        r"\b(?:minutes?|hours?|seconds?|degrees?|percent|%|cups?|pounds?|kg|cm|mm|miles?)\b",
        case=False,
        regex=True,
    ).astype(int)
    out["has_step_marker"] = text.str.contains(
        r"^\s*\d+[\.\)]|step\s+\d+", case=False, regex=True
    ).astype(int)
    out["has_modal"] = text.str.contains(
        r"\b(?:should|must|need|needs|can|could|may|might|typically|usually|about|approximately)\b",
        case=False,
        regex=True,
    ).astype(int)

    id_col = first_existing(out, ["id", "sample_id", "unit_id"])
    if id_col:
        out["segment_index"] = pd.to_numeric(
            out[id_col].astype(str).str.split(":").str[-1], errors="coerce"
        ).fillna(0)
    else:
        out["segment_index"] = 0
    return out


def get_router_columns(df: pd.DataFrame, feature_set: str) -> Tuple[List[str], List[str]]:
    if feature_set == "score_only":
        numeric = SCORE_FEATURES
        categorical: List[str] = []
    elif feature_set == "score_text":
        numeric = SCORE_FEATURES + TEXT_FEATURES
        categorical = []
    elif feature_set == "full":
        numeric = SCORE_FEATURES + TEXT_FEATURES
        categorical = METADATA_FEATURES
    else:
        raise ValueError(feature_set)
    numeric = [c for c in numeric if c in df.columns]
    categorical = [c for c in categorical if c in df.columns]
    if not numeric and not categorical:
        raise ValueError("No valid Learned-Benefit router features were found")
    return numeric, categorical


def fit_lr_router(
    train_df: pd.DataFrame,
    feature_set: str,
    target_col: str,
    class_weight: str,
) -> Pipeline:
    if target_col not in train_df.columns:
        raise ValueError(f"Router training data is missing {target_col}")
    # The training CSV is expected to already contain OOF D_i-derived scores.
    if "di_score_supported" not in train_df.columns:
        raise ValueError(
            "Router training CSV must contain di_score_supported. "
            "Use the existing target-ablation/OOF training data."
        )
    train_df = add_router_features(
        train_df,
        train_df["di_score_supported"].astype(float).to_numpy(),
    )
    numeric, categorical = get_router_columns(train_df, feature_set)
    transformers = []
    if numeric:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                numeric,
            )
        )
    if categorical:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        ("onehot", OneHotEncoder(handle_unknown="ignore")),
                    ]
                ),
                categorical,
            )
        )
    model = Pipeline(
        [
            ("features", ColumnTransformer(transformers=transformers)),
            (
                "clf",
                LogisticRegression(
                    max_iter=2000,
                    solver="lbfgs",
                    class_weight="balanced" if class_weight == "balanced" else None,
                ),
            ),
        ]
    )
    model.fit(train_df, train_df[target_col].astype(int).to_numpy())
    return model


def load_or_fit_router(args: argparse.Namespace) -> Optional[Any]:
    if args.router_joblib:
        print(f"Loading Learned-Benefit router: {args.router_joblib}")
        return joblib.load(args.router_joblib)
    if args.router_train_csv:
        print(f"Fitting Learned-Benefit LR router from: {args.router_train_csv}")
        train_df = read_table(args.router_train_csv)
        return fit_lr_router(
            train_df,
            args.router_feature_set,
            args.router_target_col,
            args.router_class_weight,
        )
    return None


def load_model_and_tokenizer(
    model_dir: str,
    device: torch.device,
    dtype: torch.dtype,
    local_files_only: bool,
) -> Tuple[Any, Any, float]:
    start = time.perf_counter()
    tokenizer = AutoTokenizer.from_pretrained(
        model_dir,
        use_fast=True,
        local_files_only=local_files_only,
    )
    kwargs: Dict[str, Any] = {"local_files_only": local_files_only}
    if device.type == "cuda" and dtype in {torch.float16, torch.bfloat16}:
        kwargs["torch_dtype"] = dtype
    model = AutoModelForSequenceClassification.from_pretrained(model_dir, **kwargs)
    model.to(device)
    model.eval()
    synchronize(device)
    return tokenizer, model, time.perf_counter() - start


def logits_to_supported_probability(
    logits: torch.Tensor, positive_label_index: int
) -> torch.Tensor:
    if logits.ndim == 1 or logits.shape[-1] == 1:
        return torch.sigmoid(logits.reshape(-1))
    if positive_label_index < 0 or positive_label_index >= logits.shape[-1]:
        raise ValueError(
            f"positive_label_index={positive_label_index} is invalid for logits "
            f"with shape {tuple(logits.shape)}"
        )
    return torch.softmax(logits, dim=-1)[:, positive_label_index]


def warmup_model(
    texts: Sequence[str],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    dtype: torch.dtype,
    max_length: int,
    batch_size: int,
    warmup_batches: int,
) -> None:
    if not texts or warmup_batches <= 0:
        return
    sample_count = min(len(texts), batch_size * warmup_batches)
    enc = tokenizer(
        list(texts[:sample_count]),
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt",
    )
    batches = math.ceil(sample_count / batch_size)
    with torch.inference_mode():
        for b in range(min(batches, warmup_batches)):
            lo = b * batch_size
            hi = min((b + 1) * batch_size, sample_count)
            batch = {k: v[lo:hi].to(device) for k, v in enc.items()}
            autocast_enabled = device.type == "cuda" and dtype in {
                torch.float16,
                torch.bfloat16,
            }
            with torch.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=autocast_enabled,
            ):
                _ = model(**batch).logits
    synchronize(device)


def run_model_once(
    texts: Sequence[str],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    dtype: torch.dtype,
    max_length: int,
    batch_size: int,
    positive_label_index: int,
    num_workers: int,
) -> Tuple[np.ndarray, TimedRun]:
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
    synchronize(device)

    t0 = time.perf_counter()
    encodings = tokenizer(
        list(texts),
        truncation=True,
        max_length=max_length,
        padding=False,
    )
    tokenize_seconds = time.perf_counter() - t0

    dataset = TokenizedDataset(encodings)
    collator = DataCollatorWithPadding(tokenizer=tokenizer, return_tensors="pt")
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        collate_fn=collator,
        pin_memory=(device.type == "cuda"),
    )

    probs: List[np.ndarray] = []
    synchronize(device)
    t1 = time.perf_counter()
    autocast_enabled = device.type == "cuda" and dtype in {
        torch.float16,
        torch.bfloat16,
    }
    with torch.inference_mode():
        for batch in loader:
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            with torch.autocast(
                device_type=device.type,
                dtype=dtype,
                enabled=autocast_enabled,
            ):
                logits = model(**batch).logits
                p = logits_to_supported_probability(logits, positive_label_index)
            probs.append(p.float().cpu().numpy())
    synchronize(device)
    forward_seconds = time.perf_counter() - t1
    total_seconds = tokenize_seconds + forward_seconds
    peak = (
        torch.cuda.max_memory_allocated(device) / (1024.0**2)
        if device.type == "cuda"
        else 0.0
    )
    return np.concatenate(probs) if probs else np.empty(0), TimedRun(
        tokenize_seconds=tokenize_seconds,
        forward_seconds=forward_seconds,
        total_seconds=total_seconds,
        peak_gpu_memory_mb=peak,
    )


def benchmark_model(
    texts: Sequence[str],
    tokenizer: Any,
    model: Any,
    device: torch.device,
    dtype: torch.dtype,
    max_length: int,
    batch_size: int,
    positive_label_index: int,
    repeats: int,
    warmup_batches: int,
    num_workers: int,
) -> Tuple[np.ndarray, List[TimedRun]]:
    warmup_model(
        texts,
        tokenizer,
        model,
        device,
        dtype,
        max_length,
        batch_size,
        warmup_batches,
    )
    scores: Optional[np.ndarray] = None
    runs: List[TimedRun] = []
    for _ in range(repeats):
        current_scores, run = run_model_once(
            texts,
            tokenizer,
            model,
            device,
            dtype,
            max_length,
            batch_size,
            positive_label_index,
            num_workers,
        )
        if scores is None:
            scores = current_scores
        elif not np.allclose(scores, current_scores, atol=1e-5, rtol=1e-4):
            print("[Warning] Scores differ slightly across repeated inference runs.")
        runs.append(run)
    assert scores is not None
    return scores, runs


def median_run(runs: Sequence[TimedRun]) -> TimedRun:
    return TimedRun(
        tokenize_seconds=statistics.median(r.tokenize_seconds for r in runs),
        forward_seconds=statistics.median(r.forward_seconds for r in runs),
        total_seconds=statistics.median(r.total_seconds for r in runs),
        peak_gpu_memory_mb=max(r.peak_gpu_memory_mb for r in runs),
    )


def compute_k(n: int, budget: float, rounding: str) -> int:
    raw = n * budget
    if rounding == "floor":
        k = math.floor(raw)
    elif rounding == "ceil":
        k = math.ceil(raw)
    else:
        k = math.floor(raw + 0.5)
    return max(0, min(int(k), n))


def time_router(
    policy: str,
    df: pd.DataFrame,
    di_scores: np.ndarray,
    k: int,
    repeats: int,
    seed: int,
    learned_router: Optional[Any],
) -> Tuple[np.ndarray, np.ndarray, List[float]]:
    selected: Optional[np.ndarray] = None
    routing_scores: Optional[np.ndarray] = None
    times: List[float] = []
    for repeat in range(repeats):
        t0 = time.perf_counter()
        if policy == "random":
            rng = np.random.default_rng(seed + repeat)
            score = rng.random(len(df))
        elif policy == "risk":
            score = 1.0 - di_scores
        elif policy == "uncertainty":
            score = 1.0 - np.abs(2.0 * di_scores - 1.0)
        elif policy == "learned":
            if learned_router is None:
                raise ValueError(
                    "Policy 'learned' requested without --router_joblib or "
                    "--router_train_csv"
                )
            features = add_router_features(df, di_scores)
            score = learned_router.predict_proba(features)[:, 1]
        else:
            raise ValueError(f"Unsupported policy: {policy}")

        # argpartition is O(N) and avoids sorting the full set.
        if k == 0:
            idx = np.empty(0, dtype=int)
        elif k == len(df):
            idx = np.arange(len(df), dtype=int)
        else:
            idx = np.argpartition(-score, k - 1)[:k]
            # Stable descending order is useful when saving selected IDs.
            idx = idx[np.argsort(-score[idx], kind="mergesort")]
        times.append(time.perf_counter() - t0)
        if selected is None:
            selected = idx
            routing_scores = np.asarray(score, dtype=float)
    assert selected is not None and routing_scores is not None
    return selected, routing_scores, times


def safe_speedup(baseline: float, value: float) -> float:
    return baseline / value if value > 0 else float("inf")


def write_latex_rows(df: pd.DataFrame, path: Path) -> None:
    lines = []
    for _, row in df.iterrows():
        lines.append(
            f"{row['method']} & {int(row['selected'])}/{int(row['num_examples'])} "
            f"& {row['end_to_end_seconds']:.4f} "
            f"& {row['ms_per_unit']:.3f} "
            f"& {row['throughput_units_per_second']:.2f} "
            f"& {row['speedup_vs_full_framework']:.2f}$\\times$ \\\\"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    if not 0.0 <= args.budget <= 1.0:
        raise ValueError("--budget must be in [0, 1]")
    if args.repeats < 1:
        raise ValueError("--repeats must be >= 1")

    set_seed(args.random_seed)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)
    dtype = resolve_dtype(args.precision, device)

    df = read_table(args.input_csv).reset_index(drop=True)
    if args.id_col not in df.columns:
        df[args.id_col] = np.arange(len(df)).astype(str)
    else:
        df[args.id_col] = df[args.id_col].astype(str)
    if len(df) == 0:
        raise ValueError("Input dataset is empty")

    columns = infer_input_columns(df, args)
    print("Resolved input columns:", json.dumps(columns, ensure_ascii=False))
    di_texts = build_input_texts(df, args.di_text_col, "D_i", columns)
    de_texts = build_input_texts(df, args.de_text_col, "D_e", columns)
    learned_router = load_or_fit_router(args)

    print(f"Device={device}, dtype={dtype}, examples={len(df)}")

    # D_i on every unit.
    di_tokenizer, di_model, di_load_seconds = load_model_and_tokenizer(
        args.di_model_dir,
        device,
        dtype,
        args.local_files_only,
    )
    di_scores, di_runs = benchmark_model(
        di_texts,
        di_tokenizer,
        di_model,
        device,
        dtype,
        args.di_max_length,
        args.di_batch_size,
        args.positive_label_index,
        args.repeats,
        args.warmup_batches,
        args.num_workers,
    )
    di_med = median_run(di_runs)
    del di_model, di_tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    policies = [p.strip() for p in args.policies.split(",") if p.strip()]
    if "learned" in policies and learned_router is None:
        print("[Warning] Skipping learned policy because no LR router was supplied.")
        policies = [p for p in policies if p != "learned"]

    k = compute_k(len(df), args.budget, args.budget_rounding)
    policy_data: Dict[str, Dict[str, Any]] = {}
    for policy in policies:
        selected_idx, router_scores, router_times = time_router(
            policy,
            df,
            di_scores,
            k,
            args.repeats,
            args.random_seed,
            learned_router,
        )
        policy_data[policy] = {
            "selected_idx": selected_idx,
            "routing_scores": router_scores,
            "router_times": router_times,
        }

    # D_e on the full set and each policy-specific selected subset.
    de_tokenizer, de_model, de_load_seconds = load_model_and_tokenizer(
        args.de_model_dir,
        device,
        dtype,
        args.local_files_only,
    )
    full_de_scores, full_de_runs = benchmark_model(
        de_texts,
        de_tokenizer,
        de_model,
        device,
        dtype,
        args.de_max_length,
        args.de_batch_size,
        args.positive_label_index,
        args.repeats,
        args.warmup_batches,
        args.num_workers,
    )
    full_de_med = median_run(full_de_runs)

    for policy, data in policy_data.items():
        idx = data["selected_idx"]
        selected_texts = [de_texts[i] for i in idx]
        if len(selected_texts) == 0:
            data["de_scores"] = np.empty(0)
            data["de_runs"] = [TimedRun(0.0, 0.0, 0.0, 0.0)] * args.repeats
        else:
            data["de_scores"], data["de_runs"] = benchmark_model(
                selected_texts,
                de_tokenizer,
                de_model,
                device,
                dtype,
                args.de_max_length,
                args.de_batch_size,
                args.positive_label_index,
                args.repeats,
                args.warmup_batches,
                args.num_workers,
            )

    del de_model, de_tokenizer
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    n = len(df)
    full_framework_seconds = di_med.total_seconds + full_de_med.total_seconds
    rows: List[Dict[str, Any]] = []

    rows.append(
        {
            "method": "Raw D_i",
            "num_examples": n,
            "selected": 0,
            "rate": 0.0,
            "di_seconds": di_med.total_seconds,
            "router_seconds": 0.0,
            "de_seconds": 0.0,
            "end_to_end_seconds": di_med.total_seconds,
            "ms_per_unit": 1000.0 * di_med.total_seconds / n,
            "throughput_units_per_second": n / di_med.total_seconds,
            "verifier_side_speedup": float("nan"),
            "speedup_vs_full_framework": safe_speedup(
                full_framework_seconds, di_med.total_seconds
            ),
            "speedup_vs_direct_full_de": safe_speedup(
                full_de_med.total_seconds, di_med.total_seconds
            ),
            "peak_gpu_memory_mb": di_med.peak_gpu_memory_mb,
        }
    )
    rows.append(
        {
            "method": "Full D_e (direct)",
            "num_examples": n,
            "selected": n,
            "rate": 1.0,
            "di_seconds": 0.0,
            "router_seconds": 0.0,
            "de_seconds": full_de_med.total_seconds,
            "end_to_end_seconds": full_de_med.total_seconds,
            "ms_per_unit": 1000.0 * full_de_med.total_seconds / n,
            "throughput_units_per_second": n / full_de_med.total_seconds,
            "verifier_side_speedup": 1.0,
            "speedup_vs_full_framework": safe_speedup(
                full_framework_seconds, full_de_med.total_seconds
            ),
            "speedup_vs_direct_full_de": 1.0,
            "peak_gpu_memory_mb": full_de_med.peak_gpu_memory_mb,
        }
    )
    rows.append(
        {
            "method": "Full D_e (framework)",
            "num_examples": n,
            "selected": n,
            "rate": 1.0,
            "di_seconds": di_med.total_seconds,
            "router_seconds": 0.0,
            "de_seconds": full_de_med.total_seconds,
            "end_to_end_seconds": full_framework_seconds,
            "ms_per_unit": 1000.0 * full_framework_seconds / n,
            "throughput_units_per_second": n / full_framework_seconds,
            "verifier_side_speedup": 1.0,
            "speedup_vs_full_framework": 1.0,
            "speedup_vs_direct_full_de": safe_speedup(
                full_de_med.total_seconds, full_framework_seconds
            ),
            "peak_gpu_memory_mb": max(
                di_med.peak_gpu_memory_mb, full_de_med.peak_gpu_memory_mb
            ),
        }
    )

    for policy, data in policy_data.items():
        de_med = median_run(data["de_runs"])
        router_seconds = statistics.median(data["router_times"])
        total = di_med.total_seconds + router_seconds + de_med.total_seconds
        rows.append(
            {
                "method": policy.capitalize(),
                "num_examples": n,
                "selected": len(data["selected_idx"]),
                "rate": len(data["selected_idx"]) / n,
                "di_seconds": di_med.total_seconds,
                "router_seconds": router_seconds,
                "de_seconds": de_med.total_seconds,
                "end_to_end_seconds": total,
                "ms_per_unit": 1000.0 * total / n,
                "throughput_units_per_second": n / total,
                "verifier_side_speedup": safe_speedup(
                    full_de_med.total_seconds, de_med.total_seconds
                ),
                "speedup_vs_full_framework": safe_speedup(
                    full_framework_seconds, total
                ),
                "speedup_vs_direct_full_de": safe_speedup(
                    full_de_med.total_seconds, total
                ),
                "peak_gpu_memory_mb": max(
                    di_med.peak_gpu_memory_mb, de_med.peak_gpu_memory_mb
                ),
            }
        )

        selected_df = pd.DataFrame(
            {
                args.id_col: df.iloc[data["selected_idx"]][args.id_col].to_numpy(),
                "routing_score": data["routing_scores"][data["selected_idx"]],
            }
        )
        selected_df.to_csv(out_dir / f"selected_{policy}.csv", index=False)

    summary = pd.DataFrame(rows)
    summary.to_csv(out_dir / "runtime_summary.csv", index=False)
    write_latex_rows(summary, out_dir / "runtime_latex_rows.tex")

    raw = {
        "args": vars(args),
        "resolved_columns": columns,
        "hardware": {
            "device": str(device),
            "gpu_name": torch.cuda.get_device_name(device)
            if device.type == "cuda"
            else None,
            "torch_version": torch.__version__,
        },
        "model_loading_seconds_excluded": {
            "D_i": di_load_seconds,
            "D_e": de_load_seconds,
        },
        "D_i_runs": [asdict(r) for r in di_runs],
        "Full_D_e_runs": [asdict(r) for r in full_de_runs],
        "policies": {
            policy: {
                "router_seconds": data["router_times"],
                "D_e_runs": [asdict(r) for r in data["de_runs"]],
                "selected": int(len(data["selected_idx"])),
            }
            for policy, data in policy_data.items()
        },
    }
    (out_dir / "runtime_raw.json").write_text(
        json.dumps(raw, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    np.save(out_dir / "di_scores.npy", di_scores)
    np.save(out_dir / "full_de_scores.npy", full_de_scores)

    print("\nRuntime summary (median over repeats; model loading excluded):")
    print(summary.to_string(index=False))
    print(f"\nSaved results to: {out_dir}")
    print(
        "Important: report both Full D_e (direct) and Full D_e (framework). "
        "The latter includes the constant D_i pass and is the primary "
        "end-to-end comparison for selective routing."
    )


if __name__ == "__main__":
    main()
