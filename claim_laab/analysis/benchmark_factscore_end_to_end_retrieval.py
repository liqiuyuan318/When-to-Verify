#!/usr/bin/env python3
"""Measure actual FActScore retrieval plus frozen Di/De inference latency."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sqlite3
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "claim_laab"))
from add_wiki_evidence import (  # noqa: E402
    chunk_sentences, fetch_page_text, find_candidate_table, score_chunk,
    split_sentences, tokenize,
)
from train_baseline import claim_input_text  # noqa: E402
from train_evidence import build_evidence_input, find_best_threshold  # noqa: E402
from train_policy_targets_with_net_gain import build_model, select_threshold  # noqa: E402
from run_matched_budget_classical_l2d_cascade import (  # noqa: E402
    C_GRID, fit_frozen_ce, frozen_ce_scores,
)
from run_matched_budget_posthoc_l2d import fit_posthoc_rejector  # noqa: E402
from run_topvenue_additional_experiments import selection_summary, topk_select  # noqa: E402

DATA = Path("local/FActScore/data/claim_splits")
DB = Path("local/FActScore/enwiki-20230401.db")
BASE = ROOT / "outputs/net_gain_router_from_minimal_rerun_20260729/factscore"
DI = ROOT / "outputs/factscore_distill_sensitivity/lambda_0.0_T2.0/best_model"
DE = ROOT / "outputs/factscore_evidence_view_student/best_model"
MODES = ("Full De-only", "Di + Full De", "Uncertainty 30%",
         "Uncertainty 50%", "Uncertainty 70%", "Learned-Benefit 50%")
EXTRA_MODES = tuple(f"{name} {budget}%" for name in ("Frozen-Di L2D-CE", "Post-hoc L2D")
                    for budget in (30, 50, 70))
CACHE_MODES = ("cold_app_cache", "warm_app_cache")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


@torch.no_grad()
def infer(model, tokenizer, rows: list[dict], builder, batch_size: int,
          max_length: int, device: torch.device) -> tuple[np.ndarray, float]:
    sync(device)
    start = time.perf_counter()
    texts = [builder(row) for row in rows]
    scores = []
    for offset in range(0, len(texts), batch_size):
        encoded = tokenizer(texts[offset:offset + batch_size], padding=True,
                            truncation=True, max_length=max_length, return_tensors="pt")
        encoded = {key: value.to(device) for key, value in encoded.items()}
        scores.extend(torch.softmax(model(**encoded).logits.float(), dim=-1)[:, 1].cpu().tolist())
    sync(device)
    return np.asarray(scores, dtype=float), time.perf_counter() - start


def route_topk(scores: np.ndarray, budget: float) -> np.ndarray:
    n = len(scores)
    k = int(round(n * budget))
    selected = np.zeros(n, dtype=bool)
    selected[np.argsort(-np.asarray(scores), kind="mergesort")[:k]] = True
    return selected


def make_router(train: pd.DataFrame):
    start = time.perf_counter()
    model, numeric, categorical = build_model(train, "full", "balanced")
    features = numeric + categorical
    model.fit(train[features], train.target_verification_benefit.astype(int))
    return model, features, time.perf_counter() - start


def router_frame(reference: pd.DataFrame, actual_di_scores: np.ndarray) -> pd.DataFrame:
    if len(reference) != len(actual_di_scores):
        raise ValueError("Router/test length mismatch")
    frame = reference.copy()
    p = np.clip(np.asarray(actual_di_scores), 1e-6, 1 - 1e-6)
    frame["di_score_supported"] = p
    frame["di_score_hallucination"] = 1 - p
    frame["di_risk"] = 1 - p
    frame["di_uncertainty"] = 1 - np.abs(2 * p - 1)
    frame["di_confidence"] = np.maximum(p, 1 - p)
    frame["di_entropy"] = -(p * np.log(p) + (1 - p) * np.log(1 - p))
    return frame


def learned_scores(router, features: list[str], reference: pd.DataFrame,
                   actual_di_scores: np.ndarray) -> np.ndarray:
    return router.predict_proba(router_frame(reference, actual_di_scores)[features])[:, 1]


def fit_extra_routers(train: pd.DataFrame, dev: pd.DataFrame,
                      requested_modes: list[str], thresholds: dict) -> tuple[dict, dict]:
    need_ce = any(mode.startswith("Frozen-Di L2D-CE") for mode in requested_modes)
    need_posthoc = any(mode.startswith("Post-hoc L2D") for mode in requested_modes)
    fitted, tuning = {}, {}
    if need_ce:
        preprocessor = x_train = None
        candidates = []
        for c in C_GRID:
            params, preprocessor, features, x_train, _ = fit_frozen_ce(
                train, c, thresholds["di"], preprocessor, x_train)
            dev_scores = frozen_ce_scores(params, preprocessor, features,
                                          dev, thresholds["di"])
            mean_macro = float(np.mean([
                selection_summary(dev, topk_select(dev_scores, budget))["Macro-F1"]
                for budget in (.3, .5, .7)]))
            candidates.append((mean_macro, c, params, preprocessor, features))
        best = max(candidates, key=lambda item: item[0])
        fitted["ce"] = (best[2], best[3], best[4], thresholds["di"])
        tuning["Frozen-Di L2D-CE"] = {"selected_C": best[1],
                                     "dev_mean_macro_f1": best[0]}
    if need_posthoc:
        train = train.copy()
        train["di_pred"] = (train.di_score_supported.to_numpy(dtype=float) >= thresholds["di"]).astype(int)
        train["de_pred"] = (train.de_score_supported.to_numpy(dtype=float) >= thresholds["de"]).astype(int)
        candidates = []
        for c in C_GRID:
            model, features, _ = fit_posthoc_rejector(train, c)
            dev_scores = model.decision_function(dev[features])
            mean_macro = float(np.mean([
                selection_summary(dev, topk_select(dev_scores, budget))["Macro-F1"]
                for budget in (.3, .5, .7)]))
            candidates.append((mean_macro, c, model, features))
        best = max(candidates, key=lambda item: item[0])
        fitted["posthoc"] = (best[2], best[3])
        tuning["Post-hoc L2D"] = {"selected_C": best[1],
                                 "dev_mean_macro_f1": best[0]}
    return fitted, tuning


def page_entry(row: dict, conn: sqlite3.Connection, schema: tuple[str, str, str]) -> tuple:
    topic = row.get("topic") or row.get("title") or row.get("entity") or ""
    page = fetch_page_text(conn, topic, *schema)
    if not page:
        raise ValueError(f"Wikipedia page unavailable for {topic!r}")
    chunks = chunk_sentences(split_sentences(page), window_size=3, stride=2)
    return chunks, hashlib.sha256(page.encode("utf-8")).hexdigest()


def original_evidence(row: dict, chunks: list[str]) -> str:
    query = " ".join(str(row.get(key) or "") for key in ("topic", "question", "sentence", "claim"))
    terms = tokenize(query)
    ranked = sorted(((score_chunk(terms, chunk), chunk) for chunk in chunks),
                    key=lambda item: item[0], reverse=True)
    selected = [chunk for score, chunk in ranked[:3] if score > 0]
    if not selected:
        selected = chunks[:3]
    return "\n".join(f"[Evidence {i}] {chunk}" for i, chunk in enumerate(selected, 1))[:1800].strip()


def retrieve_selected(rows: list[dict], selected: np.ndarray, conn: sqlite3.Connection,
                      schema: tuple[str, str, str], cache: dict) -> tuple[list[dict], dict]:
    if len(rows) != len(selected):
        raise ValueError("Retrieval mask length mismatch")
    accessed_pages = set()
    misses = 0
    output = []
    for index in np.flatnonzero(selected):
        row = rows[int(index)]
        topic = row.get("topic") or row.get("title") or row.get("entity") or ""
        if topic not in cache:
            cache[topic] = page_entry(row, conn, schema)
            misses += 1
        chunks, page_hash = cache[topic]
        accessed_pages.add(page_hash)
        evidence = original_evidence(row, chunks)
        if evidence != row["evidence"]:
            raise ValueError(f"Retrieved evidence differs from original cache: {row['id']}")
        output.append(dict(row, evidence=evidence))
    return output, {"unique_wikipedia_pages": len(accessed_pages),
                    "sqlite_page_fetches": misses, "verified_evidence_rows": len(output)}


def f1_binary(y: np.ndarray, pred: np.ndarray, positive: int) -> float:
    tp = int(((y == positive) & (pred == positive)).sum())
    fp = int(((y != positive) & (pred == positive)).sum())
    fn = int(((y == positive) & (pred != positive)).sum())
    return 0.0 if 2 * tp + fp + fn == 0 else 2 * tp / (2 * tp + fp + fn)


def measure(mode: str, cache_mode: str, rows: list[dict], labels: np.ndarray,
            di_model, di_tokenizer, de_model, de_tokenizer, router, router_features,
            extra_routers,
            reference: pd.DataFrame, thresholds: dict, conn: sqlite3.Connection,
            schema: tuple[str, str, str], warm_cache: dict, device: torch.device,
            di_batch: int, de_batch: int) -> tuple[dict, pd.DataFrame]:
    sync(device)
    run_start = time.perf_counter()
    di_seconds = router_seconds = retrieval_seconds = de_seconds = 0.0
    cache = {} if cache_mode == "cold_app_cache" else dict(warm_cache)
    di_scores = None
    if mode == "Full De-only":
        selected = np.ones(len(rows), dtype=bool)
        di_pred = None
    else:
        di_scores, di_seconds = infer(di_model, di_tokenizer, rows, claim_input_text,
                                      di_batch, 256, device)
        di_pred = (di_scores >= thresholds["di"]).astype(int)
        route_start = time.perf_counter()
        if mode == "Di + Full De":
            selected = np.ones(len(rows), dtype=bool)
        elif mode.startswith("Uncertainty"):
            budget = float(mode.split()[1].rstrip("%")) / 100
            selected = route_topk(1 - np.abs(2 * di_scores - 1), budget)
        elif mode == "Learned-Benefit 50%":
            selected = route_topk(learned_scores(router, router_features, reference, di_scores), .5)
        elif mode.startswith("Frozen-Di L2D-CE"):
            params, preprocessor, features, di_threshold = extra_routers["ce"]
            score = frozen_ce_scores(params, preprocessor, features,
                                     router_frame(reference, di_scores), di_threshold)
            selected = route_topk(score, float(mode.split()[-1].rstrip("%")) / 100)
        elif mode.startswith("Post-hoc L2D"):
            model, features = extra_routers["posthoc"]
            score = model.decision_function(router_frame(reference, di_scores)[features])
            selected = route_topk(score, float(mode.split()[-1].rstrip("%")) / 100)
        else:
            raise ValueError(mode)
        router_seconds = time.perf_counter() - route_start
    retrieval_start = time.perf_counter()
    retrieved, retrieval_stats = retrieve_selected(rows, selected, conn, schema, cache)
    retrieval_seconds = time.perf_counter() - retrieval_start
    de_scores, de_seconds = infer(de_model, de_tokenizer, retrieved,
                                  build_evidence_input, de_batch, 512, device)
    de_pred = (de_scores >= thresholds["de"]).astype(int)
    final = np.empty(len(rows), dtype=int) if di_pred is None else di_pred.copy()
    final[selected] = de_pred
    sync(device)
    total_seconds = time.perf_counter() - run_start
    macro_f1 = .5 * (f1_binary(labels, final, 0) + f1_binary(labels, final, 1))
    hallu_f1 = f1_binary(labels, final, 0)
    result = {
        "method": mode, "cache_mode": cache_mode, "claims": len(rows),
        "verifier_calls": int(selected.sum()), **retrieval_stats,
        "di_seconds": di_seconds, "router_seconds": router_seconds,
        "retrieval_seconds": retrieval_seconds, "de_seconds": de_seconds,
        "total_seconds": total_seconds, "hallu_f1": hallu_f1, "macro_f1": macro_f1,
        "unaccounted_seconds": total_seconds - di_seconds - router_seconds - retrieval_seconds - de_seconds,
    }
    output = pd.DataFrame({
        "id": [row["id"] for row in rows], "label": labels,
        "selected": selected.astype(int), "di_score_supported": di_scores if di_scores is not None else np.nan,
        "di_pred": di_pred if di_pred is not None else np.nan,
        "final_pred": final,
    })
    output["de_score_supported"] = np.nan
    output.loc[selected, "de_score_supported"] = de_scores
    return result, output


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path,
                        default=ROOT / "outputs/factscore_end_to_end_retrieval_cost")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--di_batch", type=int, default=32)
    parser.add_argument("--de_batch", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--modes", nargs="+", default=list(MODES), choices=MODES + EXTRA_MODES)
    parser.add_argument("--cache_modes", nargs="+", default=list(CACHE_MODES), choices=CACHE_MODES)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows = read_jsonl(DATA / "test_with_evidence.jsonl")
    dev_rows = read_jsonl(DATA / "dev_with_evidence.jsonl")
    if len(rows) != 1300 or len(dev_rows) != 1459:
        raise ValueError("Unexpected FActScore split sizes")
    labels = np.asarray([row["label"] for row in rows], dtype=int)
    reference = pd.read_csv(BASE / "test_target_ablation_data.csv", dtype={"id": str})
    if reference.id.tolist() != [row["id"] for row in rows]:
        raise ValueError("Frozen router/test row alignment mismatch")
    train = pd.read_csv(BASE / "train_target_ablation_data.csv", dtype={"id": str})
    router, router_features, router_fit_seconds = make_router(train)
    saved_router = pd.read_csv(BASE / "verification_benefit/test_policy_scores.csv", dtype={"id": str})
    saved_router = saved_router.set_index("id").loc[reference.id, "policy_score"].to_numpy()
    router_replay_error = float(np.max(np.abs(router.predict_proba(reference[router_features])[:, 1] - saved_router)))

    device = torch.device(args.device)
    di_tokenizer = AutoTokenizer.from_pretrained(DI, use_fast=True)
    de_tokenizer = AutoTokenizer.from_pretrained(DE, use_fast=True)
    di_model = AutoModelForSequenceClassification.from_pretrained(DI).to(device).eval()
    de_model = AutoModelForSequenceClassification.from_pretrained(DE).to(device).eval()
    infer(di_model, di_tokenizer, rows[:args.di_batch], claim_input_text,
          args.di_batch, 256, device)
    infer(de_model, de_tokenizer, rows[:args.de_batch], build_evidence_input,
          args.de_batch, 512, device)

    # Development-set threshold calibration is offline and excluded from test latency.
    dev_di_scores, dev_di_seconds = infer(di_model, di_tokenizer, dev_rows,
                                           claim_input_text, args.di_batch, 256, device)
    dev_de_scores, dev_de_seconds = infer(de_model, de_tokenizer, dev_rows,
                                           build_evidence_input, args.de_batch, 512, device)
    dev_y = np.asarray([row["label"] for row in dev_rows], dtype=int)
    di_dev = pd.DataFrame({"label": dev_y, "score": dev_di_scores})
    di_threshold, _ = select_threshold(di_dev, "score", "macro_f1")
    de_threshold, _ = find_best_threshold(dev_y, dev_de_scores, "macro_f1")
    thresholds = {"di": float(di_threshold), "de": float(de_threshold)}
    dev_reference = pd.read_csv(BASE / "dev_target_ablation_data.csv", dtype={"id": str})
    if dev_reference.id.tolist() != [row["id"] for row in dev_rows]:
        raise ValueError("Frozen router/dev row alignment mismatch")
    dev_reference = router_frame(dev_reference, dev_di_scores)
    dev_reference["di_pred"] = (dev_di_scores >= di_threshold).astype(int)
    dev_reference["de_score_supported"] = dev_de_scores
    dev_reference["de_pred"] = (dev_de_scores >= de_threshold).astype(int)
    extra_routers, extra_router_tuning = fit_extra_routers(
        train, dev_reference, args.modes, thresholds)
    pd.DataFrame({"id": [row["id"] for row in dev_rows], "label": dev_y,
                  "di_score_supported": dev_di_scores, "de_score_supported": dev_de_scores}).to_csv(
        args.output_dir / "dev_calibration_scores.csv", index=False)
    print(f"Dev thresholds: Di={di_threshold:.4f}, De={de_threshold:.4f}; "
          f"router cached-score max delta={router_replay_error:.6g}", flush=True)

    conn = sqlite3.connect(f"file:{DB}?mode=ro", uri=True)
    schema = find_candidate_table(conn)
    warm_start = time.perf_counter()
    warm_cache = {}
    for row in rows:
        topic = row.get("topic") or row.get("title") or row.get("entity") or ""
        if topic not in warm_cache:
            warm_cache[topic] = page_entry(row, conn, schema)
    warm_build_seconds = time.perf_counter() - warm_start
    print(f"Prepared warm cache: {len(warm_cache)} topic keys in {warm_build_seconds:.3f}s", flush=True)

    all_runs = []
    for repeat in range(args.repeats):
        for cache_mode in args.cache_modes:
            order = list(args.modes)
            random.Random(20261025 + repeat * 7 + int(cache_mode == "warm_app_cache")).shuffle(order)
            for mode in order:
                result, predictions = measure(
                    mode, cache_mode, rows, labels, di_model, di_tokenizer,
                    de_model, de_tokenizer, router, router_features, extra_routers, reference,
                    thresholds, conn, schema, warm_cache, device, args.di_batch, args.de_batch,
                )
                result["repeat"] = repeat
                all_runs.append(result)
                if repeat == 0:
                    predictions.to_csv(
                        args.output_dir / f"predictions_{mode.lower().replace(' ', '_').replace('+', 'plus')}_{cache_mode}.csv",
                        index=False,
                    )
                pd.DataFrame(all_runs).to_csv(args.output_dir / "per_run_timings.csv", index=False)
                print(f"{cache_mode} repeat={repeat} {mode}: calls={result['verifier_calls']} "
                      f"pages={result['unique_wikipedia_pages']} retrieval={result['retrieval_seconds']:.3f}s "
                      f"Di={result['di_seconds']:.3f}s De={result['de_seconds']:.3f}s "
                      f"total={result['total_seconds']:.3f}s Hallu-F1={result['hallu_f1']:.4f}", flush=True)
    conn.close()
    runs = pd.DataFrame(all_runs)
    for (cache_mode, mode), group in runs.groupby(["cache_mode", "method"]):
        if group[["hallu_f1", "macro_f1", "verifier_calls", "unique_wikipedia_pages"]].nunique().max() != 1:
            raise ValueError(f"Nonreproducible result across repeats for {cache_mode}/{mode}")
    numeric = ["verifier_calls", "unique_wikipedia_pages", "sqlite_page_fetches",
               "di_seconds", "router_seconds", "retrieval_seconds", "de_seconds",
               "total_seconds", "hallu_f1", "macro_f1"]
    summary = runs.groupby(["cache_mode", "method"], as_index=False)[numeric].median()
    summary["repeats"] = args.repeats
    summary["speedup_vs_full_de_only"] = np.nan
    summary["speedup_vs_di_plus_full_de"] = np.nan
    for cache_mode in summary.cache_mode.unique():
        subset = summary.cache_mode.eq(cache_mode)
        full_only = summary[subset & summary.method.eq("Full De-only")].total_seconds
        di_full = summary[subset & summary.method.eq("Di + Full De")].total_seconds
        if len(full_only):
            summary.loc[subset, "speedup_vs_full_de_only"] = full_only.iloc[0] / summary.loc[subset, "total_seconds"]
        if len(di_full):
            summary.loc[subset, "speedup_vs_di_plus_full_de"] = di_full.iloc[0] / summary.loc[subset, "total_seconds"]
    summary.to_csv(args.output_dir / "summary_median.csv", index=False)
    protocol = {
        "data": str(DATA), "wikipedia_db": str(DB), "di_checkpoint": str(DI),
        "de_checkpoint": str(DE), "router_source": str(BASE), "sklearn_version": sklearn.__version__,
        "torch_version": torch.__version__, "transformers_version": __import__("transformers").__version__,
        "device": str(device), "gpu_name": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "precision": "fp32", "di_batch": args.di_batch, "de_batch": args.de_batch,
        "thresholds_from_dev": thresholds, "dev_di_inference_seconds_excluded": dev_di_seconds,
        "dev_de_inference_seconds_excluded": dev_de_seconds,
        "router_fit_seconds_excluded": router_fit_seconds,
        "router_replay_max_delta_under_current_sklearn": router_replay_error,
        "extra_router_dev_tuning": extra_router_tuning,
        "extra_router_train_target_caveat": "Saved train Di/De predictions are in-sample, not response-grouped OOF",
        "warm_page_cache_preload_seconds_excluded": warm_build_seconds,
        "warm_page_cache_topic_keys": len(warm_cache), "repeats": args.repeats,
        "included": "input serialization, tokenization, model forward, router inference, SQLite page fetch on misses, passage construction/ranking, GPU synchronization",
        "excluded": "checkpoint/model loading, JSONL/CSV loading, dev calibration, router fitting, warm-cache prefill, writing output CSVs",
        "cold_definition": "empty in-process page/chunk cache per run; page/chunk reused within run; OS filesystem/SQLite cache NOT flushed",
        "warm_definition": "page/chunk cache prefilled from all 1300 test claims before timing; prefill cost excluded",
    }
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2) + "\n", encoding="utf-8")
    print(summary.to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
