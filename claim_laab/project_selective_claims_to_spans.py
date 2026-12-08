#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Project generated-response selective claim predictions to span/sentence-level localization.

Input label convention:
  supported/factual = 1
  hallucinated/unsupported = 0

For each method, a span/sentence is predicted hallucinated if any claim in that
span/sentence is predicted hallucinated. The span hallucination score is the
maximum claim-level hallucination score within the span.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, average_precision_score, f1_score, roc_auc_score


def read_table(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".csv":
        return pd.read_csv(p)
    if p.suffix.lower() in {".tsv", ".txt"}:
        return pd.read_csv(p, sep="\t")
    if p.suffix.lower() == ".jsonl":
        return pd.read_json(p, lines=True)
    if p.suffix.lower() == ".json":
        with p.open("r", encoding="utf-8") as f:
            obj = json.load(f)
        if isinstance(obj, list):
            return pd.DataFrame(obj)
        if isinstance(obj, dict):
            for k in ["data", "records", "examples", "results"]:
                if isinstance(obj.get(k), list):
                    return pd.DataFrame(obj[k])
        return pd.DataFrame(obj)
    raise ValueError(f"Unsupported file type: {path}")


def normalize_label(x) -> int:
    if pd.isna(x):
        raise ValueError("Missing label")
    if isinstance(x, (bool, np.bool_)):
        return int(x)
    if isinstance(x, (int, np.integer)) and int(x) in (0, 1):
        return int(x)
    if isinstance(x, (float, np.floating)) and float(x) in (0.0, 1.0):
        return int(x)
    s = str(x).strip().lower()
    if s in {"1", "true", "supported", "support", "factual", "correct", "entailed", "entailment", "yes"}:
        return 1
    if s in {"0", "false", "unsupported", "not_supported", "not supported", "hallucinated", "hallucination", "incorrect", "contradicted", "contradiction", "no"}:
        return 0
    raise ValueError(f"Cannot normalize label: {x!r}")


def selected_by_score(score: np.ndarray, budget: float) -> np.ndarray:
    n = len(score)
    k = min(n, max(0, int(np.floor(budget * n))))
    sel = np.zeros(n, dtype=bool)
    if k > 0:
        order = np.argsort(-score)
        sel[order[:k]] = True
    return sel


def span_metrics(span_df: pd.DataFrame) -> Dict[str, float]:
    # Supported-label view for macro/auroc; hallucination-label view for Hallu-F1/AUPR-Hallu.
    y_supported = 1 - span_df["gold_hallucination"].to_numpy(dtype=int)
    pred_supported = 1 - span_df["pred_hallucination"].to_numpy(dtype=int)
    score_supported = span_df["score_supported"].to_numpy(dtype=float)
    y_hallu = 1 - y_supported
    pred_hallu = 1 - pred_supported
    score_hallu = 1.0 - score_supported

    out: Dict[str, float] = {}
    out["Accuracy"] = accuracy_score(y_supported, pred_supported)
    out["Macro-F1"] = f1_score(y_supported, pred_supported, average="macro", zero_division=0)
    out["Hallu-F1"] = f1_score(y_hallu, pred_hallu, zero_division=0)
    denom = max(int((y_hallu == 1).sum()), 1)
    out["Miss Rate"] = int(((y_hallu == 1) & (pred_hallu == 0)).sum()) / denom
    try:
        out["AUROC"] = roc_auc_score(y_supported, score_supported)
    except ValueError:
        out["AUROC"] = np.nan
    try:
        out["AUPR-Hallu"] = average_precision_score(y_hallu, score_hallu)
    except ValueError:
        out["AUPR-Hallu"] = np.nan
    return out


def aggregate_to_spans(
    df: pd.DataFrame,
    group_cols: List[str],
    score_supported: np.ndarray,
    pred_supported: np.ndarray,
    label_col: str,
) -> pd.DataFrame:
    tmp = df[group_cols].copy()
    tmp["gold_hallucination_claim"] = 1 - df[label_col].map(normalize_label).astype(int).to_numpy()
    tmp["claim_score_hallucination"] = 1.0 - score_supported.astype(float)
    tmp["claim_score_supported"] = score_supported.astype(float)
    tmp["claim_pred_hallucination"] = 1 - pred_supported.astype(int)
    tmp["num_claims"] = 1
    tmp["num_pred_unsupported_claims"] = tmp["claim_pred_hallucination"].astype(int)
    tmp["num_gold_unsupported_claims"] = tmp["gold_hallucination_claim"].astype(int)

    agg_dict = {
        "gold_hallucination_claim": "max",
        "claim_score_hallucination": "max",
        "claim_pred_hallucination": "max",
        "num_claims": "sum",
        "num_pred_unsupported_claims": "sum",
        "num_gold_unsupported_claims": "sum",
    }
    span = tmp.groupby(group_cols, dropna=False, as_index=False).agg(agg_dict)
    span = span.rename(columns={
        "gold_hallucination_claim": "gold_hallucination",
        "claim_score_hallucination": "score_hallucination",
        "claim_pred_hallucination": "pred_hallucination",
    })
    span["score_supported"] = 1.0 - span["score_hallucination"]
    return span


def add_span_fix_break(base_span: pd.DataFrame, cur_span: pd.DataFrame, group_cols: List[str]) -> Tuple[int, int, int]:
    b = base_span[group_cols + ["gold_hallucination", "pred_hallucination"]].rename(
        columns={"pred_hallucination": "di_pred_hallucination"}
    )
    c = cur_span[group_cols + ["pred_hallucination"]].rename(
        columns={"pred_hallucination": "cur_pred_hallucination"}
    )
    m = b.merge(c, on=group_cols, how="inner")
    gold = m["gold_hallucination"].to_numpy(dtype=int)
    di_pred = m["di_pred_hallucination"].to_numpy(dtype=int)
    cur_pred = m["cur_pred_hallucination"].to_numpy(dtype=int)
    di_correct = di_pred == gold
    cur_correct = cur_pred == gold
    fix = int((~di_correct & cur_correct).sum())
    brk = int((di_correct & ~cur_correct).sum())
    return fix, brk, fix - brk


def sanitize_name(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "_", name).strip("_").lower()
    return s or "method"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", required=True, help="Claim-level merged CSV with labels, Di score, De score, and optional policy score.")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--gold_col", default="label")
    ap.add_argument("--di_score_col", default="p_i_supported")
    ap.add_argument("--de_score_col", default="p_e_supported")
    ap.add_argument("--policy_score_col", default="policy_score")
    ap.add_argument("--di_threshold", type=float, default=0.5)
    ap.add_argument("--de_threshold", type=float, default=0.91)
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--random_seeds", default="0,1,2,3,4")
    ap.add_argument("--group_cols", default="response_id,source_sentence_id,sentence", help="Comma-separated span grouping columns.")
    args = ap.parse_args()

    df = read_table(args.merged)
    group_cols = [x.strip() for x in args.group_cols.split(",") if x.strip()]
    missing = [c for c in [args.gold_col, args.di_score_col, args.de_score_col] + group_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}\nAvailable columns: {list(df.columns)}")

    df = df.copy()
    df[args.gold_col] = df[args.gold_col].map(normalize_label).astype(int)
    di_score = pd.to_numeric(df[args.di_score_col], errors="raise").to_numpy(dtype=float)
    de_score = pd.to_numeric(df[args.de_score_col], errors="raise").to_numpy(dtype=float)
    di_pred = (di_score >= args.di_threshold).astype(int)
    de_pred = (de_score >= args.de_threshold).astype(int)
    y = df[args.gold_col].to_numpy(dtype=int)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    method_spans: Dict[str, pd.DataFrame] = {}
    rows = []

    def record(method: str, rate: float, score: np.ndarray, pred: np.ndarray) -> None:
        span = aggregate_to_spans(df, group_cols, score, pred, args.gold_col)
        method_spans[method] = span
        m = span_metrics(span)
        rows.append({"Method": method, "Rate": rate, "#Spans": len(span), **m})
        span.to_csv(out_dir / f"span_predictions_{sanitize_name(method)}.csv", index=False)

    record("Raw ($D_i$) only", 0.0, di_score, di_pred)

    # Random: average metrics across seeds, and save each seed's prediction file.
    seeds = [int(x) for x in args.random_seeds.split(",") if x.strip()]
    if seeds:
        n = len(df)
        k = min(n, max(0, int(np.floor(args.budget * n))))
        metric_rows, fix_rows, break_rows, net_rows = [], [], [], []
        base_span = method_spans["Raw ($D_i$) only"]
        for seed in seeds:
            rng = np.random.default_rng(seed)
            sel = np.zeros(n, dtype=bool)
            if k > 0:
                sel[rng.permutation(n)[:k]] = True
            score = np.where(sel, de_score, di_score)
            pred = np.where(sel, de_pred, di_pred)
            span = aggregate_to_spans(df, group_cols, score, pred, args.gold_col)
            span.to_csv(out_dir / f"span_predictions_random_seed{seed}.csv", index=False)
            metric_rows.append(span_metrics(span))
            fx, br, nt = add_span_fix_break(base_span, span, group_cols)
            fix_rows.append(fx); break_rows.append(br); net_rows.append(nt)
        avg = {k2: float(np.nanmean([m[k2] for m in metric_rows])) for k2 in metric_rows[0]}
        rows.append({"Method": "Random", "Rate": args.budget, "#Spans": len(base_span), **avg,
                     "Fix": float(np.mean(fix_rows)), "Break": float(np.mean(break_rows)), "Net": float(np.mean(net_rows))})

    def record_selective(method: str, sel: np.ndarray) -> None:
        score = np.where(sel, de_score, di_score)
        pred = np.where(sel, de_pred, di_pred)
        span = aggregate_to_spans(df, group_cols, score, pred, args.gold_col)
        method_spans[method] = span
        m = span_metrics(span)
        fx, br, nt = add_span_fix_break(method_spans["Raw ($D_i$) only"], span, group_cols)
        rows.append({"Method": method, "Rate": float(sel.mean()), "#Spans": len(span), **m, "Fix": fx, "Break": br, "Net": nt})
        span.to_csv(out_dir / f"span_predictions_{sanitize_name(method)}.csv", index=False)

    record_selective("Risk", selected_by_score(1.0 - di_score, args.budget))
    record_selective("Uncertainty", selected_by_score(1.0 - np.abs(2.0 * di_score - 1.0), args.budget))

    if args.policy_score_col in df.columns:
        ps = pd.to_numeric(df[args.policy_score_col], errors="raise").to_numpy(dtype=float)
        record_selective("Learned-Benefit", selected_by_score(ps, args.budget))

    record("Full ($D_e$)", 1.0, de_score, de_pred)
    # Add fix/break for Raw and Full after Full is available.
    base_span = method_spans["Raw ($D_i$) only"]
    full_span = method_spans["Full ($D_e$)"]
    full_fix, full_break, full_net = add_span_fix_break(base_span, full_span, group_cols)

    # Fill missing fix/break for Raw and Full.
    for r in rows:
        if r["Method"] == "Raw ($D_i$) only":
            r.update({"Fix": 0, "Break": 0, "Net": 0})
        elif r["Method"] == "Full ($D_e)":
            r.update({"Fix": full_fix, "Break": full_break, "Net": full_net})
        elif r["Method"] == "Full ($D_e$)":
            r.update({"Fix": full_fix, "Break": full_break, "Net": full_net})

    order = ["Raw ($D_i$) only", "Random", "Risk", "Uncertainty", "Learned-Benefit", "Full ($D_e$)"]
    rank = {m: i for i, m in enumerate(order)}
    res = pd.DataFrame(rows).sort_values("Method", key=lambda s: s.map(lambda x: rank.get(x, 99))).reset_index(drop=True)
    res.to_csv(out_dir / "span_selective_metrics.csv", index=False)

    with (out_dir / "span_selective_latex_rows.tex").open("w", encoding="utf-8") as f:
        for _, r in res.iterrows():
            f.write(
                f"{r['Method']} & {r['Rate']*100:.1f}\\% & {int(r['#Spans'])} & "
                f"{r['Macro-F1']:.4f} & {r['Hallu-F1']:.4f} & {r['Miss Rate']:.4f} & "
                f"{r['AUROC']:.4f} & {r['AUPR-Hallu']:.4f} & "
                f"{r['Fix']:.1f} & {r['Break']:.1f} & {r['Net']:+.1f} \\\\\n"
            )

    print(f"Claim examples: {len(df)}")
    print(f"Span groups: {len(method_spans['Raw ($D_i$) only'])}")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Saved: {out_dir / 'span_selective_metrics.csv'}")
    print(f"Saved: {out_dir / 'span_selective_latex_rows.tex'}")


if __name__ == "__main__":
    main()
