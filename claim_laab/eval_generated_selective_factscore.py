#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Evaluate Di / router / selective De on generated-response FActScore-style claims.

This script assumes the generated-response pipeline has produced aligned claim-level
examples with silver labels, and that Di/De predictions are available for the same
claim ids (or in the same row order).

It reports Raw Di, Random, Risk, Uncertainty, Learned-Benefit (if policy scores are
provided), and Full De. It can also optionally aggregate claim predictions to spans.

Label convention: supported/factual = 1, hallucinated/unsupported = 0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

ID_CANDS = ["id", "claim_id", "fact_id", "unit_id", "example_id", "sample_id", "idx"]
LABEL_CANDS = ["label", "gold_label", "claim_label", "silver_label", "y", "target"]
DI_SCORE_CANDS = ["di_score_supported", "p_i_supported", "score_supported", "score_positive", "p_i", "prob_supported"]
DE_SCORE_CANDS = ["de_score_supported", "p_e_supported", "de_student_score_supported", "score_supported", "score_positive", "p_e", "prob_supported"]
DI_PRED_CANDS = ["di_prediction", "di_pred", "prediction", "pred_label", "yhat_i"]
DE_PRED_CANDS = ["de_prediction", "de_pred", "de_student_prediction", "prediction", "pred_label", "yhat_e"]
POLICY_CANDS = ["policy_score", "router_score", "routing_score", "learned_benefit_score", "benefit_score", "score"]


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
                if k in obj and isinstance(obj[k], list):
                    return pd.DataFrame(obj[k])
        return pd.DataFrame(obj)
    raise ValueError(f"Unsupported file type: {path}")


def find_col(df: pd.DataFrame, explicit: Optional[str], cands: List[str], role: str, required: bool = True) -> Optional[str]:
    if explicit:
        if explicit not in df.columns:
            raise ValueError(f"Column {explicit!r} for {role} not found. Available: {list(df.columns)}")
        return explicit
    lower = {c.lower(): c for c in df.columns}
    for c in cands:
        if c.lower() in lower:
            return lower[c.lower()]
    if required:
        raise ValueError(f"Cannot infer {role}. Available columns: {list(df.columns)}")
    return None


def normalize_label(x) -> int:
    if pd.isna(x):
        raise ValueError("Missing label")
    if isinstance(x, (bool, np.bool_)):
        return int(x)
    if isinstance(x, (int, np.integer)):
        if int(x) in (0, 1):
            return int(x)
    if isinstance(x, (float, np.floating)):
        if float(x) in (0.0, 1.0):
            return int(x)
    s = str(x).strip().lower()
    if s in {"1", "true", "supported", "support", "factual", "correct", "entailed", "entailment", "yes"}:
        return 1
    if s in {"0", "false", "unsupported", "not_supported", "not supported", "hallucinated", "hallucination", "incorrect", "contradicted", "contradiction", "no"}:
        return 0
    raise ValueError(f"Cannot normalize label: {x!r}")


def ensure_id(df: pd.DataFrame, id_col: Optional[str]) -> Tuple[pd.DataFrame, str]:
    df = df.copy()
    col = find_col(df, id_col, ID_CANDS, "id", required=False)
    if col is None:
        col = "__row_id__"
        df[col] = np.arange(len(df))
    return df, col


def pred_from_score_or_col(df: pd.DataFrame, score_col: Optional[str], pred_col: Optional[str], score_cands: List[str], pred_cands: List[str], threshold: float, role: str) -> Tuple[pd.Series, pd.Series]:
    score_name = find_col(df, score_col, score_cands, f"{role} supported score", required=True)
    score = pd.to_numeric(df[score_name], errors="raise")
    pred_name = find_col(df, pred_col, pred_cands, f"{role} prediction", required=False)
    if pred_name is None:
        pred = (score >= threshold).astype(int)
    else:
        pred = df[pred_name].map(normalize_label).astype(int)
    return score, pred


def load_inputs(args) -> pd.DataFrame:
    # Case A: one merged file already contains gold, Di, De, maybe policy score.
    if args.merged:
        df = read_table(args.merged)
        df, idc = ensure_id(df, args.id_col)
        ycol = find_col(df, args.gold_col, LABEL_CANDS, "gold/silver label")
        di_score, di_pred = pred_from_score_or_col(df, args.di_score_col, args.di_pred_col, DI_SCORE_CANDS, DI_PRED_CANDS, args.di_threshold, "Di")
        de_score, de_pred = pred_from_score_or_col(df, args.de_score_col, args.de_pred_col, DE_SCORE_CANDS, DE_PRED_CANDS, args.de_threshold, "De")
        out = pd.DataFrame({"id": df[idc], "gold": df[ycol].map(normalize_label).astype(int), "di_score": di_score, "di_pred": di_pred, "de_score": de_score, "de_pred": de_pred})
        pcol = find_col(df, args.policy_score_col, POLICY_CANDS, "policy score", required=False)
        if pcol:
            out["policy_score"] = pd.to_numeric(df[pcol], errors="raise")
        return out.dropna()

    # Case B: separate gold/silver, Di, De files.
    if not (args.gold and args.di and args.de):
        raise SystemExit("Use either --merged FILE or --gold FILE --di FILE --de FILE.")

    g, gid = ensure_id(read_table(args.gold), args.id_col)
    dfi, iid = ensure_id(read_table(args.di), args.id_col)
    dfe, eid = ensure_id(read_table(args.de), args.id_col)
    ycol = find_col(g, args.gold_col, LABEL_CANDS, "gold/silver label")

    di_score, di_pred = pred_from_score_or_col(dfi, args.di_score_col, args.di_pred_col, DI_SCORE_CANDS, DI_PRED_CANDS, args.di_threshold, "Di")
    de_score, de_pred = pred_from_score_or_col(dfe, args.de_score_col, args.de_pred_col, DE_SCORE_CANDS, DE_PRED_CANDS, args.de_threshold, "De")

    base = g[[gid, ycol]].rename(columns={gid: "id", ycol: "gold"})
    di_part = pd.DataFrame({"id": dfi[iid], "di_score": di_score, "di_pred": di_pred})
    de_part = pd.DataFrame({"id": dfe[eid], "de_score": de_score, "de_pred": de_pred})
    out = base.merge(di_part, on="id", how="inner").merge(de_part, on="id", how="inner")
    out["gold"] = out["gold"].map(normalize_label).astype(int)

    if args.policy_scores:
        ps, pid = ensure_id(read_table(args.policy_scores), args.id_col)
        pcol = find_col(ps, args.policy_score_col, POLICY_CANDS, "policy score")
        out = out.merge(ps[[pid, pcol]].rename(columns={pid: "id", pcol: "policy_score"}), on="id", how="left")

    return out.dropna()


def compute_metrics(y: np.ndarray, pred: np.ndarray, score_supported: np.ndarray) -> Dict[str, float]:
    hallu = 1 - y
    score_hallu = 1.0 - score_supported
    out: Dict[str, float] = {}
    out["Accuracy"] = accuracy_score(y, pred)
    out["Macro-F1"] = f1_score(y, pred, average="macro", zero_division=0)
    out["Hallu-F1"] = f1_score(hallu, 1 - pred, zero_division=0)
    denom = max(int((y == 0).sum()), 1)
    out["Miss Rate"] = int(((y == 0) & (pred == 1)).sum()) / denom
    try:
        out["AUROC"] = roc_auc_score(y, score_supported)
    except ValueError:
        out["AUROC"] = np.nan
    try:
        out["AUPR-Hallu"] = average_precision_score(hallu, score_hallu)
    except ValueError:
        out["AUPR-Hallu"] = np.nan
    return out


def selected_by_score(score: np.ndarray, budget: float) -> np.ndarray:
    n = len(score)
    k = min(n, max(0, int(np.floor(budget * n))))
    order = np.argsort(-score)
    sel = np.zeros(n, dtype=bool)
    sel[order[:k]] = True
    return sel


def evaluate(df: pd.DataFrame, budget: float, random_seeds: List[int]) -> pd.DataFrame:
    y = df["gold"].to_numpy(dtype=int)
    di_pred = df["di_pred"].to_numpy(dtype=int)
    de_pred = df["de_pred"].to_numpy(dtype=int)
    di_score = df["di_score"].to_numpy(dtype=float)
    de_score = df["de_score"].to_numpy(dtype=float)

    rows = []

    def add(method: str, rate: float, pred: np.ndarray, score: np.ndarray):
        m = compute_metrics(y, pred, score)
        routed = pred != di_pred  # not exact selected; overwritten differs. Fill fix/break elsewhere for selected methods.
        row = {"Method": method, "Rate": rate, **m}
        rows.append(row)

    add("Raw ($D_i$) only", 0.0, di_pred, di_score)
    add("Full ($D_e$)", 1.0, de_pred, de_score)

    # Helper for selective methods.
    def add_selective(method: str, sel: np.ndarray):
        pred = np.where(sel, de_pred, di_pred)
        score = np.where(sel, de_score, di_score)
        m = compute_metrics(y, pred, score)
        di_correct = di_pred == y
        de_correct = de_pred == y
        fix = int((sel & (~di_correct) & de_correct).sum())
        brk = int((sel & di_correct & (~de_correct)).sum())
        rows.append({"Method": method, "Rate": float(sel.mean()), **m, "Fix": fix, "Break": brk, "Net": fix - brk})

    # Add fix/break for Raw/Full too.
    rows = []
    rows.append({"Method": "Raw ($D_i$) only", "Rate": 0.0, **compute_metrics(y, di_pred, di_score), "Fix": 0, "Break": 0, "Net": 0})
    di_correct = di_pred == y
    de_correct = de_pred == y
    full_fix = int(((~di_correct) & de_correct).sum())
    full_break = int((di_correct & (~de_correct)).sum())
    rows.append({"Method": "Full ($D_e$)", "Rate": 1.0, **compute_metrics(y, de_pred, de_score), "Fix": full_fix, "Break": full_break, "Net": full_fix - full_break})

    if random_seeds:
        all_preds, all_scores, fixes, breaks = [], [], [], []
        n = len(y)
        k = min(n, max(0, int(np.floor(budget * n))))
        for seed in random_seeds:
            rng = np.random.default_rng(seed)
            sel = np.zeros(n, dtype=bool)
            sel[rng.permutation(n)[:k]] = True
            all_preds.append(np.where(sel, de_pred, di_pred))
            all_scores.append(np.where(sel, de_score, di_score))
            fixes.append(int((sel & (~di_correct) & de_correct).sum()))
            breaks.append(int((sel & di_correct & (~de_correct)).sum()))
        # Use first random prediction for classification metrics? Better average metrics over seeds.
        metrics = []
        for pred, score in zip(all_preds, all_scores):
            metrics.append(compute_metrics(y, pred, score))
        avg = {k2: float(np.nanmean([m[k2] for m in metrics])) for k2 in metrics[0]}
        rows.append({"Method": "Random", "Rate": budget, **avg, "Fix": float(np.mean(fixes)), "Break": float(np.mean(breaks)), "Net": float(np.mean(np.array(fixes) - np.array(breaks)))})

    add_selective("Risk", selected_by_score(1.0 - di_score, budget))
    add_selective("Uncertainty", selected_by_score(1.0 - np.abs(2.0 * di_score - 1.0), budget))
    if "policy_score" in df.columns:
        add_selective("Learned-Benefit", selected_by_score(df["policy_score"].to_numpy(dtype=float), budget))

    # Reorder: Raw, Random, Risk, Uncertainty, Learned, Full.
    order = ["Raw ($D_i$) only", "Random", "Risk", "Uncertainty", "Learned-Benefit", "Full ($D_e$)"]
    rank = {m: i for i, m in enumerate(order)}
    return pd.DataFrame(rows).sort_values("Method", key=lambda s: s.map(lambda x: rank.get(x, 99))).reset_index(drop=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merged", default=None, help="Merged claim-level file containing gold/silver, Di, De, and optional policy_score.")
    ap.add_argument("--gold", default=None, help="Gold/silver claim-label file.")
    ap.add_argument("--di", default=None, help="Di prediction file.")
    ap.add_argument("--de", default=None, help="De prediction file.")
    ap.add_argument("--policy_scores", default=None, help="Optional learned-router score file.")
    ap.add_argument("--id_col", default=None)
    ap.add_argument("--gold_col", default=None)
    ap.add_argument("--di_score_col", default=None)
    ap.add_argument("--de_score_col", default=None)
    ap.add_argument("--di_pred_col", default=None)
    ap.add_argument("--de_pred_col", default=None)
    ap.add_argument("--policy_score_col", default=None)
    ap.add_argument("--di_threshold", type=float, default=0.5)
    ap.add_argument("--de_threshold", type=float, default=0.5)
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--random_seeds", default="0,1,2,3,4")
    ap.add_argument("--out_dir", required=True)
    args = ap.parse_args()

    seeds = [int(x) for x in args.random_seeds.split(",") if x.strip()]
    df = load_inputs(args)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "generated_selective_aligned_inputs.csv", index=False)
    res = evaluate(df, args.budget, seeds)
    res.to_csv(out_dir / "generated_selective_metrics.csv", index=False)

    print(f"Aligned examples: {len(df)}")
    print(res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Saved: {out_dir / 'generated_selective_metrics.csv'}")

    with (out_dir / "generated_selective_latex_rows.tex").open("w", encoding="utf-8") as f:
        for _, r in res.iterrows():
            f.write(
                f"{r['Method']} & {r['Rate']*100:.0f}\\% & {r['Macro-F1']:.4f} & {r['Hallu-F1']:.4f} & "
                f"{r['Miss Rate']:.4f} & {r['AUROC']:.4f} & {r['AUPR-Hallu']:.4f} & "
                f"{r['Fix']:.0f} & {r['Break']:.0f} & {r['Net']:+.0f} \\\\\n"
            )
    print(f"Saved: {out_dir / 'generated_selective_latex_rows.tex'}")


if __name__ == "__main__":
    main()
