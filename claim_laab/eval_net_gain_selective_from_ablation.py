#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    roc_auc_score,
)


def logit_clip(x, eps=1e-6):
    x = np.asarray(x, dtype=float)
    x = np.clip(x, eps, 1.0 - eps)
    return np.log(x / (1.0 - x))


def sigmoid(x):
    x = np.asarray(x, dtype=float)
    return 1.0 / (1.0 + np.exp(-x))


def threshold_aligned_score(score, threshold):
    """
    Convert detector-specific supported probability into a threshold-aligned
    supported score.

    The detector's calibrated threshold is mapped to 0.5:
        aligned_score = sigmoid(logit(score) - logit(threshold))

    This allows D_i and D_e scores to share a common decision boundary.
    """
    margin = logit_clip(score) - logit_clip(threshold)
    return sigmoid(margin)


def safe_auc(y, s):
    try:
        y = np.asarray(y, dtype=int)
        s = np.asarray(s, dtype=float)
        if len(set(y.tolist())) < 2:
            return None
        return float(roc_auc_score(y, s))
    except Exception:
        return None


def safe_ap_hallu(y, supported_score):
    try:
        y = np.asarray(y, dtype=int)
        supported_score = np.asarray(supported_score, dtype=float)

        y_hallu = 1 - y
        s_hallu = 1.0 - supported_score

        if len(set(y_hallu.tolist())) < 2:
            return None
        return float(average_precision_score(y_hallu, s_hallu))
    except Exception:
        return None


def stratified_ranking_metrics(df, selected):
    """
    Report ranking metrics separately for routed and non-routed subsets.

    Within routed units, scores come only from D_e.
    Within non-routed units, scores come only from D_i.
    Therefore these subset-level AUROC/AUPR values do not mix raw score spaces.
    """
    y = df["label"].astype(int).values
    selected = np.asarray(selected, dtype=bool)

    di_score = df["di_score_supported"].astype(float).values
    de_score = df["de_score_supported"].astype(float).values

    out = {}

    groups = [
        ("routed", selected, de_score),
        ("non_routed", ~selected, di_score),
    ]

    for name, mask, score in groups:
        mask = np.asarray(mask, dtype=bool)

        out[f"{name}_n"] = int(mask.sum())

        if int(mask.sum()) == 0:
            out[f"{name}_auroc"] = None
            out[f"{name}_aupr_hallu"] = None
            out[f"{name}_num_hallu"] = 0
            out[f"{name}_num_supported"] = 0
            continue

        y_sub = y[mask]
        s_sub = score[mask]

        out[f"{name}_auroc"] = safe_auc(y_sub, s_sub)
        out[f"{name}_aupr_hallu"] = safe_ap_hallu(y_sub, s_sub)
        out[f"{name}_num_hallu"] = int((y_sub == 0).sum())
        out[f"{name}_num_supported"] = int((y_sub == 1).sum())

    return out


def compute_metrics(df, selected, method, rate, tau_i, tau_e):
    y = df["label"].astype(int).values

    di_pred = df["di_pred"].astype(int).values
    de_pred = df["de_pred"].astype(int).values

    di_score_raw = df["di_score_supported"].astype(float).values
    de_score_raw = df["de_score_supported"].astype(float).values

    selected = np.asarray(selected, dtype=bool)

    # Final selective prediction:
    # routed units use D_e; non-routed units keep D_i.
    pred = np.where(selected, de_pred, di_pred)

    # Old raw mixed score, kept only for diagnostics.
    # This directly mixes p_i and p_e and should not be used in the main table.
    score_raw_mixed = np.where(selected, de_score_raw, di_score_raw)

    # Threshold-aligned score for global ranking metrics.
    # This is the score used for AUROC / AUPR-Hallu in the main table.
    di_score_aligned = threshold_aligned_score(di_score_raw, tau_i)
    de_score_aligned = threshold_aligned_score(de_score_raw, tau_e)
    score_aligned = np.where(selected, de_score_aligned, di_score_aligned)

    hallucination_gold = 1 - y
    hallucination_pred = 1 - pred
    num_hallu = int(hallucination_gold.sum())

    miss = float(
        ((hallucination_gold == 1) & (hallucination_pred == 0)).sum()
        / max(num_hallu, 1)
    )

    fix = int(((selected) & (di_pred != y) & (de_pred == y)).sum())
    brk = int(((selected) & (di_pred == y) & (de_pred != y)).sum())

    out = {
        "Method": method,
        "Rate": rate,
        "Accuracy": float(accuracy_score(y, pred)),
        "Macro-F1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "Hallu-F1": float(f1_score(y, pred, pos_label=0, zero_division=0)),
        "Miss Rate": miss,

        # Main ranking metrics: threshold-aligned.
        "AUROC": safe_auc(y, score_aligned),
        "AUPR-Hallu": safe_ap_hallu(y, score_aligned),

        # Diagnostic only: old raw mixed scores.
        "AUROC_raw_mixed": safe_auc(y, score_raw_mixed),
        "AUPR-Hallu_raw_mixed": safe_ap_hallu(y, score_raw_mixed),

        "Fix": fix,
        "Break": brk,
        "Net": fix - brk,
        "Selected": int(selected.sum()),
        "N": int(len(df)),
    }

    # Add routed / non-routed ranking diagnostics.
    out.update(stratified_ranking_metrics(df, selected))

    return out


def topk_selected(score, budget):
    score = np.asarray(score, dtype=float)
    n = len(score)
    k = int(round(n * budget))
    k = max(0, min(k, n))

    selected = np.zeros(n, dtype=bool)

    if k > 0:
        order = np.argsort(-score)
        selected[order[:k]] = True

    return selected


def load_policy_score(path, name):
    p = Path(path)

    if not p.exists():
        return None

    df = pd.read_csv(p)
    df["id"] = df["id"].astype(str)

    return df[["id", "policy_score"]].rename(columns={"policy_score": name})


def mean_random_rows(random_rows):
    """
    Average random-routing rows over seeds.
    Numeric columns are averaged. Non-numeric columns are handled manually.
    """
    rand_df = pd.DataFrame(random_rows)

    row = {
        "Method": "Random routing",
        "Rate": float(rand_df["Rate"].iloc[0]) if len(rand_df) else 0.0,
    }

    for c in rand_df.columns:
        if c in {"Method", "Rate"}:
            continue

        if pd.api.types.is_numeric_dtype(rand_df[c]):
            row[c] = float(rand_df[c].mean())
        else:
            # For object columns containing None, try numeric conversion.
            vals = pd.to_numeric(rand_df[c], errors="coerce")
            if vals.notna().any():
                row[c] = float(vals.mean())
            else:
                row[c] = None

    return row


def fmt_float(x, digits=4):
    if x is None:
        return "NA"

    try:
        if pd.isna(x):
            return "NA"
    except Exception:
        pass

    return f"{float(x):.{digits}f}"


def fmt_count(x):
    if x is None:
        return "NA"

    try:
        if pd.isna(x):
            return "NA"
    except Exception:
        pass

    x = float(x)

    if abs(x - round(x)) < 1e-9:
        return str(int(round(x)))

    return f"{x:.1f}"


def main():
    ap = argparse.ArgumentParser()

    ap.add_argument("--ablation_dir", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--budget", type=float, default=0.5)
    ap.add_argument("--random_seeds", default="0,1,2,3,4")
    ap.add_argument("--out_csv", required=True)

    # Required for threshold-aligned ranking metrics.
    ap.add_argument("--tau_i", type=float, required=True)
    ap.add_argument("--tau_e", type=float, required=True)

    args = ap.parse_args()

    base = Path(args.ablation_dir)

    input_path = base / "test_target_ablation_data.csv"
    if not input_path.exists():
        raise FileNotFoundError(f"Missing input file: {input_path}")

    df = pd.read_csv(input_path)
    df["id"] = df["id"].astype(str)

    required_cols = [
        "id",
        "label",
        "di_pred",
        "de_pred",
        "di_score_supported",
        "de_score_supported",
    ]

    missing = [c for c in required_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}. Columns={df.columns.tolist()}")

    benefit = load_policy_score(
        base / "verification_benefit" / "test_policy_scores.csv",
        "benefit_score",
    )
    netgain = load_policy_score(
        base / "verification_net_gain" / "test_policy_scores.csv",
        "net_gain_score",
    )

    if benefit is not None:
        df = df.merge(benefit, on="id", how="left", validate="one_to_one")

    if netgain is not None:
        df = df.merge(netgain, on="id", how="left", validate="one_to_one")

    n = len(df)
    rows = []

    # Raw D_i.
    rows.append(
        compute_metrics(
            df=df,
            selected=np.zeros(n, dtype=bool),
            method="Raw ($D_i$) only",
            rate=0.0,
            tau_i=args.tau_i,
            tau_e=args.tau_e,
        )
    )

    # Random routing: average over random seeds.
    random_rows = []
    seeds = [int(x) for x in args.random_seeds.split(",") if x.strip()]
    k = int(round(n * args.budget))

    for seed in seeds:
        rng = np.random.default_rng(seed)
        idx = rng.permutation(n)[:k]

        sel = np.zeros(n, dtype=bool)
        sel[idx] = True

        random_rows.append(
            compute_metrics(
                df=df,
                selected=sel,
                method="Random routing",
                rate=args.budget,
                tau_i=args.tau_i,
                tau_e=args.tau_e,
            )
        )

    rows.append(mean_random_rows(random_rows))

    # Risk routing.
    risk_score = 1.0 - df["di_score_supported"].astype(float).values
    rows.append(
        compute_metrics(
            df=df,
            selected=topk_selected(risk_score, args.budget),
            method="Risk routing",
            rate=args.budget,
            tau_i=args.tau_i,
            tau_e=args.tau_e,
        )
    )

    # Uncertainty routing.
    p = df["di_score_supported"].astype(float).values
    unc_score = 1.0 - np.abs(2.0 * p - 1.0)
    rows.append(
        compute_metrics(
            df=df,
            selected=topk_selected(unc_score, args.budget),
            method="Uncertainty routing",
            rate=args.budget,
            tau_i=args.tau_i,
            tau_e=args.tau_e,
        )
    )

    # Old learned-benefit routing.
    if "benefit_score" in df.columns:
        rows.append(
            compute_metrics(
                df=df,
                selected=topk_selected(df["benefit_score"].fillna(0.0).values, args.budget),
                method="Learned-Benefit",
                rate=args.budget,
                tau_i=args.tau_i,
                tau_e=args.tau_e,
            )
        )

    # Break-aware Net-Gain routing.
    if "net_gain_score" in df.columns:
        rows.append(
            compute_metrics(
                df=df,
                selected=topk_selected(df["net_gain_score"].fillna(0.0).values, args.budget),
                method="Net-Gain",
                rate=args.budget,
                tau_i=args.tau_i,
                tau_e=args.tau_e,
            )
        )

    # Full D_e.
    rows.append(
        compute_metrics(
            df=df,
            selected=np.ones(n, dtype=bool),
            method="Full ($D_e$)",
            rate=1.0,
            tau_i=args.tau_i,
            tau_e=args.tau_e,
        )
    )

    out = pd.DataFrame(rows)
    out.insert(0, "Dataset", args.dataset)

    out_path = Path(args.out_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_path, index=False)

    print("=" * 100)
    print(args.dataset)
    print(f"tau_i={args.tau_i}, tau_e={args.tau_e}")
    print("Ranking metrics AUROC/AUPR-Hallu are computed using threshold-aligned scores.")
    print("Raw mixed-score diagnostics are saved as AUROC_raw_mixed/AUPR-Hallu_raw_mixed.")
    print("=" * 100)

    display_cols = [
        "Dataset",
        "Method",
        "Rate",
        "Accuracy",
        "Macro-F1",
        "Hallu-F1",
        "Miss Rate",
        "AUROC",
        "AUPR-Hallu",
        "AUROC_raw_mixed",
        "AUPR-Hallu_raw_mixed",
        "Fix",
        "Break",
        "Net",
        "Selected",
        "N",
        "routed_n",
        "routed_auroc",
        "routed_aupr_hallu",
        "non_routed_n",
        "non_routed_auroc",
        "non_routed_aupr_hallu",
    ]
    display_cols = [c for c in display_cols if c in out.columns]

    print(out[display_cols].to_string(index=False))
    print("\nSaved to:", out_path)

    print("\nLaTeX rows using threshold-aligned AUROC/AUPR-Hallu:")
    for _, r in out.iterrows():
        print(
            f"& {r['Method']} & {100 * float(r['Rate']):.0f}\\% "
            f"& {fmt_float(r['Macro-F1'])} & {fmt_float(r['Hallu-F1'])} "
            f"& {fmt_float(r['Miss Rate'])} & {fmt_float(r['AUROC'])} "
            f"& {fmt_float(r['AUPR-Hallu'])} & {fmt_count(r['Fix'])} "
            f"& {fmt_count(r['Break'])} & {float(r['Net']):+.1f} \\\\"
        )


if __name__ == "__main__":
    main()