#!/usr/bin/env python
"""Compare a post-hoc L2D rejector with existing matched-budget routers.

The rejector implements the logistic partial surrogate in Narasimhan et al.
(NeurIPS 2022, Eq. 14): model error weights the defer term and expert error
weights the retain term. Frozen D_i/D_e predictions and feature tables come
from the existing full-feature router run. A hard Top-B budget replaces the
paper's variable-cost decision threshold at evaluation time.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from train_policy_targets_with_net_gain import build_model, get_features, select_threshold

from run_topvenue_additional_experiments import (
    ROUTE_METHODS,
    final_pred,
    load_ablation_dir,
    mean_dict,
    method_selected,
    paired_bootstrap_tests,
    random_select,
    selection_summary,
    topk_select,
)

DATASET_DIRS = {"FActScore": "factscore"}
BUDGETS = (0.3, 0.5, 0.7)
RANDOM_SEEDS = (0, 1, 2, 3, 4)
C_GRID = (0.01, 0.1, 1.0, 10.0, 100.0)
METHODS = (*ROUTE_METHODS, "Post-hoc L2D")
MATCH_COLUMNS = ("id", "label", "di_pred", "de_pred", "di_score_supported", "de_score_supported")


def read_split(base_dir: Path, split: str) -> pd.DataFrame:
    path = base_dir / f"{split}_target_ablation_data.csv"
    df = pd.read_csv(path)
    df["id"] = df["id"].astype(str)
    if df["id"].duplicated().any():
        raise ValueError(f"Duplicate IDs in {path}")
    if df[list(MATCH_COLUMNS)].isna().any().any():
        raise ValueError(f"Missing matched predictions in {path}")
    return df


def fit_posthoc_rejector(train: pd.DataFrame, c: float = 1.0):
    """Fit Eq. 14 via weighted positive/negative logistic observations.

    A both-wrong example contributes once to each class; a both-correct
    example contributes zero. This is exactly the empirical partial surrogate
    with c_mod=1[D_i wrong] and c_exp=1[D_e wrong], at zero fixed cost.
    """
    numeric, categorical = get_features(train, "full")
    features = numeric + categorical
    di_wrong = train["di_pred"].astype(int).ne(train["label"].astype(int))
    de_wrong = train["de_pred"].astype(int).ne(train["label"].astype(int))
    x = pd.concat([train.loc[di_wrong, features], train.loc[de_wrong, features]], ignore_index=True)
    y = np.r_[np.ones(di_wrong.sum(), dtype=int), np.zeros(de_wrong.sum(), dtype=int)]
    if len(np.unique(y)) != 2:
        raise ValueError("Both error outcomes are required to fit the rejector")
    model, _, _ = build_model(train, "full", "none")
    model.set_params(clf__C=c)
    model.fit(x, y)
    return model, features, {"di_wrong": int(di_wrong.sum()), "de_wrong": int(de_wrong.sum()), "surrogate_rows": len(y)}


def audit_splits(train: pd.DataFrame, dev: pd.DataFrame, test: pd.DataFrame, reference: pd.DataFrame) -> None:
    for left_name, left, right_name, right in (
        ("train", train, "dev", dev),
        ("train", train, "test", test),
        ("dev", dev, "test", test),
    ):
        overlap = set(left["id"]) & set(right["id"])
        if overlap:
            raise ValueError(f"{left_name}/{right_name} ID overlap: {len(overlap)}")
    if len(reference) != len(test) or reference["id"].tolist() != test["id"].tolist():
        raise ValueError("Reference policies use a different test set or row order")
    for col in MATCH_COLUMNS[1:]:
        if not np.allclose(reference[col].to_numpy(dtype=float), test[col].to_numpy(dtype=float), atol=1e-12):
            raise ValueError(f"Reference policies disagree with the frozen {col}")
    for col in ("benefit_score", "net_gain_score"):
        if reference[col].isna().any():
            raise ValueError(f"Missing {col} for some test examples")


def audit_detector_thresholds(splits: tuple[pd.DataFrame, ...]) -> dict[str, float]:
    thresholds = {}
    dev = splits[1]
    for prefix in ("di", "de"):
        score_col = f"{prefix}_score_supported"
        pred_col = f"{prefix}_pred"
        threshold, _ = select_threshold(dev, score_col, "macro_f1")
        for df in splits:
            actual = (df[score_col].astype(float).to_numpy() >= threshold).astype(int)
            if not np.array_equal(actual, df[pred_col].astype(int).to_numpy()):
                raise ValueError(f"Frozen {prefix} predictions disagree with dev threshold {threshold}")
        thresholds[prefix] = threshold
    return thresholds


def evaluate(dataset: str, base_dir: Path, out_dir: Path, n_boot: int) -> tuple[list[dict], dict, pd.DataFrame]:
    train, dev, test = (read_split(base_dir, split) for split in ("train", "dev", "test"))
    reference = load_ablation_dir(base_dir)
    audit_splits(train, dev, test, reference)
    thresholds = audit_detector_thresholds((train, dev, test))
    candidates = []
    for c in C_GRID:
        candidate, candidate_features, candidate_counts = fit_posthoc_rejector(train, c)
        dev_score = candidate.decision_function(dev[candidate_features])
        dev_macro = [selection_summary(dev, topk_select(dev_score, budget))["Macro-F1"]
                     for budget in BUDGETS]
        candidates.append((float(np.mean(dev_macro)), c, candidate, candidate_features,
                           candidate_counts, dev_macro))
    _, selected_c, model, features, counts, _ = max(candidates, key=lambda item: item[0])
    scores = {}
    for split, df in (("train", train), ("dev", dev), ("test", test)):
        # decision_function is monotone in the deferral probability and avoids
        # rounding ties from saturated probabilities when applying Top-B.
        score = model.decision_function(df[features])
        if not np.isfinite(score).all():
            raise ValueError(f"Non-finite L2D scores in {dataset}/{split}")
        scores[split] = score
        pd.DataFrame({"id": df["id"], "policy_score": score}).to_csv(
            out_dir / f"{dataset.lower()}_{split}_posthoc_l2d_scores.csv", index=False
        )

    rows = []
    n = len(test)
    for budget in BUDGETS:
        k = int(round(n * budget))
        for method in METHODS:
            if method == "Random":
                summaries = [selection_summary(reference, random_select(n, budget, seed)) for seed in RANDOM_SEEDS]
                result = mean_dict(summaries)
            else:
                selected = (topk_select(scores["test"], budget) if method == "Post-hoc L2D"
                            else method_selected(reference, method, budget))
                result = selection_summary(reference, selected)
            if int(result["Selected"]) != k:
                raise ValueError(f"Budget mismatch for {dataset}/{method}/{budget}")
            rows.append({"Dataset": dataset, "Method": method, "Budget": budget,
                         "BudgetPercent": 100 * budget, **result})

    details = {
        "train_n": len(train), "dev_n": len(dev), "test_n": n,
        "features": features, "train_error_counts": counts,
        "selected_C": selected_c,
        "dev_C_grid": [{"C": c, "mean_macro_f1": mean_score,
                        "macro_f1_by_budget": dict(zip(map(str, BUDGETS), dev_scores))}
                       for mean_score, c, _, _, _, dev_scores in candidates],
        "dev_selected_detector_thresholds": thresholds,
        "base_predictions": str(base_dir),
        "objective": "sum(error_Di * log(1+exp(-r)) + error_De * log(1+exp(r)))",
        "model": "linear logistic rejector; L2 regularization C selected on dev; no class reweighting",
        "budget_rule": "stable descending Top-B; k=round(N*budget)",
        "random_seeds": list(RANDOM_SEEDS),
    }
    budget = 0.5
    preds = {method: final_pred(reference, method_selected(reference, method, budget))
             for method in ("Uncertainty", "Learned-Benefit", "Net-Gain")}
    preds["Post-hoc L2D"] = final_pred(reference, topk_select(scores["test"], budget))
    bootstrap = paired_bootstrap_tests(
        y=reference["label"].astype(int).to_numpy(),
        pred_by_method=preds,
        methods_a=["Post-hoc L2D"],
        baselines=["Uncertainty", "Learned-Benefit", "Net-Gain"],
        metrics=["Macro-F1", "Hallu-F1"],
        n_boot=n_boot,
        seed=42,
    )
    bootstrap.insert(0, "Dataset", dataset)
    bootstrap.insert(1, "Budget", budget)
    return rows, details, bootstrap


def write_latex_table(table: pd.DataFrame, path: Path, budgets: tuple[float, ...]) -> None:
    lines = [
        r"\begin{tabular}{lrlrrrrr}",
        r"\toprule",
        r"Dataset & Budget & Policy & Macro-F1 & Hallu-F1 & Miss & Fix & Break \\",
        r"\midrule",
    ]
    for dataset in DATASET_DIRS:
        for budget in budgets:
            subset = table[(table["Dataset"] == dataset) & (table["Budget"] == budget)]
            for _, row in subset.iterrows():
                lines.append(
                    f"{dataset} & {int(budget * 100)}\\% & {row['Method']} & "
                    f"{row['Macro-F1']:.3f} & {row['Hallu-F1']:.3f} & "
                    f"{row['Miss Rate']:.3f} & {row['Fix']:.1f} & {row['Break']:.1f} \\\\"
                )
            lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"
    lines.append(r"\end{tabular}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    root = Path(__file__).resolve().parents[2]
    parser.add_argument("--input_root", type=Path,
                        default=root / "outputs" / "net_gain_router_from_minimal_rerun_20260729")
    parser.add_argument("--output_dir", type=Path,
                        default=root / "outputs" / "matched_budget_posthoc_l2d")
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, details, bootstraps = [], {}, []
    for dataset, subdir in DATASET_DIRS.items():
        dataset_rows, details[dataset], bootstrap = evaluate(
            dataset, args.input_root / subdir, args.output_dir, args.n_boot
        )
        rows.extend(dataset_rows)
        bootstraps.append(bootstrap)
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "matched_budget_l2d_metrics.csv", index=False)
    write_latex_table(table, args.output_dir / "matched_budget_l2d_main_50.tex", (0.5,))
    write_latex_table(table, args.output_dir / "matched_budget_l2d_supplement_30_70.tex", (0.3, 0.7))
    pd.concat(bootstraps, ignore_index=True).to_csv(
        args.output_dir / "paired_bootstrap_l2d_50.csv", index=False
    )
    (args.output_dir / "protocol.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
