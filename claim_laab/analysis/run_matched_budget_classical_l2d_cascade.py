#!/usr/bin/env python3
"""Frozen-Di adaptation of Mozannar-Sontag CE and K=2 MaxProb cascading.

This is not joint L2D: the existing Di/De predictions are frozen. The CE
surrogate optimizes only the reject logit, with fixed class logits log P_Di(y).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy.optimize import minimize
from scipy.special import expit, logit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "claim_laab"))
from train_policy_targets_with_net_gain import build_model  # noqa: E402
from run_class_aware_utility_routing import (  # noqa: E402
    f1_from_counts, group_counts, response_groups,
)
from run_matched_budget_posthoc_l2d import (  # noqa: E402
    BUDGETS, C_GRID, DATASET_DIRS, RANDOM_SEEDS, audit_detector_thresholds,
    audit_splits, read_split,
)
from run_topvenue_additional_experiments import (  # noqa: E402
    final_pred, load_ablation_dir, mean_dict, method_selected, random_select,
    selection_summary, topk_select,
)

SOURCE = ROOT / "outputs/net_gain_router_from_minimal_rerun_20260729"
POSTHOC = ROOT / "outputs/matched_budget_posthoc_l2d"
CLASS_AWARE = ROOT / "outputs/class_aware_utility_routing"
METHODS = ("Random", "Risk", "Uncertainty", "Learned-Benefit", "Net-Gain",
           "Post-hoc L2D", "Class-aware utility", "Frozen-Di L2D-CE",
           "MaxProb cascade")
COMPARISONS = (("Frozen-Di L2D-CE", "Uncertainty"),
               ("Frozen-Di L2D-CE", "Post-hoc L2D"),
               ("Frozen-Di L2D-CE", "Class-aware utility"),
               ("MaxProb cascade", "Post-hoc L2D"))


def maxprob_route_score(p_supported: np.ndarray) -> np.ndarray:
    p = np.asarray(p_supported, dtype=float)
    if not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError("Expected finite supported probabilities in [0, 1]")
    return 1 - np.maximum(p, 1 - p)


def frozen_ce_objective(params: np.ndarray, x: np.ndarray,
                        expert_correct: np.ndarray, log_p_gold: np.ndarray,
                        c: float) -> tuple[float, np.ndarray]:
    """Eq. 6 with fixed normalized Di class logits; L2 excludes intercept."""
    n = len(expert_correct)
    weights, intercept = params[:-1], params[-1]
    reject = x @ weights + intercept
    loss = np.mean((1 + expert_correct) * np.logaddexp(0, reject)
                   - expert_correct * reject - log_p_gold)
    regularizer = 0.5 * np.dot(weights, weights) / (c * n)
    derivative = (1 + expert_correct) * expit(reject) - expert_correct
    grad = np.r_[x.T @ derivative / n + weights / (c * n), derivative.mean()]
    return float(loss + regularizer), grad


def calibrated_class_probability(p_supported: np.ndarray, di_threshold: float) -> np.ndarray:
    """Shift Di log-odds so argmax preserves its dev-selected decision boundary."""
    if not 0 < di_threshold < 1:
        raise ValueError("Di threshold must be strictly between zero and one")
    p = np.clip(np.asarray(p_supported, dtype=float), 1e-8, 1 - 1e-8)
    return np.clip(expit(logit(p) - logit(di_threshold)), 1e-8, 1 - 1e-8)


def frozen_ce_inputs(frame: pd.DataFrame, di_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    p = calibrated_class_probability(frame.di_score_supported, di_threshold)
    y = frame.label.to_numpy(dtype=int)
    log_p_gold = np.where(y == 1, np.log(p), np.log1p(-p))
    expert_correct = (frame.de_pred.to_numpy(dtype=int) == y).astype(float)
    return expert_correct, log_p_gold


def fit_frozen_ce(train: pd.DataFrame, c: float, di_threshold: float,
                  preprocessor=None, x: np.ndarray | None = None):
    model, numeric, categorical = build_model(train, "full", "none")
    features = numeric + categorical
    if preprocessor is None:
        preprocessor = model.named_steps["features"]
        x = preprocessor.fit_transform(train[features])
    if hasattr(x, "toarray"):
        x = x.toarray()
    x = np.asarray(x, dtype=float)
    expert_correct, log_p_gold = frozen_ce_inputs(train, di_threshold)
    result = minimize(frozen_ce_objective, np.zeros(x.shape[1] + 1),
                      args=(x, expert_correct, log_p_gold, c), jac=True,
                      method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-10})
    if not result.success:
        raise RuntimeError(f"Frozen-Di L2D-CE optimization failed: {result.message}")
    return result.x, preprocessor, features, x, result


def frozen_ce_scores(params: np.ndarray, preprocessor, features: list[str],
                     frame: pd.DataFrame, di_threshold: float) -> np.ndarray:
    x = preprocessor.transform(frame[features])
    if hasattr(x, "toarray"):
        x = x.toarray()
    p = calibrated_class_probability(frame.di_score_supported, di_threshold)
    reject = np.asarray(x, dtype=float) @ params[:-1] + params[-1]
    return reject - np.log(np.maximum(p, 1 - p))


def aligned_scores(path: Path, frame: pd.DataFrame) -> np.ndarray:
    saved = pd.read_csv(path, dtype={"id": str})
    if saved.id.duplicated().any() or set(saved.id) != set(frame.id):
        raise ValueError(f"Policy IDs do not match {path}")
    values = saved.set_index("id").loc[frame.id, "policy_score"].to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise ValueError(f"Nonfinite policy scores in {path}")
    return values


def dev_threshold(confidence: np.ndarray, budget: float) -> float:
    """Midpoint threshold routes the lowest-confidence dev examples."""
    ordered = np.sort(np.asarray(confidence, dtype=float))
    k = int(round(len(ordered) * budget))
    if not 0 < k < len(ordered):
        raise ValueError("Budget must select a nonempty proper subset")
    if ordered[k - 1] == ordered[k]:
        return float(ordered[k - 1])
    return float((ordered[k - 1] + ordered[k]) / 2)


def grouped_pairwise_bootstrap(test: pd.DataFrame, dataset: str,
                               prediction_sets: dict[float, dict[str, np.ndarray]],
                               n_boot: int, seed: int) -> pd.DataFrame:
    y = test.label.to_numpy(dtype=int)
    groups = response_groups(test, dataset)
    unique = np.unique(groups)
    samples = np.random.default_rng(seed).integers(0, len(unique), size=(n_boot, len(unique)))
    rows = []
    for budget, methods in prediction_sets.items():
        needed = {name for pair in COMPARISONS for name in pair}
        counts = {method: group_counts(y, methods[method], groups, unique)
                  for method in needed}
        for left, right in COMPARISONS:
            for metric in ("Macro-F1", "Hallu-F1"):
                a, b = counts[left], counts[right]
                delta = f1_from_counts(a.sum(axis=0), metric) - f1_from_counts(b.sum(axis=0), metric)
                boot = (f1_from_counts(a[samples].sum(axis=1), metric)
                        - f1_from_counts(b[samples].sum(axis=1), metric))
                lo, hi = np.quantile(boot, (0.025, 0.975))
                rows.append({"Dataset": dataset, "Budget": budget,
                             "Method A": left, "Method B": right, "Metric": metric,
                             "Diff": float(delta), "CI95 Low": float(lo),
                             "CI95 High": float(hi),
                             "p_bootstrap": float(min(1, 2 * min(np.mean(boot <= 0), np.mean(boot >= 0)))),
                             "response_groups": len(unique), "bootstrap_resamples": n_boot})
    return pd.DataFrame(rows)


def evaluate(dataset: str, source: Path, out: Path, n_boot: int):
    train, dev, test = (read_split(source, split) for split in ("train", "dev", "test"))
    reference = load_ablation_dir(source)
    audit_splits(train, dev, test, reference)
    thresholds = audit_detector_thresholds((train, dev, test))
    for frame in (train, dev, test):
        class_prediction = (calibrated_class_probability(
            frame.di_score_supported, thresholds["di"]) >= .5).astype(int)
        if not np.array_equal(class_prediction, frame.di_pred.to_numpy(dtype=int)):
            raise ValueError("Frozen CE class logits disagree with deployed Di")
    groups = [set(response_groups(df, dataset)) for df in (train, dev, test)]
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError(f"Response groups overlap splits in {dataset}")

    model, preprocessor, features, x_train, _ = fit_frozen_ce(
        train, C_GRID[0], thresholds["di"])
    candidates = []
    for c in C_GRID:
        if c != C_GRID[0]:
            model, _, _, _, _ = fit_frozen_ce(train, c, thresholds["di"], preprocessor, x_train)
        dev_scores = frozen_ce_scores(model, preprocessor, features, dev, thresholds["di"])
        by_budget = [selection_summary(dev, topk_select(dev_scores, b))["Macro-F1"] for b in BUDGETS]
        candidates.append({"C": c, "mean_dev_macro_f1": float(np.mean(by_budget)),
                           "dev_macro_f1_by_budget": by_budget, "params": model})
    chosen = max(candidates, key=lambda record: record["mean_dev_macro_f1"])
    model = chosen["params"]
    l2d_dev = frozen_ce_scores(model, preprocessor, features, dev, thresholds["di"])
    l2d_test = frozen_ce_scores(model, preprocessor, features, test, thresholds["di"])
    cascade_dev = maxprob_route_score(dev.di_score_supported)
    cascade_test = maxprob_route_score(test.di_score_supported)
    unc_test = 1 - np.abs(2 * test.di_score_supported.to_numpy(dtype=float) - 1)
    for budget in BUDGETS:
        if not np.array_equal(topk_select(cascade_test, budget), topk_select(unc_test, budget)):
            raise ValueError("Binary MaxProb cascade must match Uncertainty Top-B")

    posthoc_test = aligned_scores(POSTHOC / f"{dataset.lower()}_test_posthoc_l2d_scores.csv", test)
    classaware_test = aligned_scores(CLASS_AWARE / f"{dataset.lower()}_test_class_aware_scores.csv", test)
    scores = {"Frozen-Di L2D-CE": l2d_test, "MaxProb cascade": cascade_test,
              "Post-hoc L2D": posthoc_test, "Class-aware utility": classaware_test}
    pd.DataFrame({"id": test.id, "l2d_ce_score": l2d_test,
                  "maxprob_cascade_score": cascade_test,
                  "posthoc_l2d_score": posthoc_test,
                  "class_aware_score": classaware_test}).to_csv(
        out / f"{dataset.lower()}_test_scores.csv", index=False)
    pd.DataFrame({"id": dev.id, "l2d_ce_score": l2d_dev,
                  "maxprob_cascade_score": cascade_dev}).to_csv(
        out / f"{dataset.lower()}_dev_scores.csv", index=False)

    rows, predictions, threshold_rows = [], {}, []
    for budget in BUDGETS:
        predictions[budget] = {}
        k = int(round(len(test) * budget))
        for method in METHODS:
            if method == "Random":
                selections = [random_select(len(test), budget, seed) for seed in RANDOM_SEEDS]
                result = mean_dict([selection_summary(reference, selected) for selected in selections])
                predictions[budget][method] = [final_pred(reference, selected) for selected in selections]
            elif method in scores:
                selected = topk_select(scores[method], budget)
                result = selection_summary(reference, selected)
                predictions[budget][method] = final_pred(reference, selected)
            else:
                selected = method_selected(reference, method, budget)
                result = selection_summary(reference, selected)
                predictions[budget][method] = final_pred(reference, selected)
            if result["Selected"] != k:
                raise ValueError(f"Budget mismatch for {dataset}/{method}/{budget}")
            rows.append({"Dataset": dataset, "Budget": budget, "Method": method, **result})

        gamma = dev_threshold(1 - cascade_dev, budget)
        natural_selected = (1 - cascade_test) < gamma
        threshold_rows.append({"Dataset": dataset, "Budget": budget,
                               "dev_maxprob_threshold": gamma,
                               "dev_rate": float(np.mean((1 - cascade_dev) < gamma)),
                               "test_natural_calls": int(natural_selected.sum()),
                               "test_natural_rate": float(natural_selected.mean()),
                               **{f"natural_{key}": value for key, value in
                                  selection_summary(reference, natural_selected).items()}})
    bootstrap = grouped_pairwise_bootstrap(test, dataset, predictions, n_boot, seed=42)
    protocol = {
        "source": str(source), "n_train": len(train), "n_dev": len(dev),
        "n_test": len(test), "response_groups": list(map(len, groups)),
        "features": features, "selected_C": chosen["C"],
        "dev_grid": [{key: value for key, value in row.items() if key != "params"}
                     for row in candidates], "thresholds": thresholds,
        "loss": "-log softmax_y(log Q_Di(0), log Q_Di(1), r) - I[De correct] log softmax_r; Q_Di=sigmoid(logit(P_Di)-logit(dev Di threshold)); L2 reject head",
        "frozen_adaptation_not_joint_l2d": True,
        "training_prediction_limitation": "Saved train Di/De predictions are not response-grouped OOF; De train predictions include in-sample evaluation.",
        "cascade_rule": "K=2 MaxProb: defer when max(p,1-p)<gamma; matched-budget results apply stable Top-B to 1-maxprob",
        "cascade_equivalent_to_uncertainty_at_fixed_top_b": True,
        "budget_rule": "stable descending Top-B; round(N*budget)",
    }
    return rows, threshold_rows, bootstrap, protocol


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", type=Path, default=SOURCE)
    parser.add_argument("--output_dir", type=Path,
                        default=ROOT / "outputs/matched_budget_classical_l2d_cascade")
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, thresholds, bootstraps, protocols = [], [], [], {}
    for dataset, subdir in DATASET_DIRS.items():
        dataset_rows, natural, bootstrap, protocol = evaluate(
            dataset, args.input_root / subdir, args.output_dir, args.n_boot)
        rows.extend(dataset_rows)
        thresholds.extend(natural)
        bootstraps.append(bootstrap)
        protocols[dataset] = protocol
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "matched_budget_metrics.csv", index=False)
    pd.DataFrame(thresholds).to_csv(args.output_dir / "cascade_dev_thresholds.csv", index=False)
    pd.concat(bootstraps, ignore_index=True).to_csv(
        args.output_dir / "response_grouped_paired_bootstrap.csv", index=False)
    (args.output_dir / "protocol.json").write_text(json.dumps({
        "datasets": protocols, "scipy": scipy.__version__,
        "papers": ["https://proceedings.mlr.press/v119/mozannar20b.html",
                   "https://aclanthology.org/2022.emnlp-main.756/"],
    }, indent=2) + "\n", encoding="utf-8")
    print(table.to_string(index=False, float_format=lambda x: f"{x:.4f}"))


if __name__ == "__main__":
    main()
