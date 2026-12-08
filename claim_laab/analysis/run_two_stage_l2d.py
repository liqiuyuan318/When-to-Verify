#!/usr/bin/env python3
"""Single-expert logistic two-stage L2D (Mao et al., 2023, Eq. 3)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "claim_laab"))
from train_policy_targets_with_net_gain import build_model  # noqa: E402
from run_class_aware_utility_routing import f1_from_counts, group_counts, response_groups  # noqa: E402
from run_matched_budget_classical_l2d_cascade import (  # noqa: E402
    POSTHOC, SOURCE, aligned_scores, calibrated_class_probability,
)
from run_matched_budget_posthoc_l2d import (  # noqa: E402
    C_GRID, DATASET_DIRS, audit_detector_thresholds, audit_splits, read_split,
)
from run_topvenue_additional_experiments import (  # noqa: E402
    final_pred, load_ablation_dir, method_selected, selection_summary, topk_select,
)

BUDGETS = (.1, .3, .5, .7, .9)
COMPARISONS = ("Uncertainty", "Learned-Benefit", "Net-Gain", "Post-hoc L2D")


def tdef_loss(params: np.ndarray, x: np.ndarray, fixed_score: np.ndarray,
              di_correct: np.ndarray, de_correct: np.ndarray,
              c: float) -> tuple[float, np.ndarray]:
    """Eq. 3 with logistic loss, one expert and zero explicit inference cost."""
    n = len(x)
    weights, intercept = params[:-1], params[-1]
    margin = x @ weights + intercept - fixed_score
    loss = np.mean((di_correct + de_correct) * np.logaddexp(0, margin)
                   - de_correct * margin)
    loss += .5 * np.dot(weights, weights) / (c * n)
    derivative = (di_correct + de_correct) * expit(margin) - de_correct
    gradient = np.r_[x.T @ derivative / n + weights / (c * n), derivative.mean()]
    return float(loss), gradient


def fixed_predictor_score(frame: pd.DataFrame, threshold: float) -> np.ndarray:
    p = calibrated_class_probability(frame.di_score_supported, threshold)
    return np.log(np.maximum(p, 1 - p))


def dense(x) -> np.ndarray:
    return np.asarray(x.toarray() if hasattr(x, "toarray") else x, dtype=float)


def fit_tdef(train: pd.DataFrame, dev: pd.DataFrame, di_threshold: float):
    model, numeric, categorical = build_model(train, "full", "none")
    features = numeric + categorical
    pre = model.named_steps["features"]
    x_train = dense(pre.fit_transform(train[features]))
    x_dev = dense(pre.transform(dev[features]))
    y = train.label.to_numpy(dtype=int)
    di_correct = (train.di_pred.to_numpy(dtype=int) == y).astype(float)
    de_correct = (train.de_pred.to_numpy(dtype=int) == y).astype(float)
    fixed_train = fixed_predictor_score(train, di_threshold)
    fixed_dev = fixed_predictor_score(dev, di_threshold)
    trials = []
    for c in C_GRID:
        fitted = minimize(tdef_loss, np.zeros(x_train.shape[1] + 1),
                          args=(x_train, fixed_train, di_correct, de_correct, c),
                          jac=True, method="L-BFGS-B",
                          options={"maxiter": 2000, "ftol": 1e-10})
        if not fitted.success:
            raise RuntimeError(f"TDEF optimizer failed at C={c}: {fitted.message}")
        scores = x_dev @ fitted.x[:-1] + fitted.x[-1] - fixed_dev
        quality = [selection_summary(dev, topk_select(scores, b))["Macro-F1"]
                   for b in (.3, .5, .7)]
        trials.append({"C": c, "mean_dev_macro_f1": float(np.mean(quality)),
                       "dev_macro_f1": quality, "params": fitted.x})
    selected = max(trials, key=lambda row: row["mean_dev_macro_f1"])
    return pre, features, selected, trials


def scores_for(frame: pd.DataFrame, pre, features: list[str], params: np.ndarray,
               di_threshold: float) -> np.ndarray:
    x = dense(pre.transform(frame[features]))
    return x @ params[:-1] + params[-1] - fixed_predictor_score(frame, di_threshold)


def bootstrap(test: pd.DataFrame, dataset: str, budget: float,
              predictions: dict[str, np.ndarray], draws: int) -> list[dict]:
    y = test.label.to_numpy(dtype=int)
    groups = response_groups(test, dataset)
    unique = np.unique(groups)
    samples = np.random.default_rng(4213).integers(0, len(unique), size=(draws, len(unique)))
    counts = {name: group_counts(y, pred, groups, unique)
              for name, pred in predictions.items()}
    result = []
    for baseline in COMPARISONS:
        for metric in ("Macro-F1", "Hallu-F1"):
            a, b = counts["Two-stage L2D"], counts[baseline]
            observed = f1_from_counts(a.sum(axis=0), metric) - f1_from_counts(b.sum(axis=0), metric)
            samples_delta = (f1_from_counts(a[samples].sum(axis=1), metric)
                             - f1_from_counts(b[samples].sum(axis=1), metric))
            low, high = np.quantile(samples_delta, (.025, .975))
            result.append({"Dataset": dataset, "Budget": budget, "Metric": metric,
                           "Method A": "Two-stage L2D", "Method B": baseline,
                           "Diff": float(observed), "CI95 Low": float(low),
                           "CI95 High": float(high), "response_groups": len(unique),
                           "bootstrap_resamples": draws})
    return result


def evaluate(dataset: str, source: Path, output: Path, draws: int):
    train, dev, test = (read_split(source, split) for split in ("train", "dev", "test"))
    reference = load_ablation_dir(source)
    audit_splits(train, dev, test, reference)
    thresholds = audit_detector_thresholds((train, dev, test))
    groups = [set(response_groups(frame, dataset)) for frame in (train, dev, test)]
    if any(groups[i] & groups[j] for i, j in ((0, 1), (0, 2), (1, 2))):
        raise ValueError(f"Overlapping response groups: {dataset}")
    pre, features, chosen, trials = fit_tdef(train, dev, thresholds["di"])
    scores = scores_for(test, pre, features, chosen["params"], thresholds["di"])
    if not np.isfinite(scores).all():
        raise ValueError("Nonfinite TDEF scores")
    pd.DataFrame({"id": test.id, "policy_score": scores}).to_csv(
        output / f"{dataset.lower()}_test_tdef_scores.csv", index=False)
    baselines = {
        "Post-hoc L2D": aligned_scores(POSTHOC / f"{dataset.lower()}_test_posthoc_l2d_scores.csv", test),
    }
    rows, intervals = [], []
    for budget in BUDGETS:
        preds = {}
        for method in ("Two-stage L2D", *COMPARISONS):
            if method == "Two-stage L2D":
                selected = topk_select(scores, budget)
            elif method in baselines:
                selected = topk_select(baselines[method], budget)
            else:
                selected = method_selected(reference, method, budget)
            summary = selection_summary(reference, selected)
            if summary["Selected"] != round(len(test) * budget):
                raise ValueError(f"Budget mismatch: {dataset}/{method}/{budget}")
            rows.append({"Dataset": dataset, "Budget": budget, "Method": method, **summary})
            preds[method] = final_pred(reference, selected)
        intervals.extend(bootstrap(test, dataset, budget, preds, draws))
    return rows, intervals, {
        "n_train": len(train), "n_dev": len(dev), "n_test": len(test),
        "response_groups": list(map(len, groups)), "features": features,
        "selected_C": chosen["C"], "thresholds": thresholds,
        "dev_C_grid": [{k: v for k, v in row.items() if k != "params"} for row in trials],
        "limitation": "Saved Di/De train predictions are in-sample, not response-grouped OOF",
        "objective": "I[Di correct]*log(1+exp(r-s0)) + I[De correct]*log(1+exp(s0-r)); s0=log max calibrated Di probability",
        "paper": "https://proceedings.neurips.cc/paper_files/paper/2023/hash/0b17d256cf1fe1cc084922a8c6b565b7-Abstract-Conference.html",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output_dir", type=Path, default=ROOT / "outputs/two_stage_l2d")
    parser.add_argument("--draws", type=int, default=2000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, intervals, protocol = [], [], {}
    for dataset, subdir in DATASET_DIRS.items():
        current, boot, details = evaluate(dataset, SOURCE / subdir, args.output_dir, args.draws)
        rows.extend(current)
        intervals.extend(boot)
        protocol[dataset] = details
    pd.DataFrame(rows).to_csv(args.output_dir / "matched_budget_metrics.csv", index=False)
    pd.DataFrame(intervals).to_csv(args.output_dir / "response_grouped_bootstrap.csv", index=False)
    (args.output_dir / "protocol.json").write_text(json.dumps(protocol, indent=2))
    print(pd.DataFrame(rows).to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
