#!/usr/bin/env python3
"""Five-event metric-aware routing against matched-budget frozen baselines."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT / "claim_laab"))
from train_policy_targets_with_net_gain import build_model, get_features  # noqa: E402
from run_matched_budget_posthoc_l2d import (  # noqa: E402
    BUDGETS, DATASET_DIRS, audit_detector_thresholds, audit_splits, read_split,
)
from run_topvenue_additional_experiments import (  # noqa: E402
    final_pred, load_ablation_dir, mean_dict, method_selected, metric_from_pred,
    random_select, selection_summary, topk_select,
)

SOURCE = ROOT / "outputs/net_gain_router_from_minimal_rerun_20260729"
L2D = ROOT / "outputs/matched_budget_posthoc_l2d"
EVENTS = ("Neutral", "Fix-Hallu", "Fix-Supported", "Break-Hallu", "Break-Supported")
C_GRID = (0.01, 0.1, 1.0, 10.0)
CLASS_WEIGHTS = ("none", "balanced")
UTILITY_MODES = ("hallu", "macro", "joint")
BASELINES = ("Uncertainty", "Learned-Benefit", "Net-Gain", "Post-hoc L2D",
             "Four-event uniform", "Uniform weights (fixed model)")
METHODS = ("Raw Di", "Full De", "Random", "Risk", "Uncertainty", "Learned-Benefit",
           "Net-Gain", "Post-hoc L2D", "Four-event uniform",
           "Uniform weights (fixed model)", "Class-aware utility")


def response_groups(df: pd.DataFrame, dataset: str) -> np.ndarray:
    if dataset == "FELM":
        return df["group_id"].astype(str).to_numpy()
    ids = df["id"].astype(str)
    if not ids.str.match(r"^[^:]+:[^:]+:[^:]+:[^:]+$").all():
        raise ValueError("Unexpected FActScore ID format for response grouping")
    return ids.str.rsplit(":", n=2).str[0].to_numpy()


def event_labels(df: pd.DataFrame) -> np.ndarray:
    y = df.label.to_numpy(dtype=int)
    di = df.di_pred.to_numpy(dtype=int)
    de = df.de_pred.to_numpy(dtype=int)
    if not (set(y) <= {0, 1} and set(di) <= {0, 1} and set(de) <= {0, 1}):
        raise ValueError("Binary gold/Di/De labels required")
    events = np.zeros(len(df), dtype=int)
    events[(y == 0) & (di == 1) & (de == 0)] = 1
    events[(y == 1) & (di == 0) & (de == 1)] = 2
    events[(y == 0) & (di == 0) & (de == 1)] = 3
    events[(y == 1) & (di == 1) & (de == 0)] = 4
    return events


def marginal_utility(dev: pd.DataFrame, metric: str) -> np.ndarray:
    y = dev.label.to_numpy(dtype=int)
    di = dev.di_pred.to_numpy(dtype=int)
    baseline = metric_from_pred(y, di, metric)
    utility = np.zeros(5, dtype=float)
    for event, gold, initial in ((1, 0, 1), (2, 1, 0), (3, 0, 0), (4, 1, 1)):
        indices = np.flatnonzero((y == gold) & (di == initial))
        if not len(indices):
            raise ValueError(f"Cannot derive dev marginal utility for {EVENTS[event]}")
        changed = di.copy()
        changed[indices[0]] = 1 - initial
        utility[event] = metric_from_pred(y, changed, metric) - baseline
    if not (np.all(utility[1:3] > 0) and np.all(utility[3:] < 0)):
        raise ValueError(f"Unexpected F1 marginal signs: {utility}")
    return utility / np.max(np.abs(utility))


def utility_vectors(dev: pd.DataFrame) -> dict[str, np.ndarray]:
    hallu = marginal_utility(dev, "Hallu-F1")
    macro = marginal_utility(dev, "Macro-F1")
    joint = 0.5 * (hallu + macro)
    joint /= np.max(np.abs(joint))
    return {
        "hallu": hallu, "macro": macro, "joint": joint,
        "uniform": np.array([0, 1, 1, -1, -1], dtype=float),
    }


def utility_scores(model, frame: pd.DataFrame, features: list[str], weights: np.ndarray) -> np.ndarray:
    probabilities = model.predict_proba(frame[features])
    classes = model.named_steps["clf"].classes_
    if not np.array_equal(classes, np.arange(5)):
        raise ValueError(f"All five event classes required, got {classes}")
    return probabilities @ weights[classes]


def dev_criterion(dev: pd.DataFrame, scores: np.ndarray) -> dict:
    by_budget = []
    for budget in BUDGETS:
        summary = selection_summary(dev, topk_select(scores, budget))
        by_budget.append({"budget": budget, "macro_f1": summary["Macro-F1"],
                          "hallu_f1": summary["Hallu-F1"]})
    return {
        "mean_macro_f1": float(np.mean([row["macro_f1"] for row in by_budget])),
        "mean_hallu_f1": float(np.mean([row["hallu_f1"] for row in by_budget])),
        "mean_joint_f1": float(np.mean([0.5 * (row["macro_f1"] + row["hallu_f1"])
                                        for row in by_budget])),
        "by_budget": by_budget,
    }


def tune(train: pd.DataFrame, dev: pd.DataFrame, weights: dict[str, np.ndarray]):
    numeric, categorical = get_features(train, "full")
    features = numeric + categorical
    if get_features(dev, "full") != (numeric, categorical):
        raise ValueError("Train/dev router features differ")
    y = event_labels(train)
    if set(y) != set(range(5)):
        raise ValueError("Train set lacks an intervention class")
    records = []
    best = {}
    for class_weight in CLASS_WEIGHTS:
        for c in C_GRID:
            model, _, _ = build_model(train, "full", class_weight)
            model.set_params(clf__C=c, clf__multi_class="multinomial")
            start = time.perf_counter()
            model.fit(train[features], y)
            fit_seconds = time.perf_counter() - start
            start = time.perf_counter()
            probabilities = model.predict_proba(dev[features])
            inference_seconds = time.perf_counter() - start
            if not np.array_equal(model.named_steps["clf"].classes_, np.arange(5)):
                raise ValueError("Classifier omitted a class")
            for mode, utility in weights.items():
                scores = probabilities @ utility
                criterion = dev_criterion(dev, scores)
                record = {
                    "C": c, "class_weight": class_weight, "mode": mode,
                    "fit_seconds": fit_seconds, "dev_inference_seconds": inference_seconds,
                    **criterion,
                }
                records.append(record)
                if mode not in best or criterion["mean_joint_f1"] > best[mode]["criterion"]["mean_joint_f1"]:
                    best[mode] = {"model": model, "C": c, "class_weight": class_weight,
                                  "criterion": criterion, "fit_seconds": fit_seconds}
    chosen = max(UTILITY_MODES, key=lambda mode: best[mode]["criterion"]["mean_joint_f1"])
    return best[chosen], chosen, best["uniform"], features, records


def group_counts(y: np.ndarray, pred: np.ndarray, groups: np.ndarray, unique: np.ndarray) -> np.ndarray:
    group_index = pd.Categorical(groups, categories=unique).codes
    if (group_index < 0).any():
        raise ValueError("Unknown response group")
    counts = np.zeros((len(unique), 4), dtype=int)
    np.add.at(counts, (group_index, 2 * y + pred), 1)
    return counts


def f1_from_counts(counts: np.ndarray, metric: str) -> np.ndarray:
    n00, n01, n10, n11 = (counts[..., i] for i in range(4))
    hallu = np.divide(2 * n00, 2 * n00 + n01 + n10,
                      out=np.zeros_like(n00, dtype=float), where=(2 * n00 + n01 + n10) != 0)
    if metric == "Hallu-F1":
        return hallu
    supported = np.divide(2 * n11, 2 * n11 + n01 + n10,
                          out=np.zeros_like(n11, dtype=float), where=(2 * n11 + n01 + n10) != 0)
    if metric == "Macro-F1":
        return 0.5 * (hallu + supported)
    raise ValueError(metric)


def grouped_bootstrap(test: pd.DataFrame, dataset: str, prediction_sets: dict,
                      n_boot: int, seed: int) -> pd.DataFrame:
    y = test.label.to_numpy(dtype=int)
    groups = response_groups(test, dataset)
    unique = np.unique(groups)
    sampled = np.random.default_rng(seed).integers(0, len(unique), size=(n_boot, len(unique)))
    rows = []
    for budget, predictions in prediction_sets.items():
        tallies = {method: group_counts(y, pred, groups, unique) for method, pred in predictions.items()}
        for baseline in BASELINES:
            for metric in ("Macro-F1", "Hallu-F1"):
                a = f1_from_counts(tallies["Class-aware utility"].sum(axis=0), metric)
                b = f1_from_counts(tallies[baseline].sum(axis=0), metric)
                diffs = f1_from_counts(tallies["Class-aware utility"][sampled].sum(axis=1), metric) - \
                        f1_from_counts(tallies[baseline][sampled].sum(axis=1), metric)
                lo, hi = np.quantile(diffs, (0.025, 0.975))
                p = min(1.0, 2 * min(float(np.mean(diffs <= 0)), float(np.mean(diffs >= 0))))
                rows.append({
                    "Dataset": dataset, "Budget": budget, "Method A": "Class-aware utility",
                    "Method B": baseline, "Metric": metric, "Score A": float(a),
                    "Score B": float(b), "Diff": float(a - b),
                    "CI95 Low": float(lo), "CI95 High": float(hi),
                    "p_bootstrap": p, "Significant 95": bool(lo > 0 or hi < 0),
                    "response_groups": len(unique), "bootstrap_resamples": n_boot,
                })
    return pd.DataFrame(rows)


def read_l2d_scores(dataset: str, split: str, frame: pd.DataFrame, l2d_dir: Path) -> np.ndarray:
    path = l2d_dir / f"{dataset.lower()}_{split}_posthoc_l2d_scores.csv"
    scores = pd.read_csv(path, dtype={"id": str})
    if scores.id.duplicated().any() or set(scores.id) != set(frame.id):
        raise ValueError(f"L2D score IDs do not match {dataset}/{split}")
    return scores.set_index("id").loc[frame.id, "policy_score"].to_numpy(dtype=float)


def evaluate_dataset(dataset: str, base_dir: Path, l2d_dir: Path,
                     output_dir: Path, n_boot: int):
    train, dev, test = (read_split(base_dir, split) for split in ("train", "dev", "test"))
    reference = load_ablation_dir(base_dir)
    audit_splits(train, dev, test, reference)
    thresholds = audit_detector_thresholds((train, dev, test))
    group_sets = [set(response_groups(frame, dataset)) for frame in (train, dev, test)]
    if any(group_sets[a] & group_sets[b] for a, b in ((0, 1), (0, 2), (1, 2))):
        raise ValueError(f"Response-group leakage across splits for {dataset}")
    weights = utility_vectors(dev)
    selected, mode, uniform, features, tuning = tune(train, dev, weights)
    if get_features(test, "full") != get_features(train, "full"):
        raise ValueError("Train/test feature schema mismatch")
    pd.DataFrame(tuning).to_json(output_dir / f"{dataset.lower()}_dev_search.jsonl",
                                 orient="records", lines=True)

    scored = {}
    for variant, candidate, utility in (
        ("class_aware", selected, weights[mode]),
        ("four_event_uniform", uniform, weights["uniform"]),
        ("uniform_fixed_model", selected, weights["uniform"]),
    ):
        model = candidate["model"]
        scored[variant] = {}
        for split, frame in (("train", train), ("dev", dev), ("test", test)):
            start = time.perf_counter()
            probabilities = model.predict_proba(frame[features])
            duration = time.perf_counter() - start
            score = probabilities @ utility
            scored[variant][split] = score
            output = pd.DataFrame({"id": frame.id, "policy_score": score})
            for index, event in enumerate(EVENTS):
                output[f"p_{event.lower().replace('-', '_')}"] = probabilities[:, index]
            output.to_csv(output_dir / f"{dataset.lower()}_{split}_{variant}_scores.csv", index=False)
            if split == "test":
                candidate["test_inference_seconds"] = duration

    l2d_test = read_l2d_scores(dataset, "test", test, l2d_dir)
    if not np.isfinite(l2d_test).all():
        raise ValueError("Non-finite L2D scores")
    rows, pred_sets = [], {}
    n = len(test)
    for budget in BUDGETS:
        chosen = {
            "Raw Di": np.zeros(n, dtype=bool), "Full De": np.ones(n, dtype=bool),
            "Post-hoc L2D": topk_select(l2d_test, budget),
            "Four-event uniform": topk_select(scored["four_event_uniform"]["test"], budget),
            "Uniform weights (fixed model)": topk_select(scored["uniform_fixed_model"]["test"], budget),
            "Class-aware utility": topk_select(scored["class_aware"]["test"], budget),
        }
        for method in ("Risk", "Uncertainty", "Learned-Benefit", "Net-Gain"):
            chosen[method] = method_selected(reference, method, budget)
        pred_sets[budget] = {}
        for method in METHODS:
            if method == "Random":
                masks = [random_select(n, budget, seed) for seed in range(5)]
                summary = mean_dict([selection_summary(reference, mask) for mask in masks])
            else:
                mask = chosen[method]
                summary = selection_summary(reference, mask)
                pred_sets[budget][method] = final_pred(reference, mask)
            if method not in ("Raw Di", "Full De") and int(round(summary["Selected"])) != int(round(n * budget)):
                raise ValueError(f"Budget mismatch: {dataset}/{method}/{budget}")
            rows.append({"Dataset": dataset, "Budget": budget, "Method": method, **summary})
    bootstrap = grouped_bootstrap(test, dataset, pred_sets, n_boot, seed=42)
    details = {
        "dataset": dataset, "source_dir": str(base_dir), "l2d_scores_dir": str(l2d_dir),
        "train_n": len(train), "dev_n": len(dev), "test_n": len(test),
        "response_group_counts": dict(zip(("train", "dev", "test"), map(len, group_sets))),
        "train_event_counts": dict(zip(EVENTS, np.bincount(event_labels(train), minlength=5).tolist())),
        "dev_event_counts": dict(zip(EVENTS, np.bincount(event_labels(dev), minlength=5).tolist())),
        "test_event_counts_diagnostic_only": dict(zip(EVENTS, np.bincount(event_labels(test), minlength=5).tolist())),
        "numeric_and_categorical_features": features,
        "dev_selected_detector_thresholds": thresholds,
        "dev_marginal_utility_weights": {key: value.tolist() for key, value in weights.items()},
        "selected_utility_mode": mode,
        "selected_model": {key: selected[key] for key in ("C", "class_weight", "criterion", "fit_seconds", "test_inference_seconds")},
        "uniform_ablation_model": {key: uniform[key] for key in ("C", "class_weight", "criterion", "fit_seconds", "test_inference_seconds")},
        "sklearn_version": sklearn.__version__, "budget_rule": "stable Top-B, k=round(N*budget)",
        "dev_selection": "maximize mean of (Macro-F1 + Hallu-F1)/2 across 30/50/70%; no test tuning",
        "base_prediction_caveat": "Existing train-split Di/De predictions are not documented as response-grouped OOF; De train predictions are evaluated on its training set.",
    }
    return rows, bootstrap, details


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input_root", type=Path, default=SOURCE)
    parser.add_argument("--l2d_dir", type=Path, default=L2D)
    parser.add_argument("--output_dir", type=Path,
                        default=ROOT / "outputs/class_aware_utility_routing")
    parser.add_argument("--n_boot", type=int, default=2000)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows, bootstraps, details = [], [], {}
    for dataset, subdir in DATASET_DIRS.items():
        dataset_rows, bootstrap, detail = evaluate_dataset(
            dataset, args.input_root / subdir, args.l2d_dir, args.output_dir, args.n_boot
        )
        rows.extend(dataset_rows)
        bootstraps.append(bootstrap)
        details[dataset] = detail
        print(f"Completed {dataset}: mode={detail['selected_utility_mode']}, "
              f"C={detail['selected_model']['C']}, class_weight={detail['selected_model']['class_weight']}", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(args.output_dir / "matched_budget_metrics.csv", index=False)
    pd.concat(bootstraps, ignore_index=True).to_csv(
        args.output_dir / "response_grouped_paired_bootstrap.csv", index=False
    )
    (args.output_dir / "protocol.json").write_text(
        json.dumps(details, indent=2) + "\n", encoding="utf-8"
    )
    print(table[(table.Budget == 0.5) & table.Method.isin(
        ["Uncertainty", "Learned-Benefit", "Net-Gain", "Post-hoc L2D", "Four-event uniform",
         "Uniform weights (fixed model)", "Class-aware utility"]
    )][["Dataset", "Method", "Macro-F1", "Hallu-F1", "Fix", "Break"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
