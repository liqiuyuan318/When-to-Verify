#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""Additional routing analyses for the LaaB submission.

This script produces:
  1. Paired bootstrap confidence intervals and significance tests.
  2. Budget-curve metrics and figures.
  3. Router feature-ablation summaries from already trained policy outputs.

All metrics are recomputed from per-example predictions. Random routing is
averaged over a fixed seed set, matching the main-table convention.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROUTE_METHODS = [
    "Random",
    "Risk",
    "Uncertainty",
    "Learned-Benefit",
    "Net-Gain",
]

SELECTIVE_METHODS = [
    "Risk",
    "Uncertainty",
    "Learned-Benefit",
    "Net-Gain",
]

FEATURE_SPECS = [
    ("Score-only", "score_only"),
    ("Score + text", "score_text"),
    ("Full", "full"),
    ("Score + encoder", "score_encoder"),
    ("Full + encoder", "full_encoder"),
]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def f1_binary(y: np.ndarray, pred: np.ndarray, positive_label: int) -> float:
    tp = int(((y == positive_label) & (pred == positive_label)).sum())
    fp = int(((y != positive_label) & (pred == positive_label)).sum())
    fn = int(((y == positive_label) & (pred != positive_label)).sum())
    denom = 2 * tp + fp + fn
    return 0.0 if denom == 0 else float((2 * tp) / denom)


def metric_from_pred(y: np.ndarray, pred: np.ndarray, metric: str) -> float:
    if metric == "Macro-F1":
        return 0.5 * (f1_binary(y, pred, 0) + f1_binary(y, pred, 1))
    if metric == "Hallu-F1":
        return f1_binary(y, pred, 0)
    raise ValueError(metric)


def all_prediction_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    hallu_mask = y == 0
    miss = float(((pred == 1) & hallu_mask).sum() / max(int(hallu_mask.sum()), 1))
    return {
        "Macro-F1": metric_from_pred(y, pred, "Macro-F1"),
        "Hallu-F1": metric_from_pred(y, pred, "Hallu-F1"),
        "Miss Rate": miss,
    }


def topk_select(score: np.ndarray, budget: float) -> np.ndarray:
    score = np.asarray(score, dtype=float)
    n = len(score)
    k = int(round(n * float(budget)))
    k = max(0, min(k, n))
    selected = np.zeros(n, dtype=bool)
    if k:
        order = np.argsort(-score, kind="mergesort")
        selected[order[:k]] = True
    return selected


def random_select(n: int, budget: float, seed: int) -> np.ndarray:
    k = int(round(n * float(budget)))
    k = max(0, min(k, n))
    selected = np.zeros(n, dtype=bool)
    if k:
        rng = np.random.default_rng(seed)
        selected[rng.permutation(n)[:k]] = True
    return selected


def load_policy_score(path: Path, name: str) -> pd.DataFrame | None:
    if not path.exists():
        return None
    df = pd.read_csv(path)
    if "id" not in df.columns or "policy_score" not in df.columns:
        raise ValueError(f"{path} must contain id and policy_score columns.")
    out = df[["id", "policy_score"]].copy()
    out["id"] = out["id"].astype(str)
    return out.rename(columns={"policy_score": name})


def load_ablation_dir(ablation_dir: Path) -> pd.DataFrame:
    data_path = ablation_dir / "test_target_ablation_data.csv"
    if not data_path.exists():
        raise FileNotFoundError(data_path)

    df = pd.read_csv(data_path)
    df["id"] = df["id"].astype(str)

    required = [
        "id",
        "label",
        "di_pred",
        "de_pred",
        "di_score_supported",
        "de_score_supported",
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"{data_path} missing columns: {missing}")

    benefit = load_policy_score(
        ablation_dir / "verification_benefit" / "test_policy_scores.csv",
        "benefit_score",
    )
    net_gain = load_policy_score(
        ablation_dir / "verification_net_gain" / "test_policy_scores.csv",
        "net_gain_score",
    )

    if benefit is not None:
        df = df.merge(benefit, on="id", how="left", validate="one_to_one")
    if net_gain is not None:
        df = df.merge(net_gain, on="id", how="left", validate="one_to_one")

    return df


def method_selected(
    df: pd.DataFrame,
    method: str,
    budget: float,
    random_seed: int | None = None,
) -> np.ndarray:
    n = len(df)
    p_i = df["di_score_supported"].astype(float).to_numpy()

    if method == "Raw Di":
        return np.zeros(n, dtype=bool)
    if method == "Full De":
        return np.ones(n, dtype=bool)
    if method == "Random":
        if random_seed is None:
            raise ValueError("random_seed is required for Random.")
        return random_select(n, budget, random_seed)
    if method == "Risk":
        return topk_select(1.0 - p_i, budget)
    if method == "Uncertainty":
        return topk_select(1.0 - np.abs(2.0 * p_i - 1.0), budget)
    if method == "Learned-Benefit":
        if "benefit_score" not in df.columns:
            raise ValueError("Missing benefit_score.")
        return topk_select(df["benefit_score"].fillna(0.0).to_numpy(), budget)
    if method == "Net-Gain":
        if "net_gain_score" not in df.columns:
            raise ValueError("Missing net_gain_score.")
        return topk_select(df["net_gain_score"].fillna(0.0).to_numpy(), budget)
    raise ValueError(method)


def final_pred(df: pd.DataFrame, selected: np.ndarray) -> np.ndarray:
    di_pred = df["di_pred"].astype(int).to_numpy()
    de_pred = df["de_pred"].astype(int).to_numpy()
    return np.where(selected, de_pred, di_pred)


def selection_summary(df: pd.DataFrame, selected: np.ndarray) -> dict[str, float]:
    y = df["label"].astype(int).to_numpy()
    pred = final_pred(df, selected)
    out = all_prediction_metrics(y, pred)

    di_pred = df["di_pred"].astype(int).to_numpy()
    de_pred = df["de_pred"].astype(int).to_numpy()
    fix = int((selected & (di_pred != y) & (de_pred == y)).sum())
    brk = int((selected & (di_pred == y) & (de_pred != y)).sum())
    out.update(
        {
            "Fix": float(fix),
            "Break": float(brk),
            "Net": float(fix - brk),
            "Selected": float(selected.sum()),
            "N": float(len(df)),
        }
    )
    return out


def mean_dict(rows: list[dict[str, float]]) -> dict[str, float]:
    return {
        key: float(np.mean([float(row[key]) for row in rows]))
        for key in rows[0]
    }


def method_metric(
    y: np.ndarray,
    pred_by_method: dict[str, np.ndarray | list[np.ndarray]],
    method: str,
    metric: str,
    idx: np.ndarray | None = None,
) -> float:
    yy = y if idx is None else y[idx]
    pred_obj = pred_by_method[method]
    if isinstance(pred_obj, list):
        vals = []
        for pred in pred_obj:
            pp = pred if idx is None else pred[idx]
            vals.append(metric_from_pred(yy, pp, metric))
        return float(np.mean(vals))
    pp = pred_obj if idx is None else pred_obj[idx]
    return metric_from_pred(yy, pp, metric)


def bootstrap_metric_ci(
    y: np.ndarray,
    pred_by_method: dict[str, np.ndarray | list[np.ndarray]],
    methods: list[str],
    metrics: list[str],
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(y)
    idx_all = np.arange(n)
    rows = []

    for method in methods:
        for metric in metrics:
            point = method_metric(y, pred_by_method, method, metric)
            vals = np.empty(n_boot, dtype=float)
            for b in range(n_boot):
                idx = rng.choice(idx_all, size=n, replace=True)
                vals[b] = method_metric(y, pred_by_method, method, metric, idx)
            lo, hi = np.percentile(vals, [2.5, 97.5])
            rows.append(
                {
                    "Method": method,
                    "Metric": metric,
                    "Score": float(point),
                    "CI95 Low": float(lo),
                    "CI95 High": float(hi),
                }
            )

    return pd.DataFrame(rows)


def paired_bootstrap_tests(
    y: np.ndarray,
    pred_by_method: dict[str, np.ndarray | list[np.ndarray]],
    methods_a: list[str],
    baselines: list[str],
    metrics: list[str],
    n_boot: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    n = len(y)
    idx_all = np.arange(n)
    rows = []

    for method_a in methods_a:
        for method_b in baselines:
            for metric in metrics:
                score_a = method_metric(y, pred_by_method, method_a, metric)
                score_b = method_metric(y, pred_by_method, method_b, metric)
                diff_point = score_a - score_b
                diffs = np.empty(n_boot, dtype=float)
                for b in range(n_boot):
                    idx = rng.choice(idx_all, size=n, replace=True)
                    diffs[b] = (
                        method_metric(y, pred_by_method, method_a, metric, idx)
                        - method_metric(y, pred_by_method, method_b, metric, idx)
                    )
                lo, hi = np.percentile(diffs, [2.5, 97.5])
                p = 2.0 * min(float(np.mean(diffs <= 0.0)), float(np.mean(diffs >= 0.0)))
                rows.append(
                    {
                        "Method A": method_a,
                        "Method B": method_b,
                        "Metric": metric,
                        "Score A": float(score_a),
                        "Score B": float(score_b),
                        "Diff": float(diff_point),
                        "CI95 Low": float(lo),
                        "CI95 High": float(hi),
                        "p_bootstrap": float(min(p, 1.0)),
                        "Significant 95": bool(lo > 0.0 or hi < 0.0),
                    }
                )

    return pd.DataFrame(rows)


def build_pred_bundle(
    df: pd.DataFrame,
    budget: float,
    random_seeds: list[int],
) -> dict[str, np.ndarray | list[np.ndarray]]:
    out: dict[str, np.ndarray | list[np.ndarray]] = {}
    out["Raw Di"] = final_pred(df, method_selected(df, "Raw Di", 0.0))
    out["Full De"] = final_pred(df, method_selected(df, "Full De", 1.0))
    out["Random"] = [
        final_pred(df, method_selected(df, "Random", budget, random_seed=seed))
        for seed in random_seeds
    ]
    for method in SELECTIVE_METHODS:
        out[method] = final_pred(df, method_selected(df, method, budget))
    return out


def run_bootstrap(
    datasets: dict[str, Path],
    out_dir: Path,
    budget: float,
    random_seeds: list[int],
    n_boot: int,
    seed: int,
) -> None:
    ci_rows = []
    test_rows = []
    metrics = ["Macro-F1", "Hallu-F1"]
    methods_for_ci = ["Raw Di", "Random", *SELECTIVE_METHODS, "Full De"]

    for dataset, base_dir in datasets.items():
        df = load_ablation_dir(base_dir)
        y = df["label"].astype(int).to_numpy()
        pred_by_method = build_pred_bundle(df, budget, random_seeds)

        ci = bootstrap_metric_ci(
            y=y,
            pred_by_method=pred_by_method,
            methods=methods_for_ci,
            metrics=metrics,
            n_boot=n_boot,
            seed=seed,
        )
        ci.insert(0, "Dataset", dataset)
        ci.insert(2, "Budget", budget)
        ci.insert(3, "N", len(df))
        ci.insert(4, "Num Hallucinated", int((y == 0).sum()))
        ci_rows.append(ci)

        tests = paired_bootstrap_tests(
            y=y,
            pred_by_method=pred_by_method,
            methods_a=SELECTIVE_METHODS,
            baselines=["Raw Di", "Random"],
            metrics=metrics,
            n_boot=n_boot,
            seed=seed + 17,
        )
        tests.insert(0, "Dataset", dataset)
        tests.insert(3, "Budget", budget)
        tests.insert(4, "N", len(df))
        tests.insert(5, "Num Hallucinated", int((y == 0).sum()))
        test_rows.append(tests)

    ci_df = pd.concat(ci_rows, ignore_index=True)
    tests_df = pd.concat(test_rows, ignore_index=True)
    ci_df.to_csv(out_dir / "bootstrap_metric_ci.csv", index=False)
    tests_df.to_csv(out_dir / "paired_bootstrap_tests.csv", index=False)
    write_bootstrap_tex(ci_df, tests_df, out_dir / "bootstrap_significance_table.tex")


def run_budget_curve(
    datasets: dict[str, Path],
    out_dir: Path,
    budgets: list[float],
    random_seeds: list[int],
) -> None:
    rows = []
    for dataset, base_dir in datasets.items():
        df = load_ablation_dir(base_dir)
        n = len(df)

        for budget in budgets:
            for method in ROUTE_METHODS:
                if method == "Random":
                    seed_rows = []
                    for seed in random_seeds:
                        selected = method_selected(df, method, budget, random_seed=seed)
                        seed_rows.append(selection_summary(df, selected))
                    metrics = mean_dict(seed_rows)
                else:
                    selected = method_selected(df, method, budget)
                    metrics = selection_summary(df, selected)
                rows.append(
                    {
                        "Dataset": dataset,
                        "Method": method,
                        "Budget": float(budget),
                        "BudgetPercent": 100.0 * float(budget),
                        **metrics,
                    }
                )

        rows.append(
            {
                "Dataset": dataset,
                "Method": "Raw Di",
                "Budget": 0.0,
                "BudgetPercent": 0.0,
                **selection_summary(df, np.zeros(n, dtype=bool)),
            }
        )
        rows.append(
            {
                "Dataset": dataset,
                "Method": "Full De",
                "Budget": 1.0,
                "BudgetPercent": 100.0,
                **selection_summary(df, np.ones(n, dtype=bool)),
            }
        )

    budget_df = pd.DataFrame(rows)
    budget_df.to_csv(out_dir / "budget_curve_metrics.csv", index=False)
    write_budget_curve_tex(budget_df, out_dir / "budget_curve_hallu_f1_table.tex")
    plot_budget_curve(budget_df, out_dir, metric="Hallu-F1")
    plot_budget_curve(budget_df, out_dir, metric="Macro-F1")


def plot_budget_curve(df: pd.DataFrame, out_dir: Path, metric: str) -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    datasets = list(dict.fromkeys(df["Dataset"].tolist()))
    colors = {
        "Random": "#8C8C8C",
        "Risk": "#4C78A8",
        "Uncertainty": "#59A14F",
        "Learned-Benefit": "#F28E2B",
        "Net-Gain": "#B07AA1",
    }
    markers = {
        "Random": "o",
        "Risk": "s",
        "Uncertainty": "^",
        "Learned-Benefit": "D",
        "Net-Gain": "P",
    }

    fig, axes = plt.subplots(1, len(datasets), figsize=(9.2, 3.8), sharey=True)
    if len(datasets) == 1:
        axes = [axes]

    all_vals = []
    for ax, dataset in zip(axes, datasets):
        sub = df[df["Dataset"] == dataset]
        route_sub = sub[sub["Method"].isin(ROUTE_METHODS)]
        raw_v = float(sub[sub["Method"] == "Raw Di"][metric].iloc[0])
        full_v = float(sub[sub["Method"] == "Full De"][metric].iloc[0])
        all_vals.extend(route_sub[metric].astype(float).tolist())
        all_vals.extend([raw_v, full_v])

        for method in ROUTE_METHODS:
            cur = route_sub[route_sub["Method"] == method].sort_values("BudgetPercent")
            ax.plot(
                cur["BudgetPercent"].to_numpy(),
                cur[metric].to_numpy(),
                label=method,
                color=colors[method],
                marker=markers[method],
                linewidth=1.7,
                markersize=4.6,
            )

        ax.axhline(raw_v, color="#333333", linewidth=1.1, linestyle="--")
        ax.axhline(full_v, color="#333333", linewidth=1.2, linestyle="-.")
        ax.text(99, raw_v, r"Raw $D_i$", ha="right", va="bottom", fontsize=9)
        ax.text(99, full_v, r"Full $D_e$", ha="right", va="bottom", fontsize=9)
        ax.set_title(dataset)
        ax.set_xlabel("Verifier budget (%)")
        ax.set_xticks([0, 30, 50, 70, 100])
        ax.grid(axis="y", alpha=0.25, linewidth=0.7)

    axes[0].set_ylabel(metric)
    ymin = max(0.0, np.floor((min(all_vals) - 0.04) * 20) / 20)
    ymax = min(1.0, np.ceil((max(all_vals) + 0.04) * 20) / 20)
    for ax in axes:
        ax.set_ylim(ymin, ymax)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=5,
        frameon=False,
        bbox_to_anchor=(0.5, -0.08),
    )
    fig.tight_layout(rect=[0, 0.12, 1, 1])

    suffix = metric.lower().replace("-", "_")
    fig.savefig(out_dir / f"budget_curve_{suffix}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"budget_curve_{suffix}.png", dpi=300, bbox_inches="tight")
    plt.close(fig)


def collect_feature_ablation(
    datasets: dict[str, Path],
    feature_root: Path,
    encoder_root: Path,
    out_dir: Path,
    budget: float,
) -> None:
    rows = []
    for dataset, default_dir in datasets.items():
        ds_key = "factscore" if dataset == "FActScore" else "felm_503"
        for feature_label, feature_key in FEATURE_SPECS:
            if feature_key == "full":
                ablation_dir = feature_root / ds_key / feature_key
                if not ablation_dir.exists():
                    ablation_dir = default_dir
            elif feature_key == "full_encoder":
                ablation_dir = feature_root / ds_key / feature_key
                if not ablation_dir.exists():
                    ablation_dir = encoder_root / ds_key
            else:
                ablation_dir = feature_root / ds_key / feature_key

            if not ablation_dir.exists():
                continue

            try:
                df = load_ablation_dir(ablation_dir)
            except FileNotFoundError:
                continue

            for router_name, method in [
                ("Learned-Benefit", "Learned-Benefit"),
                ("Net-Gain", "Net-Gain"),
            ]:
                if method == "Learned-Benefit" and "benefit_score" not in df.columns:
                    continue
                if method == "Net-Gain" and "net_gain_score" not in df.columns:
                    continue
                selected = method_selected(df, method, budget)
                metrics = selection_summary(df, selected)
                rows.append(
                    {
                        "Dataset": dataset,
                        "Router": router_name,
                        "Feature Set": feature_label,
                        "Feature Key": feature_key,
                        "Budget": budget,
                        **metrics,
                    }
                )

    feat_df = pd.DataFrame(rows)
    feat_df.to_csv(out_dir / "router_feature_ablation_50.csv", index=False)
    write_feature_ablation_tex(feat_df, out_dir / "router_feature_ablation_50_table.tex")


def fmt_num(x: float, digits: int = 3) -> str:
    return f"{float(x):.{digits}f}"


def fmt_ci(row: pd.Series) -> str:
    return (
        f"{fmt_num(row['Score'])} "
        f"[{fmt_num(row['CI95 Low'])}, {fmt_num(row['CI95 High'])}]"
    )


def fmt_p(p: float) -> str:
    if p < 0.001:
        return "$<0.001$"
    return f"{p:.3f}"


def write_bootstrap_tex(ci_df: pd.DataFrame, tests_df: pd.DataFrame, path: Path) -> None:
    rows = []
    focus_methods = ["Learned-Benefit", "Net-Gain"]
    for dataset in ["FActScore", "FELM"]:
        for method in focus_methods:
            macro = ci_df[
                (ci_df["Dataset"] == dataset)
                & (ci_df["Method"] == method)
                & (ci_df["Metric"] == "Macro-F1")
            ].iloc[0]
            hallu = ci_df[
                (ci_df["Dataset"] == dataset)
                & (ci_df["Method"] == method)
                & (ci_df["Metric"] == "Hallu-F1")
            ].iloc[0]
            t_macro_random = tests_df[
                (tests_df["Dataset"] == dataset)
                & (tests_df["Method A"] == method)
                & (tests_df["Method B"] == "Random")
                & (tests_df["Metric"] == "Macro-F1")
            ].iloc[0]
            t_hallu_random = tests_df[
                (tests_df["Dataset"] == dataset)
                & (tests_df["Method A"] == method)
                & (tests_df["Method B"] == "Random")
                & (tests_df["Metric"] == "Hallu-F1")
            ].iloc[0]
            t_macro_raw = tests_df[
                (tests_df["Dataset"] == dataset)
                & (tests_df["Method A"] == method)
                & (tests_df["Method B"] == "Raw Di")
                & (tests_df["Metric"] == "Macro-F1")
            ].iloc[0]
            t_hallu_raw = tests_df[
                (tests_df["Dataset"] == dataset)
                & (tests_df["Method A"] == method)
                & (tests_df["Method B"] == "Raw Di")
                & (tests_df["Metric"] == "Hallu-F1")
            ].iloc[0]

            rows.append(
                " & ".join(
                    [
                        dataset,
                        method,
                        fmt_ci(macro),
                        fmt_ci(hallu),
                        f"{fmt_num(t_macro_random['Diff'])} / {fmt_p(t_macro_random['p_bootstrap'])}",
                        f"{fmt_num(t_hallu_random['Diff'])} / {fmt_p(t_hallu_random['p_bootstrap'])}",
                        f"{fmt_num(t_macro_raw['Diff'])} / {fmt_p(t_macro_raw['p_bootstrap'])}",
                        f"{fmt_num(t_hallu_raw['Diff'])} / {fmt_p(t_hallu_raw['p_bootstrap'])}",
                    ]
                )
                + r" \\"
            )

    tex = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\renewcommand{\arraystretch}{1.05}
\begin{tabular}{llcccccc}
\toprule
\textbf{Dataset} & \textbf{Router}
& \textbf{Macro-F1 95\% CI}
& \textbf{Hallu-F1 95\% CI}
& \textbf{$\Delta$ Macro vs Rand. / $p$}
& \textbf{$\Delta$ Hallu vs Rand. / $p$}
& \textbf{$\Delta$ Macro vs Raw / $p$}
& \textbf{$\Delta$ Hallu vs Raw / $p$} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Paired bootstrap confidence intervals and significance tests at a 50\% verifier budget. Random routing is averaged over five fixed random seeds.}
\label{tab:routing_bootstrap_significance}
\end{table*}
"""
    path.write_text(tex, encoding="utf-8")


def write_budget_curve_tex(df: pd.DataFrame, path: Path) -> None:
    budgets = [30.0, 50.0, 70.0, 90.0]
    methods = ["Random", "Risk", "Uncertainty", "Learned-Benefit", "Net-Gain"]
    rows = []
    for dataset in ["FActScore", "FELM"]:
        for method in methods:
            vals = []
            for b in budgets:
                row = df[
                    (df["Dataset"] == dataset)
                    & (df["Method"] == method)
                    & (np.isclose(df["BudgetPercent"].astype(float), b))
                ].iloc[0]
                vals.append(fmt_num(row["Hallu-F1"]))
            rows.append(f"{dataset} & {method} & " + " & ".join(vals) + r" \\")

    tex = r"""\begin{table}[t]
\centering
\small
\setlength{\tabcolsep}{4.0pt}
\renewcommand{\arraystretch}{1.05}
\begin{tabular}{llcccc}
\toprule
\textbf{Dataset} & \textbf{Router}
& \textbf{30\%} & \textbf{50\%} & \textbf{70\%} & \textbf{90\%} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Hallu-F1 budget curve values. The full CSV includes 0\%, 10\%, 30\%, 50\%, 70\%, 90\%, and 100\% budgets and Macro-F1 values.}
\label{tab:routing_budget_curve_values}
\end{table}
"""
    path.write_text(tex, encoding="utf-8")


def write_feature_ablation_tex(df: pd.DataFrame, path: Path) -> None:
    if df.empty:
        path.write_text("% No feature-ablation rows found.\n", encoding="utf-8")
        return

    rows = []
    for dataset in ["FActScore", "FELM"]:
        for router in ["Learned-Benefit", "Net-Gain"]:
            sub = df[(df["Dataset"] == dataset) & (df["Router"] == router)]
            for feature_label, _ in FEATURE_SPECS:
                cur = sub[sub["Feature Set"] == feature_label]
                if cur.empty:
                    continue
                r = cur.iloc[0]
                rows.append(
                    " & ".join(
                        [
                            dataset,
                            router,
                            feature_label,
                            fmt_num(r["Macro-F1"]),
                            fmt_num(r["Hallu-F1"]),
                            fmt_num(r["Miss Rate"]),
                            str(int(round(float(r["Fix"])))),
                            str(int(round(float(r["Break"])))),
                            f"{float(r['Net']):+.0f}",
                        ]
                    )
                    + r" \\"
                )

    tex = r"""\begin{table*}[t]
\centering
\small
\setlength{\tabcolsep}{4.0pt}
\renewcommand{\arraystretch}{1.05}
\begin{tabular}{lllcccccc}
\toprule
\textbf{Dataset} & \textbf{Router} & \textbf{Features}
& \textbf{Macro-F1} & \textbf{Hallu-F1} & \textbf{Miss}
& \textbf{Fix} & \textbf{Break} & \textbf{Net} \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\caption{Router feature ablation at a 50\% verifier budget. Score-only uses only $D_i$ confidence-derived features; score+text adds shallow text statistics; full additionally includes benchmark metadata; encoder variants add frozen DeBERTa text embeddings when available.}
\label{tab:router_feature_ablation}
\end{table*}
"""
    path.write_text(tex, encoding="utf-8")


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in text.split(",") if x.strip()]


def parse_int_list(text: str) -> list[int]:
    return [int(x.strip()) for x in text.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    repo_root = Path(__file__).resolve().parents[2]
    parser.add_argument(
        "--out_dir",
        default=str(repo_root / "outputs" / "topvenue_additional_experiments_20260729"),
    )
    parser.add_argument(
        "--main_output_dir",
        default=str(repo_root / "outputs" / "net_gain_router_from_minimal_rerun_20260729"),
    )
    parser.add_argument(
        "--feature_root",
        default=str(repo_root / "outputs" / "router_feature_ablation_20260729"),
    )
    parser.add_argument(
        "--encoder_root",
        default=str(repo_root / "outputs" / "net_gain_router_encoder_main_2datasets"),
    )
    parser.add_argument("--budget", type=float, default=0.5)
    parser.add_argument("--budgets", default="0,0.1,0.3,0.5,0.7,0.9,1.0")
    parser.add_argument("--random_seeds", default="0,1,2,3,4")
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    ensure_dir(out_dir)

    main_output_dir = Path(args.main_output_dir)
    datasets = {
        "FActScore": main_output_dir / "factscore",
        "FELM": main_output_dir / "felm_503",
    }

    budgets = parse_float_list(args.budgets)
    random_seeds = parse_int_list(args.random_seeds)

    run_bootstrap(
        datasets=datasets,
        out_dir=out_dir,
        budget=args.budget,
        random_seeds=random_seeds,
        n_boot=args.n_boot,
        seed=args.seed,
    )
    run_budget_curve(
        datasets=datasets,
        out_dir=out_dir,
        budgets=budgets,
        random_seeds=random_seeds,
    )
    collect_feature_ablation(
        datasets=datasets,
        feature_root=Path(args.feature_root),
        encoder_root=Path(args.encoder_root),
        out_dir=out_dir,
        budget=args.budget,
    )

    print("Saved outputs to:", out_dir)


if __name__ == "__main__":
    main()
