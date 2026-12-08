#!/usr/bin/env python
# -*- coding: utf-8 -*-

import os
import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt



def ensure_dir(path):
    os.makedirs(path, exist_ok=True)


def set_publication_rc():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "font.size": 12,
        "axes.titlesize": 15,
        "axes.labelsize": 13,
        "xtick.labelsize": 12,
        "ytick.labelsize": 12,
        "legend.fontsize": 12,
        "axes.linewidth": 1.05,
        "grid.linewidth": 0.6,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 300,
    })


def nearest_value(df, dataset, method, budget_percent, metric):
    sub = df[(df["Dataset"] == dataset) & (df["Method"] == method)].copy()
    if sub.empty:
        raise ValueError(f"No rows for dataset={dataset}, method={method}")

    sub["_dist"] = (sub["BudgetPercent"].astype(float) - float(budget_percent)).abs()
    row = sub.sort_values("_dist").iloc[0]
    return float(row[metric])


def clean_axes(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="y", linestyle="-", linewidth=0.6, alpha=0.28)
    ax.set_axisbelow(True)


@plt.rc_context({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Liberation Serif", "DejaVu Serif"],
    "font.size": 10, "axes.titlesize": 11, "axes.labelsize": 10,
    "xtick.labelsize": 9.5, "ytick.labelsize": 9.5, "legend.fontsize": 9.5,
    "axes.linewidth": 0.65, "pdf.fonttype": 42, "savefig.bbox": None,
})
def plot_budget_grouped_bars(
    df,
    out_dir,
    metric="Hallu-F1",
    budgets=(10, 30, 50, 70, 90),
    zero_y=False,
):
    datasets = ["FActScore", "FELM"]
    methods = ["Random", "Risk", "Uncertainty", "Learned-Benefit"]

    # Pure solid colors, publication-friendly.
    colors = {
        "Random": "#9A9A9A",
        "Risk": "#4C78A8",
        "Uncertainty": "#59A14F",
        "Learned-Benefit": "#F28E2B",
    }

    fig, axes = plt.subplots(
        1,
        len(datasets),
        figsize=(3.25, 2.55),  # final single-column size, including both legends
        sharey=(metric != "Miss Rate"),
    )
    fig.subplots_adjust(left=0.155, right=0.985, top=0.895, bottom=0.36, wspace=0.15)

    all_values = []

    for ax, dataset in zip(axes, datasets):
        x = np.arange(len(budgets))
        width = 0.18
        offsets = (np.arange(len(methods)) - (len(methods) - 1) / 2.0) * width

        raw_v = nearest_value(df, dataset, "Random", 0, metric)
        full_v = nearest_value(df, dataset, "Random", 100, metric)

        for j, method in enumerate(methods):
            vals = [nearest_value(df, dataset, method, b, metric) for b in budgets]
            all_values.extend(vals)

            ax.bar(
                x + offsets[j],
                vals,
                width=width,
                label=method,
                color=colors[method],
                edgecolor="white",
                linewidth=0.3,
                alpha=0.98,
            )

        raw_line = ax.axhline(
            raw_v,
            linestyle="--",
            linewidth=0.85,
            color="#333333",
            alpha=0.82,
        )
        full_line = ax.axhline(
            full_v,
            linestyle="-.",
            linewidth=0.85,
            color="#333333",
            alpha=0.82,
        )

        ax.set_title(dataset, pad=4, fontweight="semibold")
        ax.set_xticks(x)
        ax.set_xticklabels([str(int(b)) for b in budgets])
        ax.tick_params(length=2.3, width=0.65, pad=2)
        clean_axes(ax)

        all_values.extend([raw_v, full_v])

    axes[0].set_ylabel(metric, labelpad=2)

    if zero_y:
        ymin = 0.0
    else:
        ymin = max(0.0, np.floor((min(all_values) - 0.055) * 20) / 20)

    ymax = min(1.0, np.ceil((max(all_values) + 0.055) * 20) / 20)

    for ax in axes:
        ax.set_ylim(ymin, ymax)

    fig.text(0.57, 0.235, "Verifier budget (%)", ha="center", va="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=4,
        frameon=False,
        bbox_to_anchor=(0.5, 0.102),
        borderaxespad=0, borderpad=0.2,
        columnspacing=0.65, handlelength=0.8, handletextpad=0.3,
    )
    fig.legend(
        [raw_line, full_line], ["Raw (0% budget)", "Full (100% budget)"],
        loc="lower center", bbox_to_anchor=(0.5, 0.018), ncol=2, frameon=False,
        borderaxespad=0, borderpad=0.2, columnspacing=1.3,
        handlelength=2, handletextpad=0.4,
    )

    suffix = metric.lower().replace(" ", "_").replace("-", "_")
    budget_suffix = "_".join(str(int(b)) for b in budgets)

    pdf_path = os.path.join(
        out_dir,
        f"figure1_budget_grouped_bars_clean_{suffix}_b{budget_suffix}.pdf",
    )
    png_path = os.path.join(
        out_dir,
        f"figure1_budget_grouped_bars_clean_{suffix}_b{budget_suffix}.png",
    )

    fig.savefig(pdf_path)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    print("Saved:", pdf_path)
    print("Saved:", png_path)


