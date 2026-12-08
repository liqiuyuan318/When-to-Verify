#!/usr/bin/env python
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib import patheffects
from matplotlib.patches import Rectangle


DEFAULT_DATASETS = {
    name: Path(__file__).resolve().parents[1] / "data" / key / "test.csv.gz"
    for name, key in [("FActScore", "factscore"), ("FELM", "felm")]
}

DATASET_ORDER = ["FActScore", "FELM"]

CELL_STYLE = {
    "Both correct": {"face": "#d8ead2", "edge": "#b3d6a7"},
    "Break": {"face": "#f3c7c6", "edge": "#df9c9a"},
    "Fix": {"face": "#bfe3c1", "edge": "#8ecb93"},
    "Both wrong": {"face": "#e6e6e6", "edge": "#c9c9c9"},
}

DISPLAY_LABEL = {
    "Both correct": "Both\ncorrect",
    "Break": "Harmful\nOverride",
    "Fix": "Correction",
    "Both wrong": "Both\nwrong",
    "Net": "Net Correctness Change",
}

DISPLAY_FONT_SIZE = {
    "Both correct": 12.0,
    "Break": 11.4,
    "Fix": 12.6,
    "Both wrong": 12.0,
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 11.0,
        "axes.titlesize": 15.0,
        "axes.labelsize": 12.0,
        "xtick.labelsize": 11.0,
        "ytick.labelsize": 11.0,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "savefig.dpi": 400,
    }
)


def load_counts(path):
    df = pd.read_csv(path)

    required = ["label", "di_pred", "de_pred"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing columns {missing} in {path}. Columns={df.columns.tolist()}")

    y = df["label"].astype(int).to_numpy()
    di = df["di_pred"].astype(int).to_numpy()
    de = df["de_pred"].astype(int).to_numpy()

    di_correct = di == y
    de_correct = de == y

    both_correct = int((di_correct & de_correct).sum())
    break_count = int((di_correct & ~de_correct).sum())
    fix_count = int((~di_correct & de_correct).sum())
    both_wrong = int((~di_correct & ~de_correct).sum())

    n = len(df)

    return {
        "N": n,
        "Both correct": both_correct,
        "Break": break_count,
        "Fix": fix_count,
        "Both wrong": both_wrong,
        "Net": fix_count - break_count,
        "matrix": np.array(
            [
                [both_correct, break_count],
                [fix_count, both_wrong],
            ],
            dtype=int,
        ),
    }


def draw_panel(ax, dataset, stats, panel_label):
    mat = stats["matrix"]
    n = stats["N"]

    labels = [
        ["Both correct", "Break"],
        ["Fix", "Both wrong"],
    ]

    for i in range(2):
        for j in range(2):
            name = labels[i][j]
            style = CELL_STYLE[name]
            ax.add_patch(
                Rectangle(
                    (j - 0.5, i - 0.5),
                    1,
                    1,
                    facecolor=style["face"],
                    edgecolor=style["edge"],
                    linewidth=1.25,
                    zorder=0,
                )
            )

    for i in range(2):
        for j in range(2):
            name = labels[i][j]
            count = mat[i, j]
            pct = 100.0 * count / max(n, 1)
            emphasize = name in {"Fix", "Break"}
            pct_size = 16.0 if emphasize else 15.0
            display_name = DISPLAY_LABEL[name]
            ax.text(
                j,
                i - 0.30,
                display_name,
                ha="center",
                va="center",
                fontsize=DISPLAY_FONT_SIZE.get(name, 10.4),
                fontweight="semibold" if emphasize else "medium",
                linespacing=0.90,
                color="#1d1d1d",
            )
            ax.text(
                j,
                i + 0.10,
                f"{pct:.1f}%",
                ha="center",
                va="center",
                fontsize=pct_size,
                fontweight="bold",
                color="#111111",
            )
            ax.text(
                j,
                i + 0.36,
                f"n={count:,}",
                ha="center",
                va="center",
                fontsize=9.8,
                color="#4b4b4b",
            )

    ax.set_xticks([0, 1])
    ax.set_xticklabels([r"$D_e$ correct", r"$D_e$ wrong"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels([r"$D_i$ correct", r"$D_i$ wrong"])

    net = stats["Net"]
    net_color = "#238443" if net >= 0 else "#b2182b"
    ax.set_title(f"{panel_label} {dataset}", fontweight="bold", pad=9)
    ax.text(
        0.5,
        -0.16,
        (
            f"N={n:,}\n"
            f"Correction: {stats['Fix']:,}\n"
            f"Harmful Override: {stats['Break']:,}\n"
            f"{DISPLAY_LABEL['Net']}: {net:+,}"
        ),
        ha="center",
        va="top",
        fontsize=9.6,
        linespacing=1.08,
        color=net_color,
        transform=ax.transAxes,
    )

    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1.5, -0.5)
    ax.set_aspect("equal")

    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.tick_params(length=0, pad=4)
    ax.grid(False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--output_dir",
        default="results",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=DATASET_ORDER,
        help="Plot order. Default: FActScore -> FELM.",
    )
    parser.add_argument(
        "--paths",
        nargs="*",
        default=None,
        help=(
            "Optional dataset=csv_path overrides, e.g. "
            "FELM=/path/test_target_ablation_data.csv"
        ),
    )
    args = parser.parse_args()

    dataset_paths = dict(DEFAULT_DATASETS)

    if args.paths:
        for item in args.paths:
            if "=" not in item:
                raise ValueError(f"Invalid --paths item: {item}. Expected dataset=path")
            k, v = item.split("=", 1)
            dataset_paths[k] = v

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    stats_by_dataset = {}

    for dataset in args.datasets:
        path = Path(dataset_paths[dataset])
        if not path.exists():
            raise FileNotFoundError(f"Missing input for {dataset}: {path}")

        stats = load_counts(path)
        stats_by_dataset[dataset] = stats

        all_rows.append({
            "Dataset": dataset,
            "N": stats["N"],
            "Both correct": stats["Both correct"],
            "Break": stats["Break"],
            "Fix": stats["Fix"],
            "Both wrong": stats["Both wrong"],
            "Net": stats["Net"],
        })

    summary = pd.DataFrame(all_rows)
    summary_path = out_dir / "figure1_transition_counts.csv"
    summary.to_csv(summary_path, index=False)

    fig_width = max(3.75 * len(args.datasets), 3.75)
    fig, axes = plt.subplots(
        1,
        len(args.datasets),
        figsize=(fig_width, 4.55),
    )

    if len(args.datasets) == 1:
        axes = [axes]

    panel_labels = ["(a)", "(b)", "(c)", "(d)", "(e)"]
    for idx, (ax, dataset, panel_label) in enumerate(zip(axes, args.datasets, panel_labels)):
        draw_panel(ax, dataset, stats_by_dataset[dataset], panel_label)
        if idx > 0:
            ax.set_yticklabels([])

    fig.subplots_adjust(left=0.095, right=0.985, top=0.84, bottom=0.27, wspace=0.04)

    pdf_path = out_dir / "figure1_transition_matrices.pdf"
    png_path = out_dir / "figure1_transition_matrices.png"

    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    # Outline the two left-hand row labels in PDF to avoid font substitution
    # during manuscript assembly. Other labels remain searchable text.
    for label in axes[0].get_yticklabels():
        label.set_path_effects([patheffects.Normal()])
    fig.savefig(pdf_path, bbox_inches="tight")
    plt.close(fig)

    print("=" * 100)
    print("Saved Figure 1:")
    print(pdf_path)
    print(png_path)
    print("Saved counts:")
    print(summary_path)
    print()
    print(summary.to_string(index=False))
    print("=" * 100)


if __name__ == "__main__":
    main()
