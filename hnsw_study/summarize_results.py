"""Create figures and aggregate the measured 50k experiment CSVs."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib

matplotlib.use("Agg")
from matplotlib import pyplot as plt


WIDTHS = (10, 20, 50, 100, 200)
METHODS = {
    "flat_nearest": ("Flat + nearest", "#1684db", "o", "--"),
    "flat_diversified": ("Flat + diversified", "#14a989", "s", "--"),
    "hnsw_nearest": ("HNSW + nearest", "#e78018", "^", "-"),
    "hnsw_diversified": ("HNSW + diversified", "#9561db", "D", "-"),
}
MEASURES = (
    "recall_at_k", "mean_query_ms", "p95_query_ms", "estimated_qps",
    "mean_query_distance_count", "build_seconds", "build_distance_count",
)


def load_run(path: Path, method: str) -> dict[int, dict[str, str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        rows = {
            int(row["ef_search"]): row
            for row in csv.DictReader(stream) if row["method"] == method
        }
    if tuple(sorted(rows)) != WIDTHS:
        raise ValueError(f"Unexpected efSearch values for {method} in {path}")
    return rows


def summarize(results: Path, output: Path):
    formal = results / "formal_50k"
    summary = {}
    measured_runs = {}
    for method in METHODS:
        paths = [results / "sift_50k.csv"] + [
            formal / f"main_seed{seed}_{method}.csv" for seed in (43, 44)
        ]
        runs = [load_run(path, method) for path in paths]
        measured_runs[method] = runs
        for width in WIDTHS:
            row = {"method": method, "ef_search": width, "runs": len(runs)}
            for metric in MEASURES:
                values = [float(run[width][metric]) for run in runs]
                row[f"{metric}_mean"] = mean(values)
                row[f"{metric}_sd"] = stdev(values)
                row[f"{metric}_min"] = min(values)
                row[f"{metric}_max"] = max(values)
            summary[method, width] = row
    with (output / "main_50k_summary.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(next(iter(summary.values()))))
        writer.writeheader()
        writer.writerows(summary.values())
    return summary, measured_runs


def save_figure(fig, figures: Path, name: str):
    for suffix in ("png", "svg"):
        fig.savefig(figures / f"{name}.{suffix}", dpi=220, bbox_inches="tight", pad_inches=.12)
    plt.close(fig)


def recall_axis(ax, lower: float):
    ax.set_ylim(lower, 101.2)
    ax.set_ylabel("Recall@10 (%)")
    ax.axhline(99, color="#a0aab9", linewidth=.9, linestyle=":", zorder=0)
    ax.grid(axis="y", color="#e1e7ef", linewidth=.8)


def plot_main(summary, figures: Path):
    fig, axes = plt.subplots(1, 3, figsize=(12.8, 4.5), sharex=True)
    fig.subplots_adjust(left=.07, right=.98, bottom=.18, top=.78, wspace=.29)
    fig.suptitle("Effect of query search width | SIFT 50k", y=.99)
    metrics = (
        ("recall_at_k", 100, "Recall@10 (%)"),
        ("mean_query_ms", 1, "Mean query latency (ms)"),
        ("mean_query_distance_count", 1, "Mean distance computations"),
    )
    positions = list(range(len(WIDTHS)))
    for ax, (metric, scale, ylabel) in zip(axes, metrics, strict=True):
        for method, (label, color, marker, style) in METHODS.items():
            values = [scale * summary[method, w][f"{metric}_mean"] for w in WIDTHS]
            ax.plot(
                positions, values, color=color, marker=marker, linestyle=style,
                markersize=5, linewidth=1.6, label=label,
            )
        ax.set_xticks(positions, WIDTHS)
        ax.set_xlabel("efSearch")
        ax.set_ylabel(ylabel)
        ax.grid(axis="y", color="#e1e7ef", linewidth=.8)
        if metric != "recall_at_k":
            ax.set_ylim(bottom=0)
    recall_axis(axes[0], 76)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, ncols=4, loc="upper center", bbox_to_anchor=(.5, .91))
    save_figure(fig, figures, "main_50k")


def plot_resources(summary, measured_runs, figures: Path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6), sharey=True)
    fig.subplots_adjust(left=.23, right=.96, bottom=.18, top=.80, wspace=.26)
    fig.suptitle("Index construction and adjacency storage | SIFT 50k", y=.985)
    positions = list(range(len(METHODS)))
    labels = [design[0] for design in METHODS.values()]
    colors = [design[1] for design in METHODS.values()]
    build = [summary[method, 10]["build_seconds_mean"] / 60 for method in METHODS]
    build_sd = [summary[method, 10]["build_seconds_sd"] / 60 for method in METHODS]
    graph = [
        mean(float(run[10]["graph_container_bytes"]) for run in measured_runs[method][1:]) / 2**20
        for method in METHODS
    ]
    for ax, values, unit, spread in zip(
        axes, (build, graph), ("Build time (min)", "Adjacency lists (MiB)"),
        (build_sd, None), strict=True,
    ):
        ax.barh(positions, values, color=colors, height=.54, xerr=spread, capsize=3)
        ax.set_xlim(0, max(values) * 1.24)
        ax.set_xlabel(unit)
        ax.grid(axis="x", color="#e1e7ef", linewidth=.8)
        ax.set_axisbelow(True)
        # Account for the error bars when placing the value labels.
        offsets = spread if spread is not None else [0] * len(values)
        for y, value, offset in zip(positions, values, offsets, strict=True):
            ax.text(value + offset + max(values) * .025, y, f"{value:.2f}", va="center")
    axes[0].set_yticks(positions, labels)
    axes[0].invert_yaxis()
    save_figure(fig, figures, "build_and_storage")


def plot_budgets(results: Path, figures: Path):
    formal = results / "formal_50k"
    baseline = formal / "main_seed43_hnsw_diversified.csv"
    families = (
        ("Connection budget", (("M = 8", "budget_m8.csv"), ("M = 16", None),
                               ("M = 32", "budget_m32.csv"))),
        ("Construction budget", (("efC = 50", "budget_efc50.csv"), ("efC = 100", None),
                                 ("efC = 200", "budget_efc200.csv"))),
        ("Dataset size", (("10k", "budget_n10000.csv"), ("25k", "budget_n25000.csv"),
                          ("50k", None))),
    )
    metrics = (
        ("recall_at_k", 100, "Recall@10 (%)"),
        ("mean_query_ms", 1, "Mean query latency (ms)"),
        ("mean_query_distance_count", 1, "Mean distance calculations\nper query"),
    )
    fig, axes = plt.subplots(3, 3, figsize=(12.8, 8.1), sharex=True, sharey="row")
    fig.subplots_adjust(left=.09, right=.98, bottom=.10, top=.81, wspace=.13, hspace=.20)
    fig.suptitle("Budget ablations by query search width | Seed 43", y=.98)
    positions = list(range(len(WIDTHS)))
    alternative_styles = (("#1684db", "o"), ("#14a989", "s"))
    for col, (title, variants) in enumerate(families):
        alternatives = iter(alternative_styles)
        for label, name in variants:
            if name:
                color, marker = next(alternatives)
                linestyle = "--"
            else:
                _, color, marker, linestyle = METHODS["hnsw_diversified"]
            run = load_run(formal / name if name else baseline, "hnsw_diversified")
            for row, (metric, scale, _) in enumerate(metrics):
                axes[row, col].plot(
                    positions, [scale * float(run[w][metric]) for w in WIDTHS],
                    color=color, marker=marker, linestyle=linestyle,
                    markersize=4.3, linewidth=1.6, label=label,
                )
        axes[0, col].set_title(title, y=1.23, fontsize=11)
        axes[0, col].legend(
            ncols=3, loc="lower center", bbox_to_anchor=(.5, 1.015),
            fontsize=8.5, columnspacing=1.0, handlelength=1.5,
        )
        recall_axis(axes[0, col], 76)
        axes[0, col].set_ylabel("")
        axes[2, col].set_xticks(positions, WIDTHS)
        axes[2, col].set_xlabel("efSearch")
        for row in (1, 2):
            axes[row, col].set_ylim(bottom=0)
            axes[row, col].grid(axis="y", color="#e1e7ef", linewidth=.8)
    for row, (_, _, label) in enumerate(metrics):
        axes[row, 0].set_ylabel(label)
    save_figure(fig, figures, "budget_ablations")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("results"))
    parser.add_argument("--output-dir", type=Path, default=Path("reports"))
    args = parser.parse_args()
    figures = args.output_dir / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 10,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#96a2af",
        "axes.labelcolor": "#233347",
        "text.color": "#233347",
        "xtick.color": "#465567",
        "ytick.color": "#465567",
        "legend.frameon": False,
        "figure.facecolor": "white",
        "svg.fonttype": "none",
    })
    summary, runs = summarize(args.input_dir, args.output_dir)
    plot_main(summary, figures)
    plot_resources(summary, runs, figures)
    plot_budgets(args.input_dir, figures)
    print(f"Wrote aggregate CSV and three figures to {args.output_dir}")


if __name__ == "__main__":
    main()
