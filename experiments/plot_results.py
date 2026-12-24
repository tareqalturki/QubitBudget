from __future__ import annotations

import csv
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

ROOT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = ROOT_DIR / "experiments" / "results"
CSV_PATH = RESULTS_DIR / "benchmark_results.csv"

# Colorblind-safe muted palette
COLORS = {
    "exact": "#2E4057",
    "greedy": "#C8553D",
    "local_search": "#2A9D8F",
}


def load_rows(csv_path: Path) -> list[dict[str, str]]:
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Benchmark CSV not found at {csv_path}. Run experiments/benchmark.py first."
        )
    with csv_path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def plot_overhead_vs_linear(rows: list[dict[str, str]], out_dir: Path) -> Path:
    targets = [("grid_4x4", "16"), ("random_er", "12")]
    labels = ["Grid 4x4 (N=16, B=4)", "Random ER (N=12, B=4)"]

    greedy_j, ls_j = [], []
    greedy_oh, ls_oh = [], []

    for family, n in targets:
        g_row = next(r for r in rows if r["family"] == family and r["num_qubits"] == n and r["algorithm"] == "greedy")
        l_row = next(r for r in rows if r["family"] == family and r["num_qubits"] == n and r["algorithm"] == "local_search")
        greedy_j.append(float(g_row["linear_score"]))
        ls_j.append(float(l_row["linear_score"]))
        greedy_oh.append(float(g_row["sampling_overhead"]))
        ls_oh.append(float(l_row["sampling_overhead"]))

    x = [0, 1]
    width = 0.34

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.6))

    # Left: Linear Score J(P)
    b1 = ax1.bar([i - width / 2 for i in x], greedy_j, width, label="greedy", color=COLORS["greedy"])
    b2 = ax1.bar([i + width / 2 for i in x], ls_j, width, label="local_search", color=COLORS["local_search"])
    ax1.set_title("Linear Score J(P) (Lower is Better)", fontweight="bold", pad=22)
    ax1.set_ylabel("J(P) = Q_max + N_cuts")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels)
    ax1.set_ylim(0, max(max(greedy_j), max(ls_j)) * 1.25)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.bar_label(b1, fmt="%.1f", padding=3, fontsize=9)
    ax1.bar_label(b2, fmt="%.1f", padding=3, fontsize=9)
    ax1.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
    )

    # Right: Sampling Overhead OH(P) (log scale)
    b3 = ax2.bar([i - width / 2 for i in x], greedy_oh, width, label="greedy", color=COLORS["greedy"])
    b4 = ax2.bar([i + width / 2 for i in x], ls_oh, width, label="local_search", color=COLORS["local_search"])
    ax2.set_yscale("log")
    ax2.set_title("Sampling Overhead OH(P) (Log Scale)", fontweight="bold", pad=22)
    ax2.set_ylabel("OH(P) = 3^(N_cuts)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels)
    ax2.set_ylim(top=max(max(greedy_oh), max(ls_oh)) * 4.0)
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.3)
    ax2.bar_label(b3, fmt="%.0f", padding=3, fontsize=9)
    ax2.bar_label(b4, fmt="%.0f", padding=3, fontsize=9)
    ax2.legend(
        frameon=False,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
    )

    fig.suptitle("QubitBudget: Modest Linear Gain vs. Exponential Overhead Reduction", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = out_dir / "overhead_vs_linear.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_optimality_gap_runtime(rows: list[dict[str, str]], out_dir: Path) -> Path:
    subset = [r for r in rows if r["family"] == "random_er" and r["num_qubits"] == "8"]
    order = ["exact", "greedy", "local_search"]
    ordered = [next(r for r in subset if r["algorithm"] == alg) for alg in order]

    alg_labels = [r["algorithm"] for r in ordered]
    runtimes = [float(r["runtime_ms"]) for r in ordered]
    overheads = [float(r["sampling_overhead"]) for r in ordered]
    bar_colors = [COLORS[a] for a in alg_labels]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.4))

    b1 = ax1.bar(alg_labels, overheads, color=bar_colors, width=0.55)
    ax1.set_title("Sampling Overhead on random_er (N=8, B=4)", fontweight="bold")
    ax1.set_ylabel("OH(P) = 3^(N_cuts)")
    ax1.set_ylim(0, max(overheads) * 1.18)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)
    ax1.bar_label(b1, fmt="%.0f", padding=3, fontsize=9)

    b2 = ax2.bar(alg_labels, runtimes, color=bar_colors, width=0.55)
    ax2.set_yscale("log")
    ax2.set_title("Runtime Comparison (Log Scale)", fontweight="bold")
    ax2.set_ylabel("Runtime (ms)")
    ax2.set_ylim(top=max(runtimes) * 4.0)
    ax2.grid(axis="y", which="both", linestyle="--", alpha=0.3)
    ax2.bar_label(b2, fmt="%.3f", padding=3, fontsize=9)

    fig.suptitle("Optimality vs. Speed on random_er (N=8, B=4)", fontsize=12, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    out_path = out_dir / "optimality_gap_runtime.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def plot_cut_scaling_by_family(rows: list[dict[str, str]], out_dir: Path) -> Path:
    def family_group(name: str) -> str:
        return "grid" if name.startswith("grid_") else name

    grouped: dict[tuple[str, str], list[tuple[int, int]]] = defaultdict(list)
    for r in rows:
        if r["algorithm"] in ("greedy", "local_search"):
            fam = family_group(r["family"])
            grouped[(fam, r["algorithm"])].append((int(r["num_qubits"]), int(r["cut_edges"])))

    families = ["ring", "grid", "barbell", "random_er"]
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 7.2))

    for ax, fam in zip(axes.flat, families):
        all_xs: list[int] = []
        for alg in ("greedy", "local_search"):
            pts = sorted(grouped[(fam, alg)], key=lambda p: p[0])
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            all_xs.extend(xs)
            marker = "o" if alg == "greedy" else "s"
            linestyle = "--" if alg == "greedy" else "-"
            ax.plot(xs, ys, marker=marker, linestyle=linestyle, color=COLORS[alg], label=alg, linewidth=2)

        if all_xs:
            ax.set_xticks(sorted(set(all_xs)))
        ax.set_title(f"Topology: {fam}", fontweight="bold")
        ax.set_xlabel("Number of Qubits (N)")
        ax.set_ylabel("Cut Edges (N_cuts)")
        ax.grid(True, linestyle="--", alpha=0.35)
        ax.legend(frameon=False)

    fig.suptitle("Cut-Edge Scaling Across Graph-State Families", fontsize=13, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out_path = out_dir / "cut_scaling_by_family.png"
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    return out_path


def main() -> None:
    rows = load_rows(CSV_PATH)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    p1 = plot_overhead_vs_linear(rows, RESULTS_DIR)
    p2 = plot_optimality_gap_runtime(rows, RESULTS_DIR)
    p3 = plot_cut_scaling_by_family(rows, RESULTS_DIR)

    print("Generated figures:")
    print(f"  - {p1}")
    print(f"  - {p2}")
    print(f"  - {p3}")


if __name__ == "__main__":
    main()