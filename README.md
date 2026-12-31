# QubitBudget

![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25615799.svg)

**Preprint:** [Read on Zenodo](https://zenodo.org/records/25617638) (DOI: `10.5281/zenodo.25617638`) · **PDF:** [`docs/paper/main.pdf`](docs/paper/main.pdf)

**QubitBudget** is a lightweight, pure-Python research toolkit for **graph-state quantum circuit partitioning** under a strict per-block qubit budget ($Q_{\max} \le B$).

It models graph-state entanglement as an undirected graph $G = (V, E)$, enforces hard block-size feasibility, and contrasts a linear structural baseline score $J(P)$ against an exponential sampling overhead proxy $\text{OH}(P)$.

---

## Problem Formulation

Given an undirected graph $G = (V, E)$ representing qubits (vertices) and entangling gates (edges), a valid partition $P = \{V_1, V_2, \dots, V_k\}$ assigns every vertex to exactly one non-empty block subject to the hard budget constraint:

$$Q_{\max}(P) = \max_i |V_i| \le B$$

The number of cut (crossing) edges is:

$$N_{\text{cuts}}(P) = \bigl|\{(u, v) \in E : \text{block}(u) \neq \text{block}(v)\}\bigr|$$

QubitBudget evaluates every feasible partition using two complementary metrics:

- **Linear structural score (baseline):**

  $$J(P) = \alpha \cdot Q_{\max}(P) + \beta \cdot N_{\text{cuts}}(P)$$

- **Exponential sampling overhead proxy:**

  $$\text{OH}(P) = \gamma^{N_{\text{cuts}}(P)}$$

Default experimental parameters used in the benchmark suite are $\alpha = 1.0$, $\beta = 1.0$, and $\gamma = 3.0$.

---

## Installation

QubitBudget has **zero required runtime dependencies** for the core library (`src/qubitbudget/`). `matplotlib` is only needed to regenerate publication figures.

```bash
# Core library (pure Python >= 3.10)
pip install -e .

# With plotting support
pip install -e ".[plot]"

# With test runner
pip install -e ".[dev]"
```

---

## Quick Start

```python
from qubitbudget import (
    Graph,
    exact_partition,
    greedy_partition,
    local_search_partition,
)

# 8-qubit ring graph
edges = [(i, (i + 1) % 8) for i in range(8)]
graph = Graph(num_vertices=8, edges=edges)

res_exact = exact_partition(graph, max_qubits=4, objective="overhead", cut_gamma=3.0)
res_greedy = greedy_partition(graph, max_qubits=4, objective="overhead", cut_gamma=3.0)
res_ls = local_search_partition(graph, max_qubits=4, objective="overhead", cut_gamma=3.0)

print(res_ls.partition.blocks)
print(f"Cuts: {res_ls.metrics.cut_edges}, J(P): {res_ls.metrics.linear_score}, OH(P): {res_ls.metrics.sampling_overhead}")
```

---

## Project Structure

```text
QubitBudget/
├── src/
│   └── qubitbudget/
│       ├── __init__.py      # Public API exports and __version__
│       ├── graph.py         # Immutable canonical Graph dataclass
│       ├── partition.py     # Immutable Partition dataclass and validate_partition
│       ├── metrics.py       # PartitionMetrics, count_cut_edges, evaluate_partition
│       └── algorithms.py    # exact_partition, greedy_partition, local_search_partition
├── tests/
│   ├── test_graph.py
│   ├── test_partition.py
│   ├── test_metrics.py
│   └── test_algorithms.py
├── experiments/
│   ├── benchmark.py         # Reproducible benchmark suite (ring, grid, barbell, random_er)
│   ├── plot_results.py      # Generates 300 DPI publication figures
│   ├── configs/
│   └── results/
│       ├── benchmark_results.csv
│       ├── benchmark_summary.json
│       ├── overhead_vs_linear.png
│       ├── optimality_gap_runtime.png
│       └── cut_scaling_by_family.png
├── docs/
├── LICENSE
├── pyproject.toml
└── README.md
```

---

## Running Tests & Reproducing Experiments

```bash
# Run the test suite
python -m pytest

# Run the benchmark suite (writes CSV and JSON to experiments/results/)
python experiments/benchmark.py

# Regenerate the 300 DPI figures (requires matplotlib)
python experiments/plot_results.py
```

---

## Key Benchmark Results

All results below were generated with $\alpha = 1.0$, $\beta = 1.0$, $\gamma = 3.0$, and `seed=42` for `random_er` graphs (`experiments/results/benchmark_results.csv`):

| Family | N | B | Algorithm | Cuts | J(P) | OH(P) | Gap | Time (ms) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `grid_4x4` | 16 | 4 | `greedy` | 10 | 14.0 | 59,049.0 | - | 0.080 |
| `grid_4x4` | 16 | 4 | `local_search` | **8** | **12.0** | **6,561.0** | - | 2.148 |
| `random_er` | 8 | 4 | `exact` | 6 | 10.0 | 729.0 | 0 | 33.596 |
| `random_er` | 8 | 4 | `greedy` | 7 | 11.0 | 2,187.0 | 1 | 0.033 |
| `random_er` | 8 | 4 | `local_search` | **6** | **10.0** | **729.0** | **0** | **0.306** |
| `random_er` | 12 | 4 | `greedy` | 9 | 13.0 | 19,683.0 | - | 0.054 |
| `random_er` | 12 | 4 | `local_search` | **8** | **12.0** | **6,561.0** | - | 0.980 |
| `random_er` | 16 | 4 | `greedy` | 11 | 15.0 | 177,147.0 | - | 0.082 |
| `random_er` | 16 | 4 | `local_search` | 11 | 15.0 | 177,147.0 | - | 1.116 |

### Highlights

- **`grid_4x4` ($N=16, B=4$):** Saving just 2 cut edges (`-14.3%` in $J(P)$) reduces the exponential overhead proxy $\text{OH}(P)$ by **9x (`-88.9%`)**.
- **`random_er` ($N=8, B=4$):** `local_search` closes the optimality gap (`Gap = 0`) and runs **109.8x faster** than `exact`.
- **`random_er` ($N=12, B=4$):** `local_search` reduces $\text{OH}(P)$ by **3x** in under `1 ms`.

### Figures

![Linear Score vs. Sampling Overhead](experiments/results/overhead_vs_linear.png)

![Optimality Gap and Runtime Comparison](experiments/results/optimality_gap_runtime.png)

![Cut-Edge Scaling by Graph Family](experiments/results/cut_scaling_by_family.png)

---

## Limitations & Future Work

- **Local optima on larger random graphs:** On `random_er` ($N=16, B=4$), both `greedy` and deterministic `local_search` plateaued at 11 cut edges ($\text{OH}(P) = 177{,}147$). Exploring metaheuristics (e.g., simulated annealing, multi-start local search, Kernighan–Lin / Fiduccia–Mattheyses refinement, or ILP/SAT solvers) is a direct next step.
- **Structural proxy vs. physical circuit cutting:** $\text{OH}(P) = \gamma^{N_{\text{cuts}}}$ models exponential scaling with cut edges at the graph level. It does not yet perform explicit gate-level quasi-probability decomposition, shot allocation, or quantum state reconstruction.
- **Single-seed random instances:** Expanding `random_er` benchmarks across multiple seeds and reporting mean/variance with confidence intervals will strengthen statistical rigor.
- **Planned CLI & configuration files:** A command-line interface and YAML/JSON experiment configs under `experiments/configs/` are planned for a future release.

---

## Citation

If you use QubitBudget in your work, cite the software or preprint below:

**Software (`v0.1.0`):**

```bibtex
@software{alturki2026qubitbudget,
  author       = {Al-Turki, Tareq Abdulaziz Mansour},
  title        = {QubitBudget: Structural Partitioning for Graph-State Quantum Circuits Under a Hard Qubit Budget},
  year         = {2026},
  version      = {0.1.0},
  publisher    = {Zenodo},
  license      = {MIT},
  doi          = {10.5281/zenodo.25615799},
  url          = {https://github.com/tareqalturki/QubitBudget}
}
```

**Preprint:**

```bibtex
@misc{alturki2026qubitbudget_preprint,
  author       = {Al-Turki, Tareq Abdulaziz Mansour},
  title        = {{QubitBudget}: Structural Partitioning for Graph-State Quantum Circuits Under a Hard Qubit Budget},
  year         = {2026},
  howpublished = {Zenodo},
  note         = {Preprint, DOI: 10.5281/zenodo.25617638},
  url          = {https://zenodo.org/records/25617638}
}
```

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.



## Experimental LC-CZ research branch

See [the pilot and independent main experiment](docs/lc_cz_research.md). This optional NumPy-based module is separate from the original dependency-free structural toolkit.
