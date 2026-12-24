# Changelog

All notable changes to QubitBudget are documented here.

## [0.1.0] - 2026-12-25

### Added
- Immutable `Graph` and `Partition` data structures with input validation (`src/qubitbudget/graph.py`, `src/qubitbudget/partition.py`).
- Partition evaluation metrics (`count_cut_edges`, `evaluate_partition`, `PartitionMetrics`) supporting linear baseline $J(P)$ and exponential sampling overhead $\mathrm{OH}(P) = \gamma^{N_{\text{cuts}}}$.
- Exact, greedy, and local search partitioning algorithms with a shared `PartitionResult` interface (`src/qubitbudget/algorithms.py`).
- Reproducible benchmark and plotting scripts under `experiments/`.
- Unit test suite under `tests/` (`pytest`).
- Package metadata (`pyproject.toml`), `CITATION.cff`, GitHub Actions CI workflow, and PEP 561 `py.typed` marker.
