# Local Clifford / CZ gate-cutting experiment

**Scope:** noiseless simulation of graph-state Pauli expectations under a per-fragment cap of four qubits; independent CZ quasiprobability decompositions (QPD). No hardware measurement, noisy simulation, or claim of novelty.

## Method

The original structural core is preserved. The optional research module adds:

- exhaustive local-complementation orbits for labeled graph states of at most eight vertices, a verified Pauli conjugation path, and an LC-class label canonical under relabeling;
- exact canonical partitions, with lexicographic objective (cross-block CZ cuts, fragment count, graph mask and canonical blocks), for both baseline and LC-optimized graph;
- six signed product-channel terms for each CZ cut. The underlying RZZ(pi/2) decomposition consists of I/I, Z/Z, Rz(+pi/2)/M, -Rz(-pi/2)/M, M/Rz(+pi/2), -M/Rz(-pi/2), each with coefficient magnitude 1/2; M is a signed projective Z measurement. Local Rz(-pi/2) corrections convert RZZ to CZ. The fragment statevector simulator explicitly computes weighted projected probabilities, without dropping cuts or using target expectations to generate samples;
- full QPD sample simulation (uniform term choice, independent fragment outcome signs) and an equivalent binomial batch draw using calculated fragment expectation values. No clipping of reconstructed expectation estimates.

The theoretical total sampling overhead is 9^k, separate from the core proxy 3^k. The main estimator's complete samples cost one run per fragment; budgets are equal *available* budgets, with integer remainder recorded.

## Frozen pilot and main settings

Connected conditional G(n,0.3), n = 6 or 8, baseline minimum cuts <= 3, original graph stabilizers (mapped under LC), no pruning/grouping, baseline 100,000 complete samples per observable; 30 independent shot repetitions. The graph is the analysis unit. The six validation graphs and twenty pilot graphs are excluded from the main study; repeated identical labeled graphs are also rejected. LC classes may recur and are recorded. The primary metric is Pauli NRMSE (spectral norm = 1). Decision: stratified paired case bootstrap 95% interval for absolute mean difference above zero AND equal-stratum-weighted relative decrease >=20%. The pilot-based sample sizing calculation uses Δ=0.008, approximate two-sided 80% power, and 1.3 provisional inflation applied before rounding. Main sample size, seeds and bootstrap rule were fixed in the main configuration before sampling main cases.

## Run locally

From repository root, using Python 3.10+:

    python -m pip install -e ".[dev,research]"
    python -m pytest
    python -m qubitbudget.pilot --out-dir experiments/results/reproduce_pilot
    python -m qubitbudget.confirmatory --pilot experiments/results/reproduce_pilot --out-dir experiments/results/reproduce_main

Output directories must not already exist, so existing runs are not overwritten. Phase 0 and 1 failures stop the pilot for diagnosis. The predeclared confirmation seed is recorded; no automatic retry is used.

## Observed simulation results

The pilot passed exact reconstruction on six graphs (largest recorded phase-0 residual = 0 in floating-point computation) and both sample-by-sample and batch calibration on all six. The separate phase-2 dataset contains 10 graphs per size. Paired difference SDs: 0.0061738 (n=6), 0.0276601 (n=8); the frozen sample-size approximation suggested 33 cases per size.

The independently drawn main dataset contains 66 graphs, with 30 repetitions per method per case:

| Qubits | Cases | Baseline mean NRMSE | LC-optimized mean NRMSE | Cut count reduced in |
| --- | ---: | ---: | ---: | ---: |
| 6 | 33 | 0.0183264 | 0.0133097 | 6/33 |
| 8 | 33 | 0.0457462 | 0.0218862 | 18/33 |
| Equal-size-weighted mean | 66 | 0.0320363 | 0.0175980 | 24/66 |

Mean paired improvement = 0.0144383 (95% percentile paired stratified bootstrap CI [0.0098234, 0.0193698], 20,000 draws). Relative decrease = 45.0686%; relative bootstrap CI [35.5236%, 52.6780%]. Both frozen decision criteria were met. All 30 automated tests passed in the performed run. Results are estimates from actual simulation of each QPD estimator, not from the theoretical variance formula.

## Files

- Pilot: config, compressed complete phase 0/1/2 records, case summary CSV, summary JSON.
- Main: frozen config, frozen case list, compressed complete JSONL records, case summary CSV, summary JSON.
- The complete data are gzip-compressed losslessly (not replaced by synthetic summaries). Python's gzip module can read them, e.g. gzip.open(path, "rt").
- Both methods, original edges, LC steps, partition, class labels, exact reconstruction, shot counts/unused budget, all per-repetition estimated observables, NRMSE and maximum error are recorded.

## Limits

Only connected labeled graph-state circuits of 6 and 8 vertices with baseline cuts <=3 are included in this accuracy experiment; no general claim about arbitrary states, hardware, or larger cut counts follows. Stabilizer expectations have ideal reference 1; reduction of QPD overhead predicts much of the observed noiseless effect. The reference is computed separately by full statevector simulation, never fed into the QPD sampler. Numerical simulation and the code itself need independent scientific review; the percentile bootstrap treats the sampled labeled graphs as units, not LC classes. The larger-graph structural evaluation and noise sensitivity are separate future experiments; the exact LC research engine intentionally limits itself to at most eight vertices. Computational optimization time is not constrained to be equal: the new method searches the LC orbit while the baseline optimizes one representation. We report this as an accuracy-versus-sampling-budget result, not a speed superiority claim.
