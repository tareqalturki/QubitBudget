import itertools
import numpy as np
import pytest
from qubitbudget.graph import Graph
from qubitbudget.partition import Partition
from qubitbudget.research import (
    local_complement, transform_pauli, graph_expectation, stabilizers,
    optimise, CutEstimator, budget, nrmse, lc_class,
)

def test_lc_changes_edges_and_conjugates_every_pauli():
    g = Graph(3, ((0,1),(1,2)))
    new = local_complement(g, 1)
    assert new.edges == ((0,1),(0,2),(1,2))
    for chars in itertools.product("IXYZ", repeat=3):
        p = ("".join(chars), 1)
        assert graph_expectation(g,p) == pytest.approx(
            graph_expectation(new,transform_pauli(g,p,1)), abs=1e-12)

def test_cut_reconstructs_all_two_qubit_paulis():
    g = Graph(2, ((0,1),))
    est = CutEstimator(g, Partition(((0,),(1,))))
    assert est.k == 1 and est.gamma == 3
    assert len(est.terms) == 6
    for chars in itertools.product("IXYZ", repeat=2):
        p = ("".join(chars),1)
        assert est.exact(p) == pytest.approx(graph_expectation(g,p),abs=1e-12)

def test_multicut_signed_reconstruction():
    g = Graph(3, ((0,1),(0,2),(1,2)))
    est = CutEstimator(g, Partition(((0,),(1,2))))
    assert est.k == 2 and len(est.terms) == 36
    for p in stabilizers(g) + [("YYY",-1),("XZI",1)]:
        assert est.exact(p) == pytest.approx(graph_expectation(g,p),abs=1e-12)

def test_optimise_includes_baseline_and_lc_orbit():
    g = Graph(4, tuple(itertools.combinations(range(4),2)))
    base = optimise(g, 2, False)
    proposed = optimise(g, 2, True)
    assert base.cuts == 4
    assert proposed.cuts == 2
    assert max(map(len,proposed.partition.blocks)) <= 2
    assert lc_class(g) == lc_class(proposed.graph)

def test_budget_and_error():
    assert budget(6, 2, 3, 100000) == (1200000,66666,12)
    assert nrmse([1,-1], [0,-1]) == pytest.approx(np.sqrt(0.5))
    with pytest.raises(ValueError): nrmse([],[])

def test_sample_and_batched_are_not_clipped():
    g = Graph(2, ((0,1),))
    est = CutEstimator(g, Partition(((0,),(1,))))
    p = ("XZ",1)
    rng = np.random.default_rng(5)
    a = [est.sample(p,1,rng,batch=False) for _ in range(80)]
    b = [est.sample(p,1,rng,batch=True) for _ in range(80)]
    assert set(a) == {-3.0,3.0} and set(b) == {-3.0,3.0}
