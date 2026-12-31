import pytest
from qubitbudget.confirmatory import analyze

def test_analysis_weights_sizes_equally_and_applies_both_decisions():
    rows=[
      {"n":6,"base_mean":0.04,"new_mean":0.03},
      {"n":6,"base_mean":0.04,"new_mean":0.03},
      {"n":8,"base_mean":0.08,"new_mean":0.04},
      {"n":8,"base_mean":0.08,"new_mean":0.04},
      {"n":8,"base_mean":0.08,"new_mean":0.04},
    ]
    a=analyze(rows,draws=200,seed=1)
    assert a["base_mean"]==pytest.approx(0.06)
    assert a["new_mean"]==pytest.approx(0.035)
    assert a["difference"]==pytest.approx(0.025)
    assert a["relative_improvement"]==pytest.approx(0.025/0.06)
    assert a["decision_passed"]
    # A nonzero consistent but small effect does not satisfy practical criterion.
    for r in rows: r["new_mean"]=r["base_mean"]*0.95
    assert not analyze(rows,draws=200,seed=1)["decision_passed"]
