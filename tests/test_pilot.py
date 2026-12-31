import numpy as np
from qubitbudget.pilot import draw_cases, choose_fixtures, estimate_sample_size, summarize_calibration

def test_pilot_cases_are_disjoint_and_enforce_base_cut_limit():
    fixtures = choose_fixtures()
    cases = draw_cases(n=6,count=3,seed=2026123103,exclude={c.graph for c in fixtures})
    assert len(cases)==3 and len({c.graph for c in cases})==3
    assert not {c.graph for c in cases}&{c.graph for c in fixtures}
    assert all(c.base.cuts <= 3 for c in cases)
    assert sorted(c.base.cuts for c in fixtures)==[1,1,2,2,3,3]

def test_sample_size_formula_uses_paired_stratum_variance():
    assert estimate_sample_size(0.01,0.01)==8

def test_calibration_compares_mean_square_not_mean_rmse():
    expected=(9**2-1)/10000
    r=np.full(30,np.sqrt(expected))
    pass_result=summarize_calibration(r,r,2,6,10000)
    assert pass_result["passed"]
    bad=summarize_calibration(r*2,r,2,6,10000)
    assert not bad["passed"]
