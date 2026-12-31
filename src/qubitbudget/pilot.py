"""Reproducible, gated LC-CZ pilot. This is NOT the main hypothesis test."""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import itertools
import json
import math
from pathlib import Path
import platform
import random
import statistics
from time import perf_counter
import numpy as np

from .algorithms import exact_partition
from .graph import Graph
from .research import (
    CutEstimator, Design, budget, graph_expectation, lc_class, nrmse,
    optimise, stabilizers, transformed_observables,
)

CAP=4
K_MAX=3
P=0.3
N_BASE=100_000
N_CAL=10_000
R=30
DELTA=0.008
EFFECT_RELATIVE=0.20
SEEDS={"fixtures":2026123100,"paulis":2026123101,"calibration":2026123102,
       "pilot_graphs_6":2026123103,"pilot_graphs_8":2026123104,
       "confirmation":2026123105,"pilot_samples":2026123106}


@dataclass(frozen=True)
class Case:
    name:str
    graph:Graph
    base:Design
    graph_seed:int
    draw:int


def _connected(g):
    seen={0}
    while True:
        old=len(seen)
        for a,b in g.edges:
            if a in seen or b in seen:
                seen.update((a,b))
        if len(seen)==old:
            return len(seen)==g.num_vertices


def _draw(n,rng):
    return Graph(n,tuple(e for e in itertools.combinations(range(n),2) if rng.random()<P))


def choose_fixtures() -> list[Case]:
    rng=random.Random(SEEDS["fixtures"])
    cases=[]
    for n in (6,8):
        found={}
        for draw in range(1,100000):
            g=_draw(n,rng)
            if not _connected(g):
                continue
            base=optimise(g,CAP)
            if base.cuts in (1,2,3) and base.cuts not in found:
                found[base.cuts]=Case(f"validation-{n}-{base.cuts}",g,base,SEEDS["fixtures"],draw)
            if len(found)==3:
                break
        if len(found)!=3:
            raise RuntimeError("could not find preregistered calibration strata")
        cases.extend(found[k] for k in (1,2,3))
    return cases


def draw_cases(n,count,seed,exclude=frozenset()) -> list[Case]:
    rng=random.Random(seed)
    seen=set(exclude)
    cases=[]
    for draw in range(1,100000):
        g=_draw(n,rng)
        if not _connected(g) or g in seen:
            continue
        base=optimise(g,CAP)
        if base.cuts>K_MAX:
            continue
        seen.add(g)
        cases.append(Case(f"pilot-{n}-{len(cases)+1:02d}",g,base,seed,draw))
        if len(cases)==count:
            return cases
    raise RuntimeError("pilot quota was not reached")


def estimate_sample_size(s6,s8):
    # Apply the 1.3 provisional safety factor before integer rounding.
    return max(2,math.ceil(1.3*7.85*(s6*s6+s8*s8)/(4*DELTA*DELTA)))


def summarize_calibration(r,b,k,m,n):
    expected=(9**k-1)/n
    tolerance=3*math.sqrt(2/(len(r)*m))
    a=float(np.mean(np.square(r))/expected)
    z=float(np.mean(np.square(b))/expected)
    return {"expected_mse":expected,"sample_ratio":a,"batch_ratio":z,
            "relative_tolerance":tolerance,
            "passed":bool(abs(a-1)<=tolerance and abs(z-1)<=tolerance
                          and abs(a-z)<=math.sqrt(2)*tolerance)}


def _record_design(d):
    return {"edges":d.graph.edges,"blocks":d.partition.blocks,"k":d.cuts,
            "s":len(d.partition.blocks),"steps":d.steps,"orbit_size":d.orbit_size,
            "sampling_overhead":9**d.cuts}


def _case_meta(c):
    return {"id":c.name,"n":c.graph.num_vertices,"edges":c.graph.edges,
            "graph_seed":c.graph_seed,"draw":c.draw,"base":_record_design(c.base)}


def _write(out,name,obj):
    path=out/name
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def _phase0(fixtures):
    rng=random.Random(SEEDS["paulis"])
    records=[]
    overall=True
    for c in fixtures:
        start=perf_counter()
        proposed=optimise(c.graph,CAP,True)
        existing=exact_partition(c.graph,CAP,objective="overhead")
        # Cross-check against the existing core's independent backtracking.
        same_core=(existing.metrics.cut_edges==c.base.cuts
                   and existing.metrics.num_blocks==len(c.base.partition.blocks))
        obs=stabilizers(c.graph)
        negative=rng.choice(obs)
        obs.append((negative[0],-1))
        while True:
            candidate=("".join(rng.choice("IXYZ") for _ in range(c.graph.num_vertices)),1)
            if abs(graph_expectation(c.graph,candidate))<1e-10:
                obs.append(candidate)
                break
        # Also exercise arbitrary independently seeded signed Pauli strings.
        obs.extend(("".join(rng.choice("IXYZ") for _ in range(c.graph.num_vertices)),rng.choice((-1,1)))
                   for _ in range(3))
        reference=[graph_expectation(c.graph,p) for p in obs]
        record={**_case_meta(c),"proposed":_record_design(proposed),
                "core_partition_agrees":same_core,"checks":[]}
        passed=same_core
        for method,d in (("base",c.base),("new",proposed)):
            mapped=transformed_observables(c.graph,d,obs)
            est=CutEstimator(d.graph,d.partition,CAP)
            for p,q,y in zip(obs,mapped,reference):
                mapped_exact=graph_expectation(d.graph,q)
                restored=est.exact(q)
                check=abs(restored-y)<1e-10 and abs(mapped_exact-y)<1e-10
                passed &= check
                record["checks"].append({"method":method,"original":p,"mapped":q,"reference":y,
                    "transformed_exact":mapped_exact,"reconstructed":restored,"passed":bool(check)})
        record["passed"]=bool(passed)
        record["runtime_seconds"]=perf_counter()-start
        records.append(record)
        overall &= passed
        print(f"phase0 {c.name}: {'PASS' if passed else 'FAIL'}",flush=True)
    return {"passed":bool(overall),"cases":records}


def _sample_rows(est,obs,ref,n,rng,batch):
    rows=[]
    for r in range(R):
        actual=[est.sample(p,n,rng,batch=batch) for p in obs]
        rows.append({"r":r,"estimates":actual,"nrmse":nrmse(actual,ref),
                     "max_error":float(np.max(np.abs(np.array(actual)-ref)))})
    return rows


def _phase1(fixtures,seed):
    rng=np.random.default_rng(seed)
    records=[]
    for c in fixtures:
        t=perf_counter()
        obs=stabilizers(c.graph)
        ref=np.array([graph_expectation(c.graph,p) for p in obs])
        est=CutEstimator(c.graph,c.base.partition,CAP)
        sample=_sample_rows(est,obs,ref,N_CAL,rng,False)
        batch=_sample_rows(est,obs,ref,N_CAL,rng,True)
        result=summarize_calibration([r["nrmse"] for r in sample],[r["nrmse"] for r in batch],
                                     c.base.cuts,len(obs),N_CAL)
        record={**_case_meta(c),**result,"sample_rows":sample,"batch_rows":batch,
                "runtime_seconds":perf_counter()-t}
        records.append(record)
        print(f"phase1 {c.name}: {'PASS' if result['passed'] else 'FAIL'} "
              f"sample={result['sample_ratio']:.3f} batch={result['batch_ratio']:.3f}",flush=True)
    return {"seed":seed,"passed":all(c["passed"] for c in records),"cases":records}


def _phase2(fixtures):
    exclude={c.graph for c in fixtures}
    cases=[]
    for n in (6,8):
        selected=draw_cases(n,10,SEEDS[f"pilot_graphs_{n}"],exclude)
        cases.extend(selected); exclude.update(c.graph for c in selected)
    rng=np.random.default_rng(SEEDS["pilot_samples"])
    records=[]
    for c in cases:
        t=perf_counter()
        proposed=optimise(c.graph,CAP,True)
        obs=stabilizers(c.graph)
        ref=np.array([graph_expectation(c.graph,p) for p in obs])
        b,new_n,left=budget(len(obs),len(c.base.partition.blocks),len(proposed.partition.blocks),N_BASE)
        record={**_case_meta(c),"proposed":_record_design(proposed),"class":lc_class(c.graph),
                "reference":ref.tolist(),"budget":b,"unused_new":left,"N_base":N_BASE,"N_new":new_n}
        for key,d,n in (("base",c.base,N_BASE),("new",proposed,new_n)):
            mapped=transformed_observables(c.graph,d,obs)
            est=CutEstimator(d.graph,d.partition,CAP)
            # Never sample a case whose deterministic reconstruction fails.
            residual=max(abs(est.exact(p)-y) for p,y in zip(mapped,ref))
            if residual>=1e-10:
                raise ArithmeticError(f"{c.name} {key} exact reconstruction failed: {residual}")
            rows=_sample_rows(est,mapped,ref,n,rng,True)
            record[key+"_rows"]=rows
            record[key+"_mean"]=float(np.mean([r["nrmse"] for r in rows]))
            record[key+"_max_error_mean"]=float(np.mean([r["max_error"] for r in rows]))
            record[key+"_exact_residual"]=residual
        record["difference"]=record["base_mean"]-record["new_mean"]
        record["runtime_seconds"]=perf_counter()-t
        records.append(record)
        print(f"phase2 {c.name}: k={c.base.cuts}->{proposed.cuts}, "
              f"mean NRMSE={record['base_mean']:.5f}->{record['new_mean']:.5f}",flush=True)
    strata={}
    for n in (6,8):
        group=[c for c in records if c["n"]==n]
        strata[str(n)]={"cases":len(group),
            "base_mean":statistics.mean(c["base_mean"] for c in group),
            "new_mean":statistics.mean(c["new_mean"] for c in group),
            "difference_sd":statistics.stdev(c["difference"] for c in group)}
    s6,s8=(strata[str(n)]["difference_sd"] for n in (6,8))
    return {"cases":records,"strata":strata,"suggested_main_cases_per_size":estimate_sample_size(s6,s8),
            "delta":DELTA,"inflation":1.3,"note":"Pilot variance only; not a confirmatory hypothesis test."}


def run(out:Path):
    out.mkdir(parents=True,exist_ok=False)
    _write(out,"config.json",{"status":"pilot only","base_commit":"df846d519f0352576005adecc134a8876dd3f97b",
           "cap":CAP,"k_max":K_MAX,"p":P,"N_base":N_BASE,"N_cal":N_CAL,"R":R,
           "relative_effect":EFFECT_RELATIVE,"delta":DELTA,"seeds":SEEDS,
           "numpy":np.__version__,"python":platform.python_version(),
           "platform":platform.platform()})
    fixtures=choose_fixtures()
    p0=_phase0(fixtures)
    _write(out,"phase0.json",p0)
    if not p0["passed"]:
        raise SystemExit("Phase 0 failed; stop and diagnose.")
    p1=_phase1(fixtures,SEEDS["calibration"])
    _write(out,"phase1.json",p1)
    if not p1["passed"]:
        # Explicitly do not auto-try new seeds until the failure is diagnosed.
        raise SystemExit("Phase 1 failed; preserve outputs and diagnose before the predeclared confirmation.")
    p2=_phase2(fixtures)
    _write(out,"phase2.json",p2)
    summary={"phase0_passed":p0["passed"],"phase1_passed":p1["passed"],"phase2_cases":len(p2["cases"]),
             "strata":p2["strata"],"suggested_main_cases_per_size":p2["suggested_main_cases_per_size"],
             "main_experiment_run":False}
    _write(out,"summary.json",summary)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir",type=Path,required=True)
    run(parser.parse_args().out_dir)
