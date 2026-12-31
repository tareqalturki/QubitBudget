"""Independent main study; frozen from the approved pilot protocol."""
from __future__ import annotations
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
from time import perf_counter
import numpy as np
from .graph import Graph
from .pilot import (CAP, K_MAX, N_BASE, P, R, DELTA, EFFECT_RELATIVE, draw_cases,
                    _record_design, _case_meta, _sample_rows, _write)
from .research import CutEstimator, budget, graph_expectation, lc_class, optimise, stabilizers, transformed_observables

MAIN_SEEDS={"graphs_6":2026123110,"graphs_8":2026123111,
            "samples":2026123112,"bootstrap":2026123113}
BOOTSTRAP_DRAWS=20_000


def analyze(rows,*,draws=BOOTSTRAP_DRAWS,seed=MAIN_SEEDS["bootstrap"]):
    rng=np.random.default_rng(seed)
    strata={}
    boot=[]
    for n in (6,8):
        a=np.array([(c["base_mean"],c["new_mean"]) for c in rows if c["n"]==n])
        if len(a)<2:
            raise ValueError("at least two complete cases per stratum required")
        strata[str(n)]={"cases":len(a),"base_mean":float(a[:,0].mean()),
                        "new_mean":float(a[:,1].mean()),"difference":float((a[:,0]-a[:,1]).mean()),
                        "difference_sd":float(np.std(a[:,0]-a[:,1],ddof=1))}
        # Resample PAIRS of method means, independently within each size stratum.
        i=rng.integers(0,len(a),size=(draws,len(a)))
        boot.append(a[i].mean(axis=1))
    base=(strata["6"]["base_mean"]+strata["8"]["base_mean"])/2
    new=(strata["6"]["new_mean"]+strata["8"]["new_mean"])/2
    diff=base-new
    pooled=(boot[0]+boot[1])/2
    diffs=pooled[:,0]-pooled[:,1]
    ci=np.quantile(diffs,[0.025,0.975]).tolist()
    rel=diff/base if base>0 else None
    relci=np.quantile(diffs/pooled[:,0],[0.025,0.975]).tolist() if np.all(pooled[:,0]>0) else None
    return {"strata":strata,"base_mean":base,"new_mean":new,"difference":diff,
            "difference_ci95":ci,"relative_improvement":rel,"relative_ci95":relci,
            "statistical_criterion":bool(ci[0]>0),"practical_criterion":bool(rel is not None and rel>=EFFECT_RELATIVE),
            "decision_passed":bool(ci[0]>0 and rel is not None and rel>=EFFECT_RELATIVE)}


def _load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(pilot:Path,out:Path):
    summary=_load(pilot/"summary.json")
    if not summary["phase0_passed"] or not summary["phase1_passed"] or summary["phase2_cases"]!=20:
        raise RuntimeError("pilot gates not passed")
    n_cases=int(summary["suggested_main_cases_per_size"])
    if n_cases<2:
        raise ValueError("invalid pilot sample size")
    exclude=set()
    for file in ("phase0.json","phase2.json"):
        for c in _load(pilot/file)["cases"]:
            exclude.add(Graph(c["n"],tuple(tuple(e) for e in c["edges"])))
    out.mkdir(parents=True,exist_ok=False)
    # Freeze decision, sample size, seeds and bootstrap before drawing main graphs.
    _write(out,"frozen_config.json",{"pilot_summary_sha256":_hash(pilot/"summary.json"),
           "cases_per_size":n_cases,"cap":CAP,"p":P,"k_max":K_MAX,"N_base":N_BASE,
           "R":R,"practical_relative_threshold":EFFECT_RELATIVE,"power_delta":DELTA,
           "seeds":MAIN_SEEDS,"bootstrap_draws":BOOTSTRAP_DRAWS,
           "bootstrap":"paired case resampling within size, percentile 95%, equal-size weighting",
           "excluded_pilot_graphs":len(exclude),
           "sampling":"noiseless, independent CZ cuts, no pruning, aggregated complete QPD samples",
           "note":"No main outcomes had been observed when this configuration was written."})
    cases=[]
    for n in (6,8):
        selected=draw_cases(n,n_cases,MAIN_SEEDS[f"graphs_{n}"],exclude)
        cases.extend(replace(c,name=c.name.replace("pilot-","main-")) for c in selected)
        exclude.update(c.graph for c in selected)
    _write(out,"cases_frozen.json",[_case_meta(c) for c in cases])
    rng=np.random.default_rng(MAIN_SEEDS["samples"])
    rows=[]
    raw=out/"cases.jsonl"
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
            residual=max(abs(est.exact(p)-y) for p,y in zip(mapped,ref))
            if residual>=1e-10:
                _write(out,"failure.json",{"case":c.name,"method":key,"residual":residual})
                raise ArithmeticError(f"{c.name} {key} exact reconstruction failed")
            measurements=_sample_rows(est,mapped,ref,n,rng,True)
            record[key+"_rows"]=measurements
            record[key+"_mean"]=float(np.mean([r["nrmse"] for r in measurements]))
            record[key+"_max_error_mean"]=float(np.mean([r["max_error"] for r in measurements]))
            record[key+"_exact_residual"]=residual
        record["difference"]=record["base_mean"]-record["new_mean"]
        record["runtime_seconds"]=perf_counter()-t
        with raw.open("a",encoding="utf-8") as f:
            f.write(json.dumps(record,allow_nan=False)+"\n")
        rows.append(record)
        print(f"{c.name}: cuts {c.base.cuts}->{proposed.cuts}; "
              f"NRMSE {record['base_mean']:.5f}->{record['new_mean']:.5f}",flush=True)
    results=analyze(rows)
    results["cases"]=len(rows)
    results["pilot_graphs_excluded"]=len(exclude)-len(rows)
    results["mode"]="noiseless simulation, not hardware"
    _write(out,"summary.json",results)
    print(json.dumps(results,indent=2),flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pilot",required=True,type=Path)
    p.add_argument("--out-dir",required=True,type=Path)
    a=p.parse_args()
    run(a.pilot,a.out_dir)
