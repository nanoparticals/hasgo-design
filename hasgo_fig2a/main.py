"""Command-line orchestration; scientific and optimizer logic live in modules."""
import csv
from dataclasses import asdict
from importlib.metadata import version
import json
import os
from .config import ALGORITHMS, read_config
from .assets import HASGO, sha

def write_json(path, data):
    path.write_text(json.dumps(data,indent=2,default=str)+"\n",encoding="utf-8")

def main(argv=None):
    cfg = read_config(argv)
    cfg.out.mkdir(parents=True,exist_ok=False)
    os.environ.setdefault("MPLCONFIGDIR",str((cfg.out/".mpl").resolve()))
    os.environ.setdefault("OMP_NUM_THREADS","2")
    import numpy as np
    from ase.io import write
    from .model import build_model
    from .evaluator import build_energy_evaluator
    from .evolution import resolve_hs,run_evolution
    from .plotting import plot

    failures = {}
    try:
        model = build_model(cfg)
        hs = resolve_hs(cfg)
    except Exception as exc:
        write_json(cfg.out/"failures.json",{"setup":f"{type(exc).__name__}: {exc}"})
        raise
    np.save(cfg.out/"starting_solutions.npy",model.start_pool)
    settings = asdict(cfg)
    settings.update(
        hasgo_commit=HASGO, slab_sha256=sha(model.structure_path) if model.structure_path else None,
        hs_sha256=sha(hs) if hs else None,
        model_sha256=sha(model.weights_path) if model.weights_path else None,
        starting_solutions_sha256=sha(cfg.out/"starting_solutions.npy"),
        composition=model.slab.get_chemical_formula(),mealpy=version("mealpy"),ase=version("ase"),
        mace=version("mace-torch") if not cfg.smoke else None,
        algorithm_classes={x:".".join(ALGORITHMS[x]) for x in cfg.algorithms},
        initial_pool="shared unrelaxed proposal coordinates; E0 is best shared initial score")
    write_json(cfg.out/"run.json",settings)
    e0 = None
    with (cfg.out/"curves.csv").open("w",newline="") as f:
        w = csv.writer(f)
        score_columns = ["best_score","delta_score"] if cfg.smoke else ["best_eV","delta_e_eV"]
        w.writerow(["algorithm","class","epoch",*score_columns])
        for name in cfg.algorithms:
            evaluate = build_energy_evaluator(cfg,model)
            try:
                trace,opts=run_evolution(name,cfg,model,evaluate,hs)
                if e0 is None:
                    e0=trace[0]
                if not np.isclose(e0,trace[0],atol=1e-4,rtol=0):
                    raise RuntimeError("Initial scores differ between optimizers.")
                if evaluate.best is not None:
                    write(cfg.out/f"{name}_best.extxyz",evaluate.best)
                write_json(cfg.out/f"{name}_stats.json",{
                    "calls":evaluate.calls,"rejected":evaluate.rejected,
                    "strict_converged":evaluate.strict_converged if not cfg.smoke else None,
                    "completed_epochs":len(trace)-1,"score_unit":"synthetic" if cfg.smoke else "eV",
                    score_columns[0]+"_initial":e0,score_columns[0]+"_final":trace[-1],
                    "builtin_params":opts,
                })
                w.writerows((name,".".join(ALGORITHMS[name]),i,v,v-e0) for i,v in enumerate(trace))
                f.flush()
            except Exception as exc:
                failures[name]=f"{type(exc).__name__}: {exc}"
                print(f"{name} failed: {failures[name]}",flush=True)
    write_json(cfg.out/"failures.json",failures)
    if len(failures)<len(cfg.algorithms):
        plot(cfg.out,cfg.epochs)
    if failures:
        raise SystemExit(f"Failed: {failures}; see {cfg.out}/failures.json")
    print(f"Completed: {cfg.out}/fig2a.png")
