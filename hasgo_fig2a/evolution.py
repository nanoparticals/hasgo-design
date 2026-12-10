"""Adapt a callable objective and a common initial population to MEALPY."""
from importlib import import_module
from importlib.util import spec_from_file_location, module_from_spec
import numpy as np
import mealpy
from .assets import RAW, resolve_input
from .config import ALGORITHMS
from .evaluator import PENALTY

HS_SHA = "78e765e688f4a3fbeb0829b7adf53e8d1d8bc6f7d4b4563e3a32e16e381e9fe7"

def resolve_hs(cfg):
    if "HS" not in cfg.algorithms:
        return None
    return resolve_input(cfg.hs_source,cfg.cache,"hasgo_hs.py",
        RAW+"hasgo/mealpy/music_based/HS.py",expected_sha=HS_SHA)

def build_optimizer(name, cfg, hs_source=None):
    module, clsname = ALGORITHMS[name]
    opts = {}
    if name == "HS":
        if hs_source is None:
            hs_source = resolve_hs(cfg)
        spec = spec_from_file_location("hasgo_pinned_hs",hs_source)
        hs = module_from_spec(spec)
        spec.loader.exec_module(hs)
        cls = hs.DevHS
        opts = dict(c_r=.95,pa_r=.05,fw_para=cfg.hs_bandwidth,fw_damp=.999)
    else:
        cls = getattr(import_module("mealpy."+module),clsname)
    return cls(epoch=cfg.epochs,pop_size=cfg.population,**opts)

def run_evolution(name,cfg,model,evaluate,hs_source=None):
    np.random.seed(cfg.seed)
    opt = build_optimizer(name,cfg,hs_source)
    problem = dict(bounds=mealpy.FloatVar(lb=model.lower,ub=model.upper),
                   obj_func=evaluate,minmax="min",log_to="console",name=name)
    initial = []
    hook = opt.after_initialization
    def capture():
        hook()
        initial.append(float(opt.g_best.target.fitness))
    opt.after_initialization = capture
    opt.solve(problem,starting_solutions=model.start_pool.copy(),seed=cfg.seed)
    if not initial or initial[0] >= PENALTY:
        raise RuntimeError("No accepted structure in the shared initial population.")
    history = initial+list(opt.history.list_global_best_fit)
    if len(history) != cfg.epochs+1 or not np.isfinite(history).all():
        raise RuntimeError("Incomplete or invalid optimizer history.")
    return history,opt.get_parameters()
