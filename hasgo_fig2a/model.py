"""Construct the search geometry and optional ASE/MACE calculator."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from ase import Atoms
from ase.constraints import FixAtoms
from ase.io import read
from .assets import RAW, OMAT, resolve_input

@dataclass
class SearchModel:
    slab: Atoms
    active: list[int]
    lower: np.ndarray
    upper: np.ndarray
    height_origin: float
    start_pool: np.ndarray
    structure_path: Path | None
    calculator: object | None
    weights_path: Path | None

def build_calculator(cfg):
    if cfg.smoke:
        return None, None
    import torch
    from mace.calculators import MACECalculator
    if cfg.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable; try --device cpu for a short test.")
    torch.manual_seed(cfg.seed)
    weights = resolve_input(cfg.model, cfg.cache, "mace-omat-0-medium.model", OMAT)
    calc = MACECalculator(model_paths=str(weights), device=cfg.device, default_dtype="float32")
    if cfg.d3:
        from ase import units
        from ase.calculators.mixing import SumCalculator
        from torch_dftd.torch_dftd3_calculator import TorchDFTD3Calculator
        calc = SumCalculator([calc, TorchDFTD3Calculator(
            device=cfg.device, damping="zero", dtype=torch.float32,
            xc="pbe", cutoff=40 * units.Bohr)])
    return calc, weights

def synthetic_slab():
    pd = [(1+2.5*i, 1+2.5*j, 2+2.0*k) for k in range(4)
          for i in range(4) for j in range(4)]
    oxy = [(2+2.5*i, 2+2.5*j, 9.5) for i in range(4) for j in range(3)]
    return Atoms("Pd64O12", positions=pd+oxy, cell=[11,11,30], pbc=True)

def build_model(cfg) -> SearchModel:
    if cfg.smoke and not cfg.structure:
        slab, path = synthetic_slab(), None
    else:
        path = resolve_input(cfg.structure, cfg.cache, "published_example.arc", RAW+"exp/input.arc")
        slab = read(path, format="dmol-arc" if path.suffix.lower() == ".arc" else None)
    slab.pbc = True
    if not np.allclose(slab.cell.array, np.diag(slab.cell.lengths())):
        raise ValueError("Use an orthogonal surface cell.")
    pd = sorted((i for i,s in enumerate(slab.symbols) if s == "Pd"), key=lambda i:(slab.positions[i,2],i))
    oxy = [i for i,s in enumerate(slab.symbols) if s == "O"]
    if len(pd)+len(oxy) != len(slab) or not oxy or not 0 < cfg.active_pd < len(pd):
        raise ValueError("Expected a Pd/O slab with both fixed-region and active-region Pd.")
    active = pd[-cfg.active_pd:] + oxy
    excluded = pd[:-cfg.active_pd]
    if cfg.fixed_pd > len(excluded):
        raise ValueError("fixed_pd overlaps the active Pd atoms.")
    slab.set_constraint(FixAtoms(indices=pd[:cfg.fixed_pd]))
    z0 = float(max(slab.positions[excluded,2]))
    x,y,z = slab.cell.lengths()
    if z0+1.5*cfg.z_max >= z:
        raise ValueError("Not enough vacuum above the proposal region.")
    lower = np.tile([0.,0.,z0+.5],len(active))
    upper = np.tile([x,y,z0+cfg.z_max],len(active))
    pool = np.random.default_rng(cfg.seed).uniform(lower,upper,(cfg.population,len(lower)))
    calc, weights = build_calculator(cfg)
    return SearchModel(slab,active,lower,upper,z0,pool,path,calc,weights)
