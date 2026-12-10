"""Convert proposed coordinates into one minimized score."""
import numpy as np
from ase.optimize import LBFGS

PENALTY = 1e8

def build_energy_evaluator(cfg, model):
    return EnergyEvaluator(cfg, model)

class EnergyEvaluator:
    def __init__(self, cfg, model):
        self.cfg, self.model = cfg, model
        self.calls = self.rejected = self.strict_converged = 0
        self.best = None
        self.best_energy = float("inf")
        self.optimum = np.clip(model.slab.positions[model.active].ravel(),model.lower,model.upper)

    def __call__(self, coordinates):
        self.calls += 1
        c,m = self.cfg,self.model
        if c.smoke:
            return float(np.mean((coordinates-self.optimum)**2))
        atoms = m.slab.copy()
        atoms.positions[m.active] = np.reshape(coordinates,(-1,3))
        ds = atoms.get_all_distances(mic=True)
        np.fill_diagonal(ds,np.inf)
        if ds.min() < .15:
            return self.reject()
        atoms.calc = m.calculator
        try:
            converged = LBFGS(atoms,logfile=None).run(fmax=c.fmax,steps=c.relax_steps)
            forces = atoms.get_forces()
            energy = float(atoms.get_potential_energy())
        except (ValueError,FloatingPointError):
            return self.reject()
        if (not np.isfinite(energy) or not np.isfinite(forces).all()
                or np.linalg.norm(forces,axis=1).max() > 2*c.fmax
                or atoms.positions[:,2].max() > m.height_origin+1.5*c.z_max):
            return self.reject()
        self.strict_converged += int(converged)
        if energy < self.best_energy:
            self.best_energy,self.best = energy,atoms.copy()
        return energy

    def reject(self):
        self.rejected += 1
        return PENALTY
