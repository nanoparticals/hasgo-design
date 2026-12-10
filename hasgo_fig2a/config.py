"""Read TOML and CLI options. Explicit CLI values take precedence."""
import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
import tomllib

ALGORITHMS = {
    "HS": ("HASGO", "DevHS"), "BBO": ("bio_based.BBO", "DevBBO"),
    "GA": ("evolutionary_based.GA", "BaseGA"), "GWO": ("swarm_based.GWO", "OriginalGWO"),
    "WOA": ("swarm_based.WOA", "OriginalWOA"), "IGWO": ("swarm_based.GWO", "IGWO"),
    "PSO": ("swarm_based.PSO", "CL_PSO"), "MVO": ("physics_based.MVO", "OriginalMVO"),
    "ABC": ("swarm_based.ABC", "OriginalABC"), "ACOR": ("swarm_based.ACOR", "OriginalACOR"),
}

@dataclass(frozen=True)
class Config:
    out: Path = Path("runs/fig2a")
    cache: Path = Path(".cache/hasgo-fig2a")
    model: Path | None = None
    structure: Path | None = None
    hs_source: Path | None = None
    device: str = "cuda"
    algorithms: tuple[str, ...] = tuple(ALGORITHMS)
    epochs: int = 500
    population: int = 20
    seed: int = 12345
    fixed_pd: int = 32
    active_pd: int = 16
    z_max: float = 2.5
    relax_steps: int = 200
    fmax: float = .10
    hs_bandwidth: float = .05
    d3: bool = False
    smoke: bool = False

def read_config(argv=None) -> Config:
    p = argparse.ArgumentParser(description="Run a Pd–O Fig. 2a-style optimizer benchmark.")
    p.add_argument("--config", type=Path)
    for key in ("out", "cache", "model", "structure", "hs-source"):
        p.add_argument(f"--{key}", type=Path, default=argparse.SUPPRESS)
    p.add_argument("--device", choices=["cpu", "cuda"], default=argparse.SUPPRESS)
    p.add_argument("--algorithms", nargs="+", choices=ALGORITHMS, default=argparse.SUPPRESS)
    for key in ("epochs", "population", "seed", "fixed-pd", "active-pd", "relax-steps"):
        p.add_argument(f"--{key}", type=int, default=argparse.SUPPRESS)
    for key in ("z-max", "fmax", "hs-bandwidth"):
        p.add_argument(f"--{key}", type=float, default=argparse.SUPPRESS)
    for key in ("d3", "smoke"):
        p.add_argument(f"--{key}", action=argparse.BooleanOptionalAction, default=argparse.SUPPRESS)
    cli = vars(p.parse_args(argv))
    path = cli.pop("config")
    try:
        settings = {}
        if path:
            with path.open("rb") as f:
                settings = tomllib.load(f)
            unknown = set(settings) - set(asdict(Config()))
            if unknown:
                raise ValueError(f"unknown TOML keys: {sorted(unknown)}")
            for key in ("out", "cache", "model", "structure", "hs_source"):
                if key in settings:
                    val = Path(settings[key]).expanduser()
                    settings[key] = path.parent / val if not val.is_absolute() else val
        settings.update(cli)
        if "algorithms" in settings:
            if not isinstance(settings["algorithms"], (list, tuple)):
                raise ValueError("algorithms must be a list")
            settings["algorithms"] = tuple(settings["algorithms"])
        cfg = Config(**settings)
        import math
        if any(type(getattr(cfg,k)) is not int for k in ("epochs","population","seed","fixed_pd","active_pd","relax_steps")):
            raise ValueError("step, population, seed, and atom counts must be integers")
        if (cfg.epochs < 1 or cfg.population < 5 or cfg.seed < 0 or cfg.fixed_pd < 0
                or cfg.active_pd < 1 or cfg.relax_steps < 1):
            raise ValueError("require epochs ≥ 1, population ≥ 5, seed/fixed_pd ≥ 0, active_pd/relax_steps ≥ 1")
        if (not all(math.isfinite(x) and x > 0 for x in (cfg.fmax,cfg.hs_bandwidth,cfg.z_max))
                or cfg.z_max <= .5):
            raise ValueError("require positive bandwidth/fmax and z_max > 0.5")
        if cfg.device not in ("cpu","cuda") or not cfg.algorithms or any(x not in ALGORITHMS for x in cfg.algorithms):
            raise ValueError("unsupported device or algorithm")
        if "GA" in cfg.algorithms and cfg.population < 10:
            raise ValueError("MEALPY BaseGA requires population ≥ 10 for tournament selection")
        if len(cfg.algorithms) != len(set(cfg.algorithms)):
            raise ValueError("algorithm names must not repeat")
        if any(type(getattr(cfg,k)) is not bool for k in ("d3","smoke")):
            raise ValueError("d3 and smoke must be booleans")
        if cfg.smoke and (cfg.model or cfg.d3):
            raise ValueError("smoke mode does not use a model or D3")
        return cfg
    except (OSError, TypeError, ValueError) as exc:
        p.error(str(exc))
