"""Render plots from the recorded CSV."""
import csv
import json
from .config import ALGORITHMS

def plot(out, expected):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    with (out / "curves.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    if not rows:
        raise RuntimeError("No data to plot.")
    config = json.loads((out / "run.json").read_text())
    delta_key = "delta_score" if config["smoke"] else "delta_e_eV"
    fig, ax = plt.subplots(figsize=(7.0, 5.5), layout="constrained")
    styles = plt.get_cmap("tab10")
    for i, name in enumerate(ALGORITHMS):
        trace = [r for r in rows if r["algorithm"] == name]
        if trace:
            ax.step([int(r["epoch"]) for r in trace],
                    [float(r[delta_key] or np.nan) for r in trace],
                    where="post", color=styles(i), lw=1.4, label=name)
    ax.set(xlabel="Epoch", ylabel="Synthetic score change" if config["smoke"] else "ΔE (eV)",
           xlim=(0, expected))
    ax.legend(ncol=2)
    label = "Synthetic wiring test" if config["smoke"] else "Fig. 2a-style rerun"
    ax.set_title(label)
    for ext in ("png", "pdf"):
        fig.savefig(out / f"fig2a.{ext}", dpi=270)
    plt.close(fig)

