import csv
import json
from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
import numpy as np
from hasgo_fig2a.config import read_config

ROOT = Path(__file__).resolve().parents[1]

class ProjectTests(unittest.TestCase):
    def test_toml_and_cli(self):
        cfg=read_config(["--config",str(ROOT/"examples/smoke.toml"),"--epochs","2"])
        self.assertEqual(cfg.epochs,2)
        self.assertTrue(cfg.smoke)
        self.assertEqual(cfg.out.resolve(),ROOT/"runs/smoke")

    def test_cli_smoke_seed_and_outputs(self):
        with TemporaryDirectory() as tmp:
            path=Path(tmp)
            for name in ("one","two"):
                out=path/name
                completed=subprocess.run(
                    [sys.executable,str(ROOT/"main.py"),"--config",str(ROOT/"examples/smoke.toml"),"--out",str(out)],
                    check=False,capture_output=True,text=True,
                    env={**os.environ,"XDG_CACHE_HOME":str(path/"xdg")})
                self.assertEqual(completed.returncode,0,completed.stderr+completed.stdout)
                self.assertTrue((out/"fig2a.png").stat().st_size>0)
                self.assertEqual(json.loads((out/"failures.json").read_text()),{})
                with (out/"curves.csv").open() as f:
                    rows=list(csv.DictReader(f))
                for alg in ("GA","PSO","ABC","ACOR"):
                    ar=[x for x in rows if x["algorithm"]==alg]
                    self.assertEqual([int(x["epoch"]) for x in ar],list(range(4)))
                    v=[float(x["delta_score"]) for x in ar]
                    self.assertEqual(v[0],0)
                    self.assertTrue(all(a>=b for a,b in zip(v,v[1:])))
                    self.assertEqual(json.loads((out/f"{alg}_stats.json").read_text())["completed_epochs"],3)
            self.assertEqual((path/"one/curves.csv").read_bytes(),(path/"two/curves.csv").read_bytes())
            np.testing.assert_array_equal(np.load(path/"one/starting_solutions.npy"),np.load(path/"two/starting_solutions.npy"))
