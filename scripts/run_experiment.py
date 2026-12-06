"""Run one registered experiment:  python scripts/run_experiment.py A4   (see experiments.yaml)."""
import subprocess
import sys

import yaml

reg = yaml.safe_load(open("experiments.yaml"))
if len(sys.argv) < 2 or sys.argv[1] not in reg:
    print("experiments:")
    for k, v in reg.items():
        print(f"  {k}  [paper {v['paper']}, {v['where']}]  {v['title']}")
    sys.exit(0 if len(sys.argv) < 2 else 1)
e = reg[sys.argv[1]]
if e["run"].startswith("workflow"):
    sys.exit(f"{sys.argv[1]} runs on GitHub Actions: {e['run']}")
print(f"[{sys.argv[1]}] {e['title']}\n$ {e['run']}", flush=True)
sys.exit(subprocess.call(e["run"], shell=True))
