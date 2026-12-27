"""Run every experiment (resumable: finished runs are skipped).

    python scripts/run_all.py --data elec2
    python scripts/run_all.py --data covertype
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from driftrl import ppo
from driftrl.env import Cache
from driftrl.baselines import tune_and_test

BUDGETS = [0.05, 0.1, 0.2]
SEEDS = [0, 1, 2, 3, 4]
ITERS = 1000
ABLATIONS = {                       # run at the 10% budget only
    "no_probe": ["--no-probe"],               # agent cannot buy probe labels
    "no_signals": ["--no-signals"],           # agent cannot see confidence / feature-drift signals
    "myopic": ["--gamma", "0"],               # gamma = 0: only the next batch counts (no planning ahead)
}

p = argparse.ArgumentParser(); p.add_argument("--data", required=True); p.add_argument("--only", default=None)
p.add_argument("--worker", type=int, default=0); p.add_argument("--of", type=int, default=1)
a = p.parse_args()
c = Cache(a.data); tr, te = ppo.split(c)

if a.only in (None, "baselines"):
    for b in BUDGETS:
        f = f"results/baselines_{a.data}_b{b}.json"
        if not os.path.exists(f):
            json.dump(tune_and_test(c, b, tr, te), open(f, "w"), indent=1); print("baselines", a.data, b, flush=True)

RESIDUAL = ["--residual", "--ent", "0.001"]   # starts as the tuned periodic rule, learns timing deviations
jobs = [(f"runs/{a.data}_b{b}_s{s}", ["--budget", str(b), "--seed", str(s)]) for b in BUDGETS for s in SEEDS]
jobs += [(f"runs/{a.data}_res_b{b}_s{s}", ["--budget", str(b), "--seed", str(s)] + RESIDUAL) for b in BUDGETS for s in SEEDS]
if a.data == "elec2":
    jobs += [(f"runs/{a.data}_{n}_b0.1_s{s}", ["--budget", "0.1", "--seed", str(s)] + fl) for n, fl in ABLATIONS.items() for s in SEEDS]
if a.only in (None, "rl"):
    for k, (out, fl) in enumerate(jobs):
        if k % a.of != a.worker:
            continue
        if os.path.exists(os.path.join(out, "result.json")):
            continue
        print("==", out, flush=True)
        ppo.train(ppo.parser().parse_args(["--data", a.data, "--out", out, "--iters", str(ITERS)] + fl))
