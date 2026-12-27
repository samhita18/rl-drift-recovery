"""Check the committed results: rerun every tuned baseline and saved agent on the held-out periods.

    python scripts/verify.py elec2        # needs cache/<data>.npz (python -m driftrl.precompute <data>)
"""
import glob, json, sys
import numpy as np
sys.path.insert(0, ".")
from driftrl.baselines import evaluate, make, rollout, test_segments
from driftrl.env import Cache, DriftEnv
from driftrl.ppo import load_policy, load_prior, split

data = sys.argv[1]
c = Cache(data); segs = test_segments(split(c)[1], 120); worst, n = 0.0, 0
for b in (0.05, 0.1, 0.2):
    for name, r in json.load(open(f"results/baselines_{data}_b{b}.json")).items():
        got = evaluate(c, b, segs, make(name, r["params"]), r["pace"])["per_segment"]
        worst = max(worst, np.abs(np.array(got) - r["test"]["per_segment"]).max()); n += 1
for f in sorted(glob.glob(f"runs/{data}_*/result.json")):
    r = json.load(open(f)); a = r["args"]; b = a["budget"]
    kw = dict(use_probe=not a["no_probe"], use_signals=not a["no_signals"], prior=load_prior(data, b) if a.get("residual") else None)
    pi = load_policy(f.replace("result.json", "policy.pt"), c.nA, bool(a.get("residual")))
    got = [rollout(DriftEnv(c, b, *sg, **kw), pi)["acc"] for sg in segs]
    d = np.abs(np.array(got) - r["test"]["per_segment"]).max(); worst = max(worst, d); n += 1
    if d > 1e-4: print("differs:", f, f"{d:.4f}")
print(f"{data}: {n} results rerun, largest difference in any test period: {worst:.6f}")
