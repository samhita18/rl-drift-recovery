"""Run the promotion gate and write the deployed policy to deploy/champion.json.

    python scripts/promote.py --data elec2 --budget 0.2
"""
import argparse, json, sys
sys.path.insert(0, ".")
from driftrl.gate import decide

p = argparse.ArgumentParser()
p.add_argument("--data", default="elec2"); p.add_argument("--budget", type=float, default=0.2)
p.add_argument("--track", action="store_true", help="record the decision in MLflow")
a = p.parse_args()
R = json.load(open(f"results/continuous_{a.data}.json"))["deployment"]
for b, row in R.items():
    champ, log = decide(row)
    print(f"\n{a.data}, {float(b):.0%} of labels -> champion: {champ}")
    for d in log:
        print(f"  {d['challenger']:<5} vs {d['against']:<6} {100*d['diff']:+5.1f} pts, 95% interval {100*d['lo']:+.1f} to {100*d['hi']:+.1f}, "
              f"seeds ahead {d['ahead']}/{d['seeds']}  {'pass' if d['passed'] else 'no'}")
    if float(b) != a.budget: continue
    rule = row["rule"]
    spec = {"never": dict(policy="never", params={}, pace=False),
            "rule": {k: rule[k] for k in ("policy", "params", "pace")},
            "rl": dict(policy="rl", path=f"runs/{a.data}_b{b}_s0/policy.pt", params={}, pace=False)}.get(champ)
    if spec is None: sys.exit("the residual agent has no live version: deploy its rule or the RL agent")
    spec.update(data=a.data, budget=a.budget, period=120, probe_n=dict(elec2=8, covertype=20)[a.data])
    json.dump(spec, open("deploy/champion.json", "w"), indent=1)
    if a.track:
        from driftrl.tracking import log_gate
        log_gate(a.data, a.budget, champ, log)
print("\ndeployed:", open("deploy/champion.json").read())
