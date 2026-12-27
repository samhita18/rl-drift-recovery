"""Non-overlapping comparison and uninterrupted deployment, for every method (see driftrl/continuous.py)
-> results/continuous_<data>.json and .md

    python scripts/continuous.py elec2
"""
import glob, json, sys
import numpy as np
sys.path.insert(0, ".")
from driftrl.baselines import make
from driftrl.continuous import block_ci, last_label_accuracy, run, tune
from driftrl.data import load_stream
from driftrl.env import Cache
from driftrl.ppo import load_policy, load_prior, split

data = sys.argv[1]
c = Cache(data); train, test = split(c)
REAL = ["periodic", "conf_drop", "feat_drift", "probe"]
LABEL = dict(never="Never retrain", periodic="Periodic retrain", conf_drop="Confidence-drop detector",
             feat_drift="Feature-drift detector", probe="Probe-and-retrain", rl="RL agent (PPO)", res="Residual RL",
             redone="Best rule, tuned for this setting")


def compare(a, ref):
    """batch-by-batch difference, averaged over seeds or draws"""
    a = np.atleast_2d(a); ref = np.atleast_2d(ref).mean(0)
    lo, hi = block_ci(a.mean(0) - ref)
    return dict(diff=float(a.mean() - ref.mean()), lo=float(lo), hi=float(hi), seeds=len(a),
                ahead=int((a.mean(1) > ref.mean() + 1e-9).sum()))


res = dict(last_label=last_label_accuracy(load_stream(data), test), separate={}, deployment={})
for b in (0.05, 0.1, 0.2):
    base = json.load(open(f"results/baselines_{data}_b{b}.json"))
    best = max(REAL, key=lambda n: base[n]["train"])
    for key, carry in (("separate", False), ("deployment", True)):
        accs, extra = {}, {}
        for n in ["never"] + REAL:
            accs[n] = run(c, b, test, make(n, base[n]["params"]), base[n]["pace"], carry)[0]
        for n, tag in (("rl", ""), ("res", "res_")):
            prior = load_prior(data, b) if n == "res" else None
            accs[n] = np.stack([run(c, b, test, load_policy(f, c.nA, n == "res"), carry=carry, prior=prior)[0]
                                for f in sorted(glob.glob(f"runs/{data}_{tag}b{b}_s*/policy.pt"))])
        ref = best
        if carry:
            tuned = tune(c, b, train, ["never"] + REAL)
            spec = max(tuned.values(), key=lambda r: r["train"])
            # which rows a probe buys is chance: score the rule over 20 draws, not one lucky one
            draws = [c.redraw_probes(k) for k in range(20)] if spec["policy"] == "probe" else [c]
            runs = [run(d, b, test, make(spec["policy"], spec["params"]), spec["pace"]) for d in draws]
            accs["redone"] = np.stack([r[0] for r in runs])
            use = {k: float(np.mean([r[1][k] for r in runs])) for k in runs[0][1]}
            extra = dict(rule=spec, use=use, tuned=tuned); ref = "redone"
        row = dict(reference=ref, acc={n: float(a.mean()) for n, a in accs.items()},
                   seeds={n: accs[n].mean(1).tolist() for n in accs if accs[n].ndim == 2}, **extra)
        row["versus"] = {n: compare(accs[n], accs[ref]) for n in ("rl", "res", "never")}
        if carry:                                            # the promotion gate asks: better than doing nothing?
            row["versus_never"] = {n: compare(accs[n], accs["never"]) for n in ("redone", "rl", "res")}
        res[key][str(b)] = row
        res["batches"] = len(accs["never"])
    print(data, b, "done", flush=True)
json.dump(res, open(f"results/continuous_{data}.json", "w"), indent=1)

out = []
for key, title in (("separate", "Back-to-back periods, no overlap"), ("deployment", "One uninterrupted deployment")):
    R = res[key]; bs = list(R)
    out += [f"**{title}**", "", "| Method | " + " | ".join(f"{float(b):.0%} labels" for b in bs) + " |", "|---|" + "---|" * len(bs)]
    out += [f"| {LABEL[n]} | " + " | ".join(f"{R[b]['acc'][n]:.1%}" for b in bs) + " |" for n in LABEL if n in R[bs[0]]["acc"]]
    out += ["", "| Method | Budget | Compared with | Difference | 95% interval | Seeds ahead |", "|---|---|---|---|---|---|"]
    for n in ("rl", "res", "never"):
        for b in bs:
            v = R[b]["versus"][n]
            out.append(f"| {LABEL[n]} | {float(b):.0%} | {LABEL[R[b]['reference']]} | {100*v['diff']:+.1f} pts | "
                       f"{100*v['lo']:+.1f} to {100*v['hi']:+.1f} | {v['ahead']}/{v['seeds']} |")
    if key == "deployment":
        out += ["", "| Method vs doing nothing | Budget | Difference | 95% interval | Seeds or draws ahead |", "|---|---|---|---|---|"]
        for n in ("redone", "rl", "res"):
            for b in bs:
                v = R[b]["versus_never"][n]
                out.append(f"| {LABEL[n]} | {float(b):.0%} | {100*v['diff']:+.1f} pts | {100*v['lo']:+.1f} to {100*v['hi']:+.1f} | {v['ahead']}/{v['seeds']} |")
        out += [""] + [f"- {float(b):.0%}: the tuned rule is `{R[b]['rule']['policy']}` {R[b]['rule']['params']}, pace={R[b]['rule']['pace']}, "
                       f"training accuracy {R[b]['rule']['train']:.1%}, {R[b]['use']['retrains']:.0f} retrains and {R[b]['use']['labels_used']:.1%} of labels on the test stream" for b in bs]
    out.append("")
out += [f"Batches compared: {res['batches']}. Repeating the previous row's true label scores {res['last_label']:.1%}."]
open(f"results/continuous_{data}.md", "w").write("\n".join(out) + "\n"); print("\n".join(out))
