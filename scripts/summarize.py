"""Tables and figures from results/ and runs/.

    python scripts/summarize.py            # -> results/summary.md, results/*.png
"""
import glob, json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BUDGETS = [0.05, 0.1, 0.2]
REAL = ["periodic", "conf_drop", "feat_drift", "probe"]           # baselines that do not cheat
LABEL = dict(never="Never retrain", periodic="Periodic retrain", conf_drop="Confidence-drop detector",
             feat_drift="Feature-drift detector", probe="Probe-and-retrain", hindsight="Hindsight trigger (cheats)")
out = []
P = lambda *x: out.append(" ".join(str(v) for v in x))


def rl_runs(data, tag, root="runs"):
    rs = [json.load(open(f)) for f in sorted(glob.glob(f"{root}/{data}_{tag}_s*/result.json"))]
    return rs


def seg_matrix(rs):
    return np.array([r["test"]["per_segment"] for r in rs])          # seeds x segments


def dataset(data, title):
    P(f"\n## {title}\n")
    P("Mean accuracy over every 120-batch deployment period of the held-out stream (last 40%), at the same label budget.")
    P("RL: mean ± std over 5 seeds. Baselines: tuned on the training stream, deterministic.\n")
    head = "| Method | " + " | ".join(f"{int(b * 100)}% labels" for b in BUDGETS) + " |"
    P(head); P("|---|" + "---|" * len(BUDGETS))
    base = {b: json.load(open(f"results/baselines_{data}_b{b}.json")) for b in BUDGETS
            if os.path.exists(f"results/baselines_{data}_b{b}.json")}
    for name in ["never"] + REAL + ["hindsight"]:
        cells = [f"{base[b][name]['test']['acc']:.3f}" if b in base else "–" for b in BUDGETS]
        P(f"| {LABEL[name]} | " + " | ".join(cells) + " |")
    agents = {}
    for label, tag, root in [("**RL agent (PPO)**", "", "runs"),
                             ("**Residual RL (starts as the periodic rule, learns timing)**", "res_", "runs")]:
        got = {b: rl_runs(data, f"{tag}b{b}", root) for b in BUDGETS}
        got = {b: v for b, v in got.items() if v}
        if not got: continue
        agents[label] = got
        cells = [f"{np.mean([r['test']['acc'] for r in got[b]]):.3f} ± {np.std([r['test']['acc'] for r in got[b]], ddof=1):.3f}"
                 if b in got else "–" for b in BUDGETS]
        P(f"| {label} | " + " | ".join(cells) + " |")
    rl = agents.get("**RL agent (PPO)**", {})

    P("\n**Each agent vs the best non-cheating baseline** (accuracy difference per test period, averaged over seeds; "
      "best baseline = best TRAINING score, as a practitioner would choose; the periods overlap, so the uncertainty is "
      "worked out separately in results/continuous_*.md)\n")
    P("| Agent | Budget | Best baseline (by train) | Agent − baseline | seeds ahead |")
    P("|---|---|---|---|---|")
    rows = {}
    for label, got in agents.items():
        for b in BUDGETS:
            if b not in got or b not in base: continue
            name = max(REAL, key=lambda n: base[b][n]["train"])
            bl = np.array(base[b][name]["test"]["per_segment"])
            M = seg_matrix(got[b])
            d = M.mean(0) - bl
            ahead = int((M.mean(1) > bl.mean() + 1e-9).sum())
            rows[(label, b)] = (name, d.mean())
            P(f"| {label.strip('*').split(' (')[0]} | {int(b * 100)}% | {LABEL[name]} ({bl.mean():.3f}) | {d.mean():+.3f} | {ahead}/{len(M)} |")
    # behaviour
    P("\n**How each method spends the budget (per 120-batch period, 10% budget)**\n")
    P("| Method | Retrains | Probes | Labels used |"); P("|---|---|---|---|")
    if 0.1 in base:
        for name in ["never"] + REAL + ["hindsight"]:
            t = base[0.1][name]["test"]
            P(f"| {LABEL[name]} | {t['retrains']:.1f} | {t['probes']:.1f} | {t['labels_used']:.3f} |")
    for label, got in agents.items():
        if 0.1 in got:
            t = [r["test"] for r in got[0.1]]
            P(f"| {label.strip('*').split(' (')[0]} | {np.mean([x['retrains'] for x in t]):.1f} | {np.mean([x['probes'] for x in t]):.1f} | "
              f"{np.mean([x['labels_used'] for x in t]):.3f} |")
    # ablations
    abl = [("RL agent (full)", "b0.1"), ("no probe action", "no_probe_b0.1"), ("no label-free signals", "no_signals_b0.1"),
           ("myopic (γ = 0)", "myopic_b0.1")]
    if any(rl_runs(data, t) for _, t in abl[1:]):
        P("\n**Ablations (10% budget, 5 seeds each)**\n")
        P("| Variant | Test accuracy |"); P("|---|---|")
        for lab, tag in abl:
            rs = rl_runs(data, tag)
            if rs:
                acc = [r["test"]["acc"] for r in rs]
                P(f"| {lab} | {np.mean(acc):.3f} ± {np.std(acc, ddof=1):.3f} |")
    # figure: accuracy vs budget
    if base:
        plt.figure(figsize=(6, 4))
        bs = sorted(base)
        for name in REAL + ["never"]:
            plt.plot([b * 100 for b in bs], [base[b][name]["test"]["acc"] for b in bs], "o--", label=LABEL[name], alpha=.7)
        plt.plot([b * 100 for b in bs], [base[b]["hindsight"]["test"]["acc"] for b in bs], "k:", label=LABEL["hindsight"])
        for (label, got), col in zip(agents.items(), ["C3", "C4"]):
            rb = sorted(got)
            m = [np.mean([r["test"]["acc"] for r in got[b]]) for b in rb]
            sd = [np.std([r["test"]["acc"] for r in got[b]], ddof=1) for b in rb]
            plt.errorbar([b * 100 for b in rb], m, yerr=sd, fmt="o-", color=col, lw=2.5, capsize=4,
                         label=label.strip("*").split(" (")[0])
        plt.xlabel("label budget (% of stream labelled)"); plt.ylabel("held-out accuracy"); plt.title(title)
        plt.legend(fontsize=7); plt.grid(alpha=.3); plt.tight_layout()
        plt.savefig(f"results/{data}_accuracy_vs_budget.png", dpi=150); plt.close()
    return rows


if __name__ == "__main__":
    for d, t in [("elec2", "Elec2 (electricity market, 1 batch = 1 day)"),
                 ("covertype", "Covertype (forest cover, 1 batch = 1,000 records)")]:
        if glob.glob(f"results/baselines_{d}_*.json"):
            dataset(d, t)
    open("results/summary.md", "w").write("\n".join(out) + "\n")
    print("\n".join(out))
