"""Two checks on the held-out stream that the main tables cannot give.

The 120-batch test periods in the main tables start every 10 batches, so they overlap heavily: 26 periods on Elec2
hold only about 3 periods' worth of independent data. Resampling them as if they were independent gives intervals
that are far too narrow.

carry=False  back-to-back periods that do not overlap, each starting as in the experiments (a fresh model and a fully
             labelled history). Methods are compared batch by batch, and because neighbouring batches are alike the
             interval resamples blocks of 20 consecutive batches.
carry=True   one uninterrupted deployment: the model and the labels actually bought carry over from period to period
             and only the budget is renewed. History is no longer labelled for free.
"""
import numpy as np

from .baselines import grid, make, rollout
from .env import DriftEnv


def run(cache, budget, test, policy, pace=False, carry=True, period=120, min_period=60, **env_kw):
    """accuracy of the deployed model on every held-out batch; a shorter last period gets a proportional budget"""
    accs, env, s, end = [], None, test[0], test[1]
    info = dict(retrains=0, probes=0, labels=0)
    while end - s >= min_period:
        e = DriftEnv(cache, budget, s, min(s + period, end), **env_kw)
        r = rollout(e, policy, pace, carry=env if carry else None)
        info["retrains"] += r["retrains"]; info["probes"] += r["probes"]; info["labels"] += e.spent
        accs += e.accs; env, s = e, e.end
    info["labels_used"] = info.pop("labels") / (len(accs) * cache.B)
    return np.array(accs), info


def block_ci(diff, block=20, n=10000, seed=0):
    """95% interval of the mean of a time series (circular moving-block bootstrap)"""
    rng = np.random.default_rng(seed); m = len(diff)
    idx = (rng.integers(0, m, (n, int(np.ceil(m / block)), 1)) + np.arange(block)) % m
    return np.percentile(diff[idx.reshape(n, -1)[:, :m]].mean(1), [2.5, 97.5])


def last_label_accuracy(stream, test):
    """share of rows whose label equals the previous row's label: a guess that needs every true label, at once, for free"""
    y, B = stream["y"], stream["batch"]
    lo, hi = test[0] * B, test[1] * B
    return float((y[lo:hi] == y[lo - 1:hi - 1]).mean())


def tune(cache, budget, train, names):
    """Grid search for an uninterrupted deployment, on the training stream only -> {name: spec}"""
    out = {}
    for n in names:
        out[n] = max((dict(policy=n, params=p, pace=pace, train=float(run(cache, budget, train, make(n, p), pace)[0].mean()))
                      for p in grid(n, cache.windows) for pace in (False, True)), key=lambda r: r["train"])
    return out
