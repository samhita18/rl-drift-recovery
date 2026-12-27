"""Pre-compute everything the environment needs, once per dataset.

The deployed model is always "gradient boosting trained on the last W batches before time t".
There are only (number of batches) x (number of window sizes) such models, so we train every one of them
once and store, for every later batch:
    acc   - true accuracy on that batch          (the reward; hidden from the agent)
    conf  - mean top-class probability           (label-free signal the agent can see)
    probe - accuracy on a fixed small labelled sample of that batch (what a paid "probe" reveals)
After this, an episode is pure table look-ups, which makes RL training and fair baseline tuning cheap.

    python -m driftrl.precompute elec2
    python -m driftrl.precompute covertype
"""
import os, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from threadpoolctl import threadpool_limits

from .data import load_stream, WINDOWS

OUT = os.path.join(os.path.dirname(__file__), "..", "cache")


def new_model():
    """The deployed model. The live service trains exactly the same one."""
    return HistGradientBoostingClassifier(max_iter=50, max_leaf_nodes=15, early_stopping=False, random_state=0)


def compute(S, name):
    X, y, B, T, ev = S["X"], S["y"], S["batch"], S["T"], S["eval_rows"]
    classes = np.unique(y)
    rng = np.random.default_rng(0)
    # rows used to score each batch (all rows for Elec2; a fixed sample for the big Covertype batches)
    eval_idx = [np.sort(rng.choice(np.arange(s * B, (s + 1) * B), ev, replace=False)) if ev < B
                else np.arange(s * B, (s + 1) * B) for s in range(T)]
    probe_idx = [e[rng.choice(len(e), S["probe"], replace=False)] for e in eval_idx]
    Xe = np.concatenate([X[e] for e in eval_idx]); ye = np.concatenate([y[e] for e in eval_idx])
    nE = len(eval_idx[0])
    pos = {s: np.searchsorted(eval_idx[s], probe_idx[s]) for s in range(T)}

    t_first = max(WINDOWS)                               # first time step at which every window exists
    models = [(t, W) for t in range(t_first, T) for W in WINDOWS]
    M = len(models)
    acc = np.full((M, T), np.nan, np.float32); conf = np.full((M, T), np.nan, np.float32)
    probe = np.full((M, T), np.nan, np.float32)
    t0 = time.time()

    def one(k):
        t, W = models[k]
        lo, hi = (t - W) * B, t * B
        ys = y[lo:hi]; ye_ = ye[t * nE:]                 # only batches after training are ever used
        p = np.zeros((len(ye_), len(classes)), np.float32)
        if len(np.unique(ys)) < 2:                       # a window with one class only: constant model
            p[:, np.searchsorted(classes, ys[0])] = 1.0
        else:
            m = new_model().fit(X[lo:hi], ys)
            p[:, np.searchsorted(classes, m.classes_)] = m.predict_proba(Xe[t * nE:])
        ok = (classes[p.argmax(1)] == ye_).reshape(T - t, nE)
        return ok.mean(1), p.max(1).reshape(T - t, nE).mean(1), [ok[s - t, pos[s]].mean() for s in range(t, T)]

    # one core per model: scikit-learn's own threads do not help on training sets this small
    with threadpool_limits(1), ThreadPoolExecutor(os.cpu_count()) as pool:
        for k, r in enumerate(pool.map(one, range(M))):
            t = models[k][0]
            acc[k, t:], conf[k, t:], probe[k, t:] = r
            if k % 250 == 0:
                print(f"{name}: {k}/{M} models ({time.time() - t0:.0f}s)", flush=True)
    # per-batch feature means/stds for the label-free drift signal
    fm = np.stack([X[s * B:(s + 1) * B].mean(0) for s in range(T)]); fs = np.stack([X[s * B:(s + 1) * B].std(0) for s in range(T)])
    print(f"{name}: {M} models in {time.time() - t0:.0f}s", flush=True)
    return dict(acc=acc, conf=conf, probe=probe, models=np.array(models), fmean=fm, fstd=fs, B=B, T=T, probe_n=S["probe"],
                windows=np.array(WINDOWS), t_first=t_first)


def main(name):
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(os.path.join(OUT, f"{name}.npz"), **compute(load_stream(name), name))


if __name__ == "__main__":
    main(sys.argv[1])
