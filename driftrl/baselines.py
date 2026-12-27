"""Hand-designed policies that practitioners actually use, each tuned by grid search on the TRAINING part of
the stream at the same label budget as the agent, then frozen and run once on the test part.

    never        never retrain
    periodic     retrain on the last W batches every k batches
    conf_drop    label-free drift detector: retrain when model confidence has dropped by more than theta
    feat_drift   label-free drift detector: retrain when the feature-mean shift exceeds theta
    probe        buy a small labelled sample every k batches; retrain when its accuracy falls below tau
    hindsight    retrain whenever the TRUE accuracy falls below tau (cheats: sees the answer for free) -
                 an upper reference, not a real method
"""
import itertools
import numpy as np
from .env import DriftEnv, WAIT, PROBE


def choose(env, policy, o, k, pace=False, slack=0.1):
    """One decision: the policy's action, unless the budget (or, with pace=True, an even spending pace over the
    period plus `slack` of the budget) does not allow it. The live service calls this same function."""
    a = policy(env, o, k)
    if not env.mask()[a]:
        a = WAIT
    if pace and a != WAIT:
        elapsed = (env.s - env.start + 1) / (env.end - env.start)
        if env.spent + env._cost(a) > (elapsed + slack) * env.total_budget:
            a = WAIT
    return a


def rollout(env, policy, pace=False, slack=0.1, carry=None):
    o = env.reset(carry); done = False; k = 0
    while not done:
        o, _, done = env.step(choose(env, policy, o, k, pace, slack)); k += 1
    return env.summary()


def _w(env, W):
    return 2 + env.c.windows.index(W)


def make(name, p):
    if name == "never":
        return lambda env, o, k: WAIT
    if name == "periodic":
        return lambda env, o, k: _w(env, p["W"]) if (k + 1) % p["k"] == 0 else WAIT
    if name == "conf_drop":
        return lambda env, o, k: _w(env, p["W"]) if (o[1] > p["theta"] and env.s - env.mt >= p["gap"]) else WAIT
    if name == "feat_drift":
        return lambda env, o, k: _w(env, p["W"]) if (o[3] * 5 > p["theta"] and env.s - env.mt >= p["gap"]) else WAIT
    if name == "probe":
        def wrapped(env, o, k):                                         # probe result is read on the next step
            if env.last_probe is not None and env.probe_t == env.s - 1 and env.last_probe < p["tau"]:
                return _w(env, p["W"])
            return PROBE if (k + 1) % p["k"] == 0 else WAIT
        return wrapped
    if name == "hindsight":
        return lambda env, o, k: _w(env, p["W"]) if env.true_acc() < p["tau"] else WAIT
    raise ValueError(name)


def grid(name, windows):
    W = windows
    if name == "never": return [{}]
    if name == "periodic": return [dict(k=k, W=w) for k, w in itertools.product([1, 2, 3, 5, 7, 10, 14, 21, 30], W)]
    if name == "conf_drop": return [dict(theta=t, W=w, gap=g) for t, w, g in itertools.product([0.01, 0.02, 0.04, 0.06, 0.1, 0.15], W, [1, 3, 7])]
    if name == "feat_drift": return [dict(theta=t, W=w, gap=g) for t, w, g in itertools.product([0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0], W, [1, 3, 7])]
    if name == "probe": return [dict(k=k, tau=t, W=w) for k, t, w in itertools.product([1, 2, 3, 5, 7], [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9], W)]
    if name == "hindsight": return [dict(tau=t, W=w) for t, w in itertools.product([0.5, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9], W)]


NAMES = ["never", "periodic", "conf_drop", "feat_drift", "probe", "hindsight"]


def train_segments(train, ep_len, n=32, seed=0):
    """the same kind of episodes the RL agent trains on: random stretches of the training period"""
    rng = np.random.default_rng(seed)
    return [(s, s + ep_len) for s in rng.integers(train[0], train[1] - ep_len, n)]


def test_segments(test, ep_len, stride=10):
    """every deployment period of length ep_len inside the held-out stream (stride 10 batches)"""
    return [(s, s + ep_len) for s in range(test[0], test[1] - ep_len + 1, stride)]


def evaluate(cache, budget, segs, policy, pace=False):
    rs = [rollout(DriftEnv(cache, budget, *sg), policy, pace) for sg in segs]
    return dict(acc=float(np.mean([r["acc"] for r in rs])), per_segment=[r["acc"] for r in rs],
                retrains=float(np.mean([r["retrains"] for r in rs])), probes=float(np.mean([r["probes"] for r in rs])),
                labels_used=float(np.mean([r["labels_used"] for r in rs])))


def tune_and_test(cache, budget, train, test, ep_len=120):
    """Grid-search each baseline (and whether to pace its budget) for the best mean accuracy over random
    training segments; then run the chosen setting once on the held-out test stream."""
    segs = train_segments(train, ep_len)
    out = {}
    for name in NAMES:
        best = None
        for p in grid(name, cache.windows):
            for pace in (False, True):
                if name == "never" and pace: continue
                acc = float(np.mean([rollout(DriftEnv(cache, budget, *sg), make(name, p), pace)["acc"] for sg in segs]))
                if best is None or acc > best[2]:
                    best = (p, pace, acc)
        te = evaluate(cache, budget, test_segments(test, ep_len), make(name, best[0]), best[1])
        out[name] = dict(params=best[0], pace=best[1], train=best[2], test=te)
    return out
