"""The same decision problem on a live stream: no tables, no future.

LiveController inherits the budget accounting, the action mask and the observation from DriftEnv, and picks actions
with the same baselines.choose(), so what runs in production is what was evaluated. Only three things differ:
the deployed model is really trained, its confidence is really computed, and labels are asked for and arrive later.

    ctl = LiveController(spec, X_hist, y_hist)       # 30 labelled batches of history
    out = ctl.batch(X)                               # predictions + maybe a label request
    ctl.labels(out["request"]["id"], [...])          # the labels it asked for -> probe result, or a retrained model
"""
from types import SimpleNamespace
import time
import numpy as np

from .baselines import choose, make
from .data import WINDOWS
from .env import DriftEnv, PROBE, WAIT
from .precompute import new_model

KEEP = max(WINDOWS)                      # batches of raw data kept: the longest retraining window


class ConstantModel:
    """used when a training window holds a single class"""
    def __init__(self, label): self.classes_ = np.array([label])
    def predict_proba(self, X): return np.ones((len(X), 1))


def fit(X, y):
    return new_model().fit(X, y) if len(np.unique(y)) > 1 else ConstantModel(y[0])


def build_policy(spec, nA):
    """spec: {"policy": <baseline name>, "params", "pace"} or {"policy": "rl", "path": policy.pt}"""
    if spec["policy"] == "rl":
        from .ppo import load_policy     # torch is needed only when an RL agent is deployed
        return load_policy(spec["path"], nA)
    if spec["policy"] == "hindsight":
        raise ValueError("the hindsight rule needs the true accuracy for free: it cannot be deployed")
    return make(spec["policy"], spec["params"])


class LiveController(DriftEnv):
    def __init__(self, spec, X_hist, y_hist, probe_n=8, init_window=14, probe_rows=None):
        X_hist, y_hist = np.asarray(X_hist, np.float32), np.asarray(y_hist)
        if X_hist.ndim != 3 or len(X_hist) < KEEP or y_hist.shape != X_hist.shape[:2]:
            raise ValueError(f"need at least {KEEP} labelled batches of history, all the same size")
        H, B, _ = X_hist.shape
        c = SimpleNamespace(windows=list(WINDOWS), nA=2 + len(WINDOWS), B=B, probe_n=min(probe_n, B),
                            fmean=X_hist.mean(1), fstd=X_hist.std(1))
        super().__init__(c, spec["budget"], H, H + spec["period"], init_window)
        self.spec, self.period = spec, spec["period"]
        self.X = {i: X_hist[i] for i in range(H - KEEP, H)}
        self.y = {i: y_hist[i] for i in range(H - KEEP, H)}
        self.pred, self.owned = {}, np.ones(H, bool)
        self.first = H                                           # index of the first live batch
        self.s, self.mt, self.mW = H - 1, H, init_window
        self.model = fit(np.concatenate(X_hist[H - init_window:]), np.concatenate(y_hist[H - init_window:]))
        self.model_version, self.fresh = 1, True                 # fresh: this model has not served a batch yet
        self.last_probe = self.ref_probe = None; self.probe_t = H
        self.just_retrained = False
        self.request, self.n_requests = None, 0
        self.measured = None                                     # accuracy on labels we paid for: (batch, value)
        self.total_labels = self.total_retrains = self.total_probes = 0
        self.last_fit_s = 0.0
        self._rng, self._probe_rows = np.random.default_rng(0), probe_rows
        self._new_period(H)
        self.policy = build_policy(spec, c.nA)

    def __getstate__(self):                                      # policies are functions: rebuild them from the spec
        return {k: v for k, v in self.__dict__.items() if k != "policy"}

    def __setstate__(self, d):
        self.__dict__.update(d); self.policy = build_policy(self.spec, self.c.nA)

    def _new_period(self, start):
        self.start, self.end = start, start + self.period
        self.total_budget = self.budget = self.f * self.period * self.c.B
        self.spent = self.k = 0

    def _conf(self):
        return self.conf

    # ------------------------------------------------------------------ one batch
    def batch(self, X):
        X = np.asarray(X, np.float32); c = self.c
        if X.shape != (c.B, c.fmean.shape[1]):
            raise ValueError(f"expected a batch of {c.B} rows x {c.fmean.shape[1]} features, got {X.shape}")
        if not np.isfinite(X).all():
            raise ValueError("features must be finite numbers")
        s = self.s = self.s + 1
        if s >= self.end:
            self._new_period(s)
        elif s > self.start:
            self.k += 1
        p = self.model.predict_proba(X)
        pred = self.model.classes_[p.argmax(1)]
        self.conf = np.float32(p.max(1).mean())
        c.fmean = np.vstack([c.fmean, X.mean(0)]); c.fstd = np.vstack([c.fstd, X.std(0)])
        self.owned = np.append(self.owned, False)
        self.X[s], self.pred[s] = X, pred
        # keep the longest window, plus whatever a late label request still needs
        oldest = min(s - KEEP + 1, self.request["t"] - self.request["W"] if self.request and "t" in self.request else s)
        for d in (self.X, self.y, self.pred):
            for b in [b for b in d if b < oldest]:
                del d[b]
        first = self.fresh
        self.just_retrained = first and self.model_version > 1 and s > self.start
        if first:
            self.conf_dep, self.conf_hist, self.fresh = self.conf, [], False
        self.conf_hist = (self.conf_hist + [self.conf])[-10:]
        # as in the experiments, the last batch of a period takes no decision; nor does one while labels are awaited
        a = WAIT
        if self.request is None and s < self.end - 1:
            a = choose(self, self.policy, self.obs(), self.k, self.spec.get("pace", False))
        if a != WAIT:
            self._ask(a)
        return dict(batch=s, model_version=self.model_version, predictions=pred.tolist(),
                    action="wait" if a == WAIT else self.request["action"], request=self.request)

    def _ask(self, a):
        """turn an action into the exact labels to buy; they are paid for now"""
        s, cost = self.s, self._cost(a)
        self.n_requests += 1
        if a == PROBE:
            rows = self._probe_rows(s) if self._probe_rows else np.sort(self._rng.choice(self.c.B, self.c.probe_n, replace=False))
            need = [dict(batch=s, rows=[int(r) for r in rows])]
            self.request = dict(id=self.n_requests, action="probe", need=need, cost=cost)
        else:
            W = self.c.windows[a - 2]; t = s + 1
            need = [dict(batch=b, rows=None) for b in range(t - W, t) if not self.owned[b]]
            self.request = dict(id=self.n_requests, action=f"retrain_{W}", need=need, cost=cost, t=t, W=W)
        self.budget -= cost; self.spent += cost; self.total_labels += cost
        if a != PROBE and not need:                              # every label is already owned: retrain at once
            self.labels(self.request["id"], [])

    # ------------------------------------------------------------------ labels arrive
    def labels(self, request_id, labels):
        """labels: one list per entry of request["need"], in the same order"""
        r = self.request
        if r is None or r["id"] != request_id:
            raise KeyError("no such open label request")
        sizes = [self.c.B if n["rows"] is None else len(n["rows"]) for n in r["need"]]
        if [len(y) for y in labels] != sizes:
            raise ValueError(f"expected {sizes} labels, got {[len(y) for y in labels]}")
        labels = [np.asarray(y) for y in labels]
        if r["action"] == "probe":
            n = r["need"][0]
            self.last_probe = float(np.float32((self._served(n) == labels[0]).mean()))
            self.probe_t = self.s
            if self.ref_probe is None: self.ref_probe = self.last_probe
            self.measured = (n["batch"], self.last_probe); self.total_probes += 1
        else:
            t, W = r["t"], r["W"]
            for n, y in zip(r["need"], labels):
                self.y[n["batch"]] = y; self.owned[n["batch"]] = True
            if labels and r["need"][-1]["batch"] in self.pred:
                n = r["need"][-1]
                self.measured = (n["batch"], float((self._served(n) == labels[-1]).mean()))
            t0 = time.time()
            self.model = fit(np.concatenate([self.X[b] for b in range(t - W, t)]), np.concatenate([self.y[b] for b in range(t - W, t)]))
            self.last_fit_s = time.time() - t0
            self.mt, self.mW, self.fresh = t, W, True
            self.model_version += 1; self.total_retrains += 1
            self.last_probe = self.ref_probe = None
        self.request = None
        return dict(action=r["action"], model_version=self.model_version, measured_accuracy=self.measured and self.measured[1])

    def _served(self, need):
        p = self.pred[need["batch"]]
        return p if need["rows"] is None else p[need["rows"]]

    def status(self):
        return dict(batch=self.s, policy=self.spec["policy"], model_version=self.model_version,
                    model_age=max(0, self.s - self.mt), model_window=self.mW,
                    budget_left=self.budget, budget_total=self.total_budget, period_step=self.s - self.start,
                    period=self.period, confidence=float(self.conf) if hasattr(self, "conf") else None,
                    drift=min(self._drift(), 5.0) if hasattr(self, "conf") else None,
                    measured_accuracy=self.measured and self.measured[1],
                    labels_bought=self.total_labels, retrains=self.total_retrains, probes=self.total_probes, start_batch=self.first,
                    waiting_for_labels=self.request is not None,
                    request_age=self.s - max([n["batch"] for n in self.request["need"]]) if self.request else 0)
