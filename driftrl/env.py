"""The decision problem: keep a deployed model accurate on a drifting stream under a label budget.

Every step is one batch of the real stream (one day for Elec2):
  1. the deployed model predicts the batch; its accuracy is the reward (the agent never sees it directly);
  2. the agent sees only label-free signals (model confidence, feature drift) plus whatever it paid to learn;
  3. it picks one action:
        WAIT                 do nothing (free)
        PROBE                buy a few labels of this batch to measure accuracy (costs `probe_n` labels)
        RETRAIN_W (W in 1,3,7,14,30)
                             buy the labels of the last W batches and retrain on them
                             (labels already owned are not paid twice)
     Any action that costs more labels than are left in the budget is masked out.

The budget is a fraction of all labels in the episode, so "10%" means at most one label in ten can be bought.
Model accuracies, confidences and probe results come from `precompute.py`, so a step is a table look-up.
"""
import os
import numpy as np

CACHE = os.path.join(os.path.dirname(__file__), "..", "cache")
WAIT, PROBE = 0, 1
OBS_DIM = 20


class Cache:
    def __init__(self, name):
        z = np.load(os.path.join(CACHE, f"{name}.npz"))
        self.name = name
        self.acc, self.conf, self.probe = z["acc"], z["conf"], z["probe"]
        self.fmean, self.fstd = z["fmean"], z["fstd"]
        self.B, self.T, self.probe_n = int(z["B"]), int(z["T"]), int(z["probe_n"])
        self.windows = [int(w) for w in z["windows"]]
        self.t_first = int(z["t_first"])
        self.nA = 2 + len(self.windows)
        self.eval_rows = min(self.B, 200)                  # rows each batch is scored on (see data.py)

    def redraw_probes(self, seed):
        """The same stream with other rows bought by every probe. Drawing probe_n of the scored rows without
        replacement is a hypergeometric draw from the number of rows the model got right."""
        import copy
        c = copy.copy(self); right = np.rint(np.nan_to_num(self.acc) * self.eval_rows).astype(int)
        draw = np.random.default_rng(seed).hypergeometric(right, self.eval_rows - right, self.probe_n)
        c.probe = np.where(np.isnan(self.acc), np.nan, draw / self.probe_n).astype(np.float32)
        return c

    def mid(self, t, W):
        """row of the model trained on batches [t-W, t) (serves from batch t onward)"""
        return (t - self.t_first) * len(self.windows) + self.windows.index(W)


class DriftEnv:
    def __init__(self, cache, budget_frac, start, end, init_window=14, use_probe=True, use_signals=True,
                 relative_reward=True, prior=None):
        self.c, self.f = cache, budget_frac
        self.relative_reward = relative_reward
        # residual mode: prior = the tuned periodic rule {"k","W","pace"}. The agent sees what the rule would do
        # (obs 18-19) and gets one extra action, "follow the rule" (see ppo.py), on top of the normal ones.
        self.prior = prior
        self.start, self.end = start, end
        self.init_window, self.use_probe, self.use_signals = init_window, use_probe, use_signals

    # ------------------------------------------------------------------ helpers
    def _cost(self, a):
        c = self.c
        if a == WAIT: return 0
        if a == PROBE: return c.probe_n if self.use_probe else 10 ** 9
        W = c.windows[a - 2]; t = self.s + 1
        if t - W < 0: return 10 ** 9
        return c.B * int((~self.owned[t - W:t]).sum())

    def mask(self):
        return np.array([self._cost(a) <= self.budget for a in range(self.c.nA)])

    def _conf(self):
        """mean top-class probability of the deployed model on the current batch"""
        return self.c.conf[self.m, self.s]

    def _drift(self):
        """mean standardised shift of feature means: current batch vs the deployed model's training window"""
        t, W = self.mt, self.mW
        mu = self.c.fmean[t - W:t].mean(0); sd = self.c.fstd[t - W:t].mean(0) + 1e-6
        return float(np.mean(np.abs(self.c.fmean[self.s] - mu) / sd))

    def obs(self):
        c, s = self.c, self.s
        conf = self._conf()
        o = np.zeros(OBS_DIM, np.float32)
        if self.use_signals:
            o[0] = conf
            o[1] = self.conf_dep - conf                                   # confidence drop since deployment
            o[2] = conf - np.mean(self.conf_hist[-4:-1]) if len(self.conf_hist) > 1 else 0.0
            o[3] = min(self._drift(), 5.0) / 5.0
        if self.last_probe is not None:
            o[4] = self.last_probe; o[5] = min(s - self.probe_t, 30) / 30; o[6] = 1.0
            o[7] = self.last_probe - self.ref_probe if self.ref_probe is not None else 0.0
        o[8] = min(s - self.mt, 60) / 60                                  # model age
        o[9 + self.c.windows.index(self.mW)] = 1.0                        # current window (one-hot, 5)
        left_steps = self.end - 1 - s
        o[14] = self.budget / self.total_budget
        o[15] = left_steps / (self.end - self.start)
        o[16] = min(self.budget / max(1, left_steps * c.B) / max(self.f, 1e-6), 3.0) / 3.0   # budget pace
        o[17] = float(self.just_retrained)
        if self.prior is not None:
            o[18] = float(self.rule_action() != WAIT)
            o[19] = ((self.prior["k"] - 1 - self.k % self.prior["k"]) % self.prior["k"]) / self.prior["k"]
        return o

    def rule_action(self):
        """what the tuned periodic rule would do at this step (with its pacing guard, if it was tuned with one)"""
        p = self.prior
        if (self.k + 1) % p["k"] != 0:
            return WAIT
        a = 2 + self.c.windows.index(p["W"])
        if self._cost(a) > self.budget:
            return WAIT
        if p.get("pace"):
            elapsed = (self.s - self.start + 1) / (self.end - self.start)
            if self.spent + self._cost(a) > (elapsed + 0.1) * self.total_budget:
                return WAIT
        return a

    # ------------------------------------------------------------------ API
    def reset(self, carry=None):
        """Start a period. carry=<finished env>: keep its model, bought labels and probe history, and only renew the
        budget, as a deployment that runs one period after another would."""
        c = self.c
        if carry is not None:
            for a in ("mt", "mW", "m", "m0", "owned", "conf_dep", "conf_hist", "last_probe", "ref_probe", "probe_t"):
                setattr(self, a, getattr(carry, a))
            self.s = self.start
            self.total_budget = self.budget = self.f * (self.end - self.start) * c.B
            self.conf_hist.append(self._conf()); self.just_retrained = False
            self.accs = [c.acc[self.m, self.s]]; self.actions = []; self.spent = 0; self.k = 0
            return self.obs()
        self.s = self.start
        self.mt, self.mW = self.start, self.init_window
        self.m = self.m0 = c.mid(self.mt, self.mW)
        self.owned = np.zeros(c.T, bool); self.owned[:self.start] = True     # history before deployment is labelled
        self.total_budget = self.budget = self.f * (self.end - self.start) * c.B
        self.conf_dep = c.conf[self.m, self.s]; self.conf_hist = [self.conf_dep]
        self.last_probe = self.ref_probe = None; self.probe_t = self.s
        self.just_retrained = False
        self.accs = [c.acc[self.m, self.s]]; self.actions = []; self.spent = 0; self.k = 0
        return self.obs()

    def step(self, a):
        c = self.c
        self.k += 1
        cost = self._cost(a)
        assert cost <= self.budget + 1e-9, "masked action taken"
        self.budget -= cost; self.spent += cost; self.actions.append(a)
        self.just_retrained = False
        if a == PROBE:
            self.last_probe = float(c.probe[self.m, self.s]); self.probe_t = self.s
            if self.ref_probe is None: self.ref_probe = self.last_probe
        elif a >= 2:
            W = c.windows[a - 2]; t = self.s + 1
            self.owned[t - W:t] = True
            self.mt, self.mW = t, W; self.m = c.mid(t, W)
            self.last_probe = self.ref_probe = None; self.just_retrained = True
        self.s += 1
        r = float(c.acc[self.m, self.s])
        self.accs.append(r)
        if self.relative_reward:
            # minus the accuracy the ORIGINAL (never retrained) model gets on the same batch: removes batch-to-batch
            # difficulty, which is the same for every policy; that term does not depend on the agent's actions,
            # so the best policy is unchanged, but the learning signal is far less noisy
            r -= float(c.acc[self.m0, self.s])
        if a >= 2:
            self.conf_dep = c.conf[self.m, self.s]; self.conf_hist = []
        self.conf_hist.append(c.conf[self.m, self.s])
        done = self.s >= self.end - 1
        return self.obs(), r, done

    def true_acc(self):
        """accuracy of the current model on the batch it just served (only the hindsight baseline may use this)"""
        return float(self.c.acc[self.m, self.s])

    def summary(self):
        return dict(acc=float(np.mean(self.accs)), labels_used=self.spent / (self.total_budget / max(self.f, 1e-9)),
                    retrains=int(sum(a >= 2 for a in self.actions)), probes=int(sum(a == PROBE for a in self.actions)))
