"""PPO agent with action masking (budget), trained on random segments of the training part of the stream.

    python -m driftrl.ppo --data elec2 --budget 0.1 --seed 0 --out runs/elec2_b0.1_s0
"""
import argparse, json, os, time
import numpy as np
import torch, torch.nn as nn

from .baselines import rollout
from .env import Cache, DriftEnv, OBS_DIM

torch.set_num_threads(1)


class Policy(nn.Module):
    """nA outputs; in residual mode nA = env actions + 1, output 0 = "follow the tuned rule"."""
    def __init__(self, nA, hid=64, follow_bias=0.0):
        super().__init__()
        self.pi = nn.Sequential(nn.Linear(OBS_DIM, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, nA))
        self.v = nn.Sequential(nn.Linear(OBS_DIM, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh(), nn.Linear(hid, 1))
        if follow_bias:
            with torch.no_grad():
                self.pi[-1].bias[0] += follow_bias        # start as (almost always) following the rule

    def forward(self, o, mask):
        logits = self.pi(o).masked_fill(~mask, -1e9)
        return logits, self.v(o).squeeze(-1)


def split(cache, frac=0.6):
    """chronological split: agent and baselines learn on [t_first, cut), everything is reported on [cut, T)"""
    cut = int(cache.T * frac)
    return (cache.t_first, cut), (cut, cache.T)


def full_mask(env):
    m = env.mask()
    if env.prior is None:
        return m
    # residual agent: follow the rule, wait, probe, or retrain NOW with the rule's own window (timing deviations only)
    keep = np.zeros_like(m); keep[:2] = True; keep[2 + env.c.windows.index(env.prior["W"])] = True
    return np.concatenate([[True], m & keep])


def to_env_action(env, a):
    if env.prior is None:
        return a
    return env.rule_action() if a == 0 else a - 1


def greedy(model):
    """the trained agent as an ordinary policy function (env, obs, step) -> action"""
    def act(env, o, k):
        with torch.no_grad():
            logits, _ = model(torch.from_numpy(o)[None], torch.from_numpy(full_mask(env))[None])
        return to_env_action(env, int(logits.argmax(-1)))
    return act


def load_policy(path, nA, residual=False):
    model = Policy(nA + (1 if residual else 0))
    model.load_state_dict(torch.load(path, weights_only=True)); model.eval()
    return greedy(model)


def greedy_rollout(model, env):
    return rollout(env, greedy(model))


def load_prior(data, budget):
    p = json.load(open(f"results/baselines_{data}_b{budget}.json"))["periodic"]
    return dict(p["params"], pace=p["pace"])


def train(a):
    c = Cache(a.data)
    (tr0, tr1), test = split(c)
    rng = np.random.default_rng(a.seed); torch.manual_seed(a.seed)
    prior = load_prior(a.data, a.budget) if a.residual else None
    model = Policy(c.nA + (1 if prior else 0), follow_bias=5.0 if prior else 0.0)
    opt = torch.optim.Adam(model.parameters(), a.lr)
    kw = dict(use_probe=not a.no_probe, use_signals=not a.no_signals, relative_reward=not a.raw_reward, prior=prior)

    def new_env():
        L = a.ep_len; s0 = int(rng.integers(tr0, tr1 - L))
        e = DriftEnv(c, a.budget, s0, s0 + L, **kw); return e, e.reset()

    envs = [new_env() for _ in range(a.n_envs)]
    obs = [o for _, o in envs]; envs = [e for e, _ in envs]
    log = []; t0 = time.time(); steps = 0; ep_scores = []
    for it in range(a.iters):
        O, M, A, LP, V, R, D = [], [], [], [], [], [], []
        for t in range(a.rollout):
            ot = torch.from_numpy(np.stack(obs)); mt = torch.from_numpy(np.stack([full_mask(e) for e in envs]))
            with torch.no_grad():
                logits, v = model(ot, mt)
                dist = torch.distributions.Categorical(logits=logits); act = dist.sample()
            O.append(ot); M.append(mt); A.append(act); LP.append(dist.log_prob(act)); V.append(v)
            r_, d_ = [], []
            for i, e in enumerate(envs):
                o2, r, d = e.step(to_env_action(e, int(act[i])))
                r_.append(r * a.reward_scale); d_.append(float(d))
                if d:
                    ep_scores.append(e.summary()["acc"]); e2, o2 = new_env(); envs[i] = e2
                obs[i] = o2
            R.append(torch.tensor(r_)); D.append(torch.tensor(d_))
        steps += a.rollout * a.n_envs
        with torch.no_grad():
            _, last_v = model(torch.from_numpy(np.stack(obs)), torch.from_numpy(np.stack([full_mask(e) for e in envs])))
        V.append(last_v)
        adv = torch.zeros(a.rollout, a.n_envs); g = torch.zeros(a.n_envs)
        for t in reversed(range(a.rollout)):
            nonterm = 1 - D[t]
            delta = R[t] + a.gamma * V[t + 1] * nonterm - V[t]
            g = delta + a.gamma * a.lam * nonterm * g; adv[t] = g
        ret = adv + torch.stack(V[:-1])
        O, M, A, LP = torch.cat(O), torch.cat(M), torch.cat(A), torch.cat(LP)
        adv, ret = adv.reshape(-1), ret.reshape(-1)
        adv = (adv - adv.mean()) / (adv.std() + 1e-8)
        n = len(A)
        for _ in range(a.epochs):
            perm = torch.randperm(n)
            for s in range(0, n, a.minibatch):
                mb = perm[s:s + a.minibatch]
                logits, v = model(O[mb], M[mb])
                dist = torch.distributions.Categorical(logits=logits)
                ratio = torch.exp(dist.log_prob(A[mb]) - LP[mb])
                pl = -torch.min(ratio * adv[mb], torch.clamp(ratio, 1 - a.clip, 1 + a.clip) * adv[mb]).mean()
                vl = ((v - ret[mb]) ** 2).mean(); ent = dist.entropy().mean()
                loss = pl + 0.5 * vl - a.ent * ent
                opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 0.5); opt.step()
        if (it + 1) % 10 == 0:
            row = dict(it=it + 1, steps=steps, train_ep_acc=float(np.mean(ep_scores[-50:])) if ep_scores else None,
                       ent=float(ent), t=time.time() - t0)
            log.append(row)
            print(row, flush=True)
    os.makedirs(a.out, exist_ok=True)
    torch.save(model.state_dict(), os.path.join(a.out, "policy.pt"))
    from .baselines import test_segments
    rs = [greedy_rollout(model, DriftEnv(c, a.budget, *sg, **kw)) for sg in test_segments(test, a.ep_len)]
    te = dict(acc=float(np.mean([r["acc"] for r in rs])), per_segment=[r["acc"] for r in rs],
              retrains=float(np.mean([r["retrains"] for r in rs])), probes=float(np.mean([r["probes"] for r in rs])),
              labels_used=float(np.mean([r["labels_used"] for r in rs])))
    res = dict(args=vars(a), test=te, log=log)
    json.dump(res, open(os.path.join(a.out, "result.json"), "w"), indent=1)
    if a.track:
        from .tracking import log_run
        log_run(a.out)
    print("TEST", te, flush=True)
    return res


def parser():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="elec2"); p.add_argument("--budget", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=0); p.add_argument("--out", required=True)
    p.add_argument("--iters", type=int, default=200); p.add_argument("--n-envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=128); p.add_argument("--ep-len", type=int, default=120)
    p.add_argument("--epochs", type=int, default=4); p.add_argument("--minibatch", type=int, default=256)
    p.add_argument("--lr", type=float, default=3e-4); p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--lam", type=float, default=0.95); p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--ent", type=float, default=0.01); p.add_argument("--reward-scale", type=float, default=10.0)
    p.add_argument("--no-probe", action="store_true", help="ablation: agent cannot buy probe labels")
    p.add_argument("--no-signals", action="store_true", help="ablation: agent sees no label-free drift signals")
    p.add_argument("--residual", action="store_true", help="residual RL: extra action 'follow the tuned periodic rule'")
    p.add_argument("--track", action="store_true", help="log this run to MLflow (needs requirements-mlops.txt)")
    p.add_argument("--raw-reward", action="store_true", help="reward = raw accuracy (default: accuracy minus the never-retrained model's)")
    return p


if __name__ == "__main__":
    train(parser().parse_args())
