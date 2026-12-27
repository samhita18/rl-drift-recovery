import numpy as np
from driftrl.env import DriftEnv, WAIT, PROBE
from driftrl.ppo import split
from driftrl.baselines import rollout, make, train_segments
from driftrl.baselines import test_segments as held_out_segments


def test_no_model_is_scored_on_its_own_training_data(c):
    for (t, W) in [(c.t_first, 1), (c.t_first + 100, 30), (c.T - 2, 7)]:
        row = c.mid(t, W)
        assert np.isnan(c.acc[row, :t]).all() and not np.isnan(c.acc[row, t:]).any()


def test_never_retrain_matches_the_table(c):
    e = DriftEnv(c, 0.1, 100, 220); r = rollout(e, make("never", {}))
    assert abs(r["acc"] - c.acc[c.mid(100, 14), 100:220].mean()) < 1e-6 and r["labels_used"] == 0


def test_budget_is_never_exceeded_by_a_random_policy(c):
    rng = np.random.default_rng(0)
    for f in (0.02, 0.1, 0.3):
        e = DriftEnv(c, f, 200, 320); e.reset(); done = False
        while not done:
            a = int(rng.choice(np.flatnonzero(e.mask())))
            _, _, done = e.step(a)
        assert e.spent <= e.total_budget + 1e-6


def test_labels_are_not_paid_twice(c):
    e = DriftEnv(c, 1.0, 200, 320); e.reset()
    e.step(2 + c.windows.index(7))               # buys the last 7 batches' labels (minus history already owned)
    before = e.spent
    e.step(2 + c.windows.index(3))               # 3 batches: two already owned, one new
    assert e.spent - before == c.B


def test_unaffordable_actions_are_masked(c):
    e = DriftEnv(c, 0.001, 200, 320); e.reset()
    m = e.mask()
    assert m[WAIT] and not m[2 + c.windows.index(30)]


def test_train_and_test_periods_do_not_overlap(c):
    tr, te = split(c)
    assert tr[1] <= te[0]
    assert all(s1 <= tr[1] for _, s1 in train_segments(tr, 120))
    assert all(s0 >= te[0] for s0, _ in held_out_segments(te, 120))


def test_carry_keeps_the_model_and_the_labels_but_renews_the_budget(c):
    e = DriftEnv(c, 0.1, 60, 120); rollout(e, make("periodic", dict(k=5, W=1)))
    n = DriftEnv(c, 0.1, 120, 180); n.reset(carry=e)
    assert (n.mt, n.mW) == (e.mt, e.mW) and n.owned.sum() == e.owned.sum()
    assert n.budget == n.total_budget and n.spent == 0
    assert abs(n.accs[0] - c.acc[c.mid(e.mt, e.mW), 120]) < 1e-9


def test_redrawn_probes_are_unbiased(c):
    row = c.mid(60, 14); true = c.acc[row, 60:]
    draws = np.stack([c.redraw_probes(k).probe[row, 60:] for k in range(30)])
    assert set(np.unique(np.rint(draws * 8) - draws * 8)) == {0.0}          # eighths: 8 rows were bought
    assert abs(draws.mean() - true.mean()) < 0.01 and draws.std(0).mean() > 0.05
