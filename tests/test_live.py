"""The live controller must do exactly what the experiments measured, and survive real-life label delivery."""
import pickle
import numpy as np, pytest
from driftrl.baselines import make, rollout
from driftrl.env import DriftEnv
from driftrl.live import LiveController
from driftrl.ppo import load_policy

START, PERIOD, N = 60, 60, 120                      # two periods: the second one carries the model over
SPECS = {
    "periodic": dict(policy="periodic", params=dict(k=10, W=3), pace=False),
    "paced daily": dict(policy="periodic", params=dict(k=1, W=1), pace=True),
    "confidence": dict(policy="conf_drop", params=dict(theta=0.02, W=30, gap=1), pace=False),
    "features": dict(policy="feat_drift", params=dict(theta=0.25, W=3, gap=3), pace=True),
    "probe": dict(policy="probe", params=dict(k=3, tau=0.75, W=3), pace=False),
    "rl": dict(policy="rl", path="runs/elec2_b0.1_s0/policy.pt"),
}


@pytest.fixture(scope="module")
def days(stream):
    B = stream["batch"]
    return stream["X"].reshape(-1, B, 7), stream["y"].reshape(-1, B)


@pytest.fixture(scope="module")
def probe_rows(stream):
    """the same probe rows as precompute.py drew"""
    rng = np.random.default_rng(0)
    rows = [np.sort(rng.choice(stream["batch"], stream["probe"], replace=False)) for _ in range(stream["T"])]
    return lambda s: rows[s]


def controller(spec, days, **kw):
    X, y = days
    return LiveController(dict(spec, budget=0.1, period=PERIOD), X[:START], y[:START], **kw)


def answer(ctl, y):
    r = ctl.request
    if r:
        ctl.labels(r["id"], [y[n["batch"]] if n["rows"] is None else y[n["batch"]][n["rows"]] for n in r["need"]])


@pytest.mark.parametrize("name", SPECS)
def test_live_run_equals_the_experiment(c, days, probe_rows, name):
    spec = SPECS[name]; X, y = days
    policy = load_policy(spec["path"], c.nA) if name == "rl" else make(spec["policy"], spec["params"])
    first, second = DriftEnv(c, 0.1, START, START + PERIOD), DriftEnv(c, 0.1, START + PERIOD, START + 2 * PERIOD)
    rollout(first, policy, spec.get("pace", False)); rollout(second, policy, spec.get("pace", False), carry=first)

    ctl = controller(spec, days, probe_rows=probe_rows); accs = []
    for s in range(START, START + N):
        accs.append(np.mean(ctl.batch(X[s])["predictions"] == y[s])); answer(ctl, y)
    np.testing.assert_allclose(accs, first.accs + second.accs, atol=1e-6)
    assert ctl.total_labels == first.spent + second.spent
    assert ctl.total_retrains + ctl.total_probes == sum(a > 0 for a in first.actions + second.actions) > 0


def test_late_labels_keep_the_old_model_serving(days):
    X, y = days; ctl = controller(SPECS["confidence"] | dict(params=dict(theta=-1, W=30, gap=1)), days)
    s = START
    while ctl.request is None:
        ctl.batch(X[s]); s += 1
    rid, spent = ctl.request["id"], ctl.spent
    for _ in range(5):                                              # labels take five more days
        out = ctl.batch(X[s]); s += 1
        assert out["model_version"] == 1 and out["request"]["id"] == rid and ctl.spent == spent
    answer(ctl, y)
    assert ctl.batch(X[s])["model_version"] == 2


def test_wrong_labels_are_refused_and_change_nothing(days):
    X, y = days; ctl = controller(dict(policy="periodic", params=dict(k=1, W=1)), days)
    ctl.batch(X[START]); rid = ctl.request["id"]
    with pytest.raises(KeyError): ctl.labels(rid + 1, [])
    with pytest.raises(ValueError): ctl.labels(rid, [y[START][:5]])
    assert ctl.request["id"] == rid and ctl.model_version == 1


def test_bad_batches_are_refused(days):
    X, _ = days; ctl = controller(SPECS["periodic"], days)
    with pytest.raises(ValueError): ctl.batch(X[START][:10])
    bad = X[START].copy(); bad[0, 0] = np.nan
    with pytest.raises(ValueError): ctl.batch(bad)
    assert ctl.s == START - 1


def test_a_restart_changes_nothing(days):
    X, y = days; a = controller(SPECS["periodic"], days)
    for s in range(START, START + 15): a.batch(X[s]); answer(a, y)
    b = pickle.loads(pickle.dumps(a))
    for s in range(START + 15, START + 35):
        assert a.batch(X[s]) == b.batch(X[s]); answer(a, y); answer(b, y)


def test_the_cheating_rule_cannot_be_deployed(days):
    with pytest.raises(ValueError): controller(dict(policy="hindsight", params=dict(tau=.7, W=1)), days)
