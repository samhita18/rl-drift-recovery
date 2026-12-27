import json
import numpy as np, pytest
from fastapi.testclient import TestClient
from driftrl.gate import decide
from driftrl.service import create_app

SPEC = dict(policy="probe", params=dict(k=2, tau=0.95, W=3), pace=False, budget=0.2, period=60, probe_n=8)


@pytest.fixture
def days(stream):
    B = stream["batch"]; return stream["X"].reshape(-1, B, 7), stream["y"].reshape(-1, B)


@pytest.fixture
def make_client(tmp_path):
    (tmp_path / "champion.json").write_text(json.dumps(SPEC))
    return lambda: TestClient(create_app(tmp_path / "champion.json", tmp_path / "state"))


def history(days, n=30):
    return dict(features=days[0][:n].tolist(), labels=days[1][:n].tolist())


def play(client, days, first, last):
    X, y = days
    for d in range(first, last):
        r = client.post("/batches", json=dict(features=X[d].tolist())).json()["request"]
        if r:
            lab = [(y[n["batch"]] if n["rows"] is None else y[n["batch"]][n["rows"]]).tolist() for n in r["need"]]
            assert client.post("/labels", json=dict(request_id=r["id"], labels=lab)).status_code == 200


def test_probes_retrains_and_reports_metrics(make_client, days):
    c = make_client()
    assert c.get("/health").json()["started"] is False
    assert c.post("/batches", json=dict(features=days[0][30].tolist())).status_code == 409
    assert c.post("/start", json=history(days)).status_code == 200
    play(c, days, 30, 50); s = c.get("/status").json()
    assert s["probes"] > 0 and s["retrains"] > 0 and s["model_version"] == 1 + s["retrains"]
    assert s["labels_bought"] == s["budget_total"] - s["budget_left"]
    m = c.get("/metrics").text
    assert "drift_batches_total 20.0" in m and f"drift_retrains_total {float(s['retrains'])}" in m and "drift_measured_accuracy" in m


def test_state_survives_a_restart(make_client, days):
    a = make_client(); a.post("/start", json=history(days)); play(a, days, 30, 45); before = a.get("/status").json()
    b = make_client()
    assert b.get("/status").json() == before
    assert b.post("/start", json=history(days)).status_code == 409          # never overwritten by accident


def test_bad_input_gets_a_clear_error(make_client, days):
    c = make_client()
    assert c.post("/start", json=history(days, 10)).status_code == 422
    c.post("/start", json=history(days))
    assert c.post("/batches", json=dict(features=[[1, 2]])).status_code == 422
    assert c.post("/labels", json=dict(request_id=99, labels=[])).status_code == 409


def test_the_gate_follows_the_committed_results():
    R = json.load(open("results/continuous_elec2.json"))["deployment"]
    assert {b: decide(r)[0] for b, r in R.items()} == {"0.05": "never", "0.1": "never", "0.2": "rule"}
    spec = json.load(open("deploy/champion.json"))
    assert spec["params"] == R["0.2"]["rule"]["params"] and spec["policy"] == R["0.2"]["rule"]["policy"]


def test_the_gate_needs_every_seed_and_the_whole_interval():
    good, bad = dict(diff=.05, lo=.01, hi=.09, seeds=5, ahead=5), dict(diff=0, lo=-.1, hi=.1, seeds=5, ahead=2)
    row = lambda x, rule=bad: dict(versus=dict(rl=x, res=bad), versus_never=dict(redone=rule, rl=x, res=bad))
    assert decide(row(good))[0] == "rl"
    assert decide(row(good | dict(ahead=4)))[0] == "never" and decide(row(good | dict(lo=-.001)))[0] == "never"
    assert decide(row(bad, rule=good))[0] == "rule"
