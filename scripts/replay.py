"""Play the held-out Elec2 stream into a running service, one day at a time, delivering the labels it asks for.

    python scripts/replay.py --days 378 --url http://localhost:8000
"""
import argparse, sys, time
import requests
import numpy as np
sys.path.insert(0, ".")
from driftrl.data import load_stream

p = argparse.ArgumentParser()
p.add_argument("--url", default="http://localhost:8000"); p.add_argument("--days", type=int, default=378)
p.add_argument("--pause", type=float, default=0, help="seconds between days (e.g. 0.5, to watch the dashboard move)")
a = p.parse_args()


def post(path, body):
    r = requests.post(a.url + path, json=body, timeout=60)
    if not r.ok: sys.exit(f"{path}: {r.status_code} {r.text}")
    return r.json()


S = load_stream("elec2"); B = S["batch"]; X = S["X"].reshape(-1, B, S["X"].shape[1]); y = S["y"].reshape(-1, B)
cut = int(S["T"] * 0.6)                                       # the same split as the experiments
post("/start?restart=true", dict(features=X[cut - 30:cut].tolist(), labels=y[cut - 30:cut].tolist()))
accs = []
for i in range(min(a.days, S["T"] - cut)):
    out = post("/batches", dict(features=X[cut + i].tolist()))
    accs.append(np.mean(np.array(out["predictions"]) == y[cut + i]))
    r = out["request"]
    if r:
        day = lambda n: y[cut + n["batch"] - 30]
        got = post("/labels", dict(request_id=r["id"], labels=[(day(n) if n["rows"] is None else day(n)[n["rows"]]).tolist() for n in r["need"]]))
        if r["action"] != "probe":
            print(f"day {i + 1:>3}: {r['action']} for {r['cost']} labels -> model v{got['model_version']}")
    if a.pause: time.sleep(a.pause)
s = requests.get(a.url + "/status", timeout=10).json()
print(f"{len(accs)} days served, true accuracy {np.mean(accs):.1%}, {s['labels_bought']} labels bought "
      f"({s['labels_bought'] / (len(accs) * B):.1%}), {s['retrains']} retrains, {s['probes']} probes")
