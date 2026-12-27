"""HTTP service around the live controller.       uvicorn driftrl.service:app

POST /start     30+ labelled batches of history -> trains the first model
POST /batches   one batch of features -> predictions, and a label request when the policy wants labels
POST /labels    the requested labels -> probe result or a retrained model
GET  /status /health /metrics

One process, one stream. State is saved after every change, so a restart continues where it stopped.
"""
import json, os, pickle, threading, time
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily
from pydantic import BaseModel

from .live import LiveController

GAUGES = dict(model_version="Version of the deployed model", model_age="Batches since the deployed model was trained",
              confidence="Mean top-class probability on the last batch", drift="Feature shift vs the training window (std units, capped at 5)",
              measured_accuracy="Accuracy on the last labels that were paid for", budget_left="Labels left in this period",
              budget_total="Labels available per period", waiting_for_labels="1 while a label request is open",
              request_age="Batches served since the open label request was made")
COUNTERS = dict(labels_bought="Labels paid for", retrains="Models retrained", probes="Accuracy probes")


class Start(BaseModel):
    features: list[list[list[float]]]
    labels: list[list[int]]


class Batch(BaseModel):
    features: list[list[float]]


class Labels(BaseModel):
    request_id: int
    labels: list[list[int]]


def create_app(champion="deploy/champion.json", state_dir="state"):
    spec, path = json.loads(Path(champion).read_text()), Path(state_dir) / "controller.pkl"
    app = FastAPI(title="Drift recovery on a label budget"); lock = threading.Lock()
    app.state.ctl = pickle.loads(path.read_bytes()) if path.exists() else None      # only ever a file this service wrote
    registry = CollectorRegistry()
    seconds = Histogram("drift_batch_seconds", "Time to serve one batch and decide", registry=registry)
    fit_seconds = Histogram("drift_retrain_seconds", "Time to retrain", registry=registry)

    class Collect:
        def collect(self):
            if app.state.ctl is None: return
            st = app.state.ctl.status()
            yield CounterMetricFamily("drift_batches", "Batches served", value=st["batch"] - app.state.ctl.first + 1)
            for k, h in COUNTERS.items(): yield CounterMetricFamily(f"drift_{k}", h, value=st[k])
            for k, h in GAUGES.items():
                if st[k] is not None: yield GaugeMetricFamily(f"drift_{k}", h, value=float(st[k]))
    registry.register(Collect())

    def save():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp"); tmp.write_bytes(pickle.dumps(app.state.ctl)); tmp.replace(path)

    def ctl():
        if app.state.ctl is None: raise HTTPException(409, "send the labelled history to /start first")
        return app.state.ctl

    @app.post("/start")
    def start(b: Start, restart: bool = False):
        with lock:
            if app.state.ctl is not None and not restart:
                raise HTTPException(409, "already running; use /start?restart=true to throw the current state away")
            try:
                app.state.ctl = LiveController(spec, b.features, b.labels, probe_n=spec["probe_n"])
            except ValueError as e:
                raise HTTPException(422, str(e))
            save(); return app.state.ctl.status()

    @app.post("/batches")
    def batch(b: Batch):
        with lock:
            t0 = time.time()
            try:
                out = ctl().batch(b.features)
            except ValueError as e:
                raise HTTPException(422, str(e))
            save(); seconds.observe(time.time() - t0); return out

    @app.post("/labels")
    def labels(b: Labels):
        with lock:
            c = ctl(); before = c.total_retrains
            try:
                out = c.labels(b.request_id, b.labels)
            except KeyError as e:
                raise HTTPException(409, e.args[0])
            except ValueError as e:
                raise HTTPException(422, str(e))
            save()
            if c.total_retrains > before: fit_seconds.observe(c.last_fit_s)
            return out

    @app.get("/status")
    def status():
        with lock: return ctl().status()

    @app.get("/health")
    def health(): return dict(ok=True, started=app.state.ctl is not None, policy=spec["policy"])

    @app.get("/metrics")
    def metrics():
        with lock: return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
    return app


def __getattr__(name):                 # `uvicorn driftrl.service:app` builds the app; importing this module does not
    if name == "app":
        return create_app(os.environ.get("CHAMPION", "deploy/champion.json"), os.environ.get("STATE_DIR", "state"))
    raise AttributeError(name)
