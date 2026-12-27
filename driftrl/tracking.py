"""MLflow experiment tracking: parameters, learning curve, test scores and the trained policy of every run."""
import glob, json, os
import mlflow

mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///mlflow.db"))


def _start(kind, name):
    mlflow.set_experiment("drift-recovery")
    old = mlflow.search_runs(filter_string=f"tags.source = '{name}' and tags.kind = '{kind}'", max_results=1)
    return None if len(old) else mlflow.start_run(run_name=name, tags=dict(kind=kind, source=name))


def log_run(folder):
    """one PPO run folder (result.json + policy.pt); already logged runs are skipped"""
    r = json.load(open(os.path.join(folder, "result.json"))); a = r["args"]
    run = _start("ppo", os.path.basename(os.path.normpath(folder)))
    if run is None: return False
    with run:
        mlflow.set_tags(dict(data=a["data"], budget=a["budget"], agent="residual" if a.get("residual") else "ppo"))
        mlflow.log_params({k: v for k, v in a.items() if k != "out"})
        for row in r["log"]:
            if row["it"] % 100 == 0 and row["train_ep_acc"] is not None:
                mlflow.log_metrics(dict(train_accuracy=row["train_ep_acc"], entropy=row["ent"]), step=row["it"])
        mlflow.log_metrics({f"test_{k}": r["test"][k] for k in ("acc", "retrains", "probes", "labels_used")})
        mlflow.log_artifacts(folder)
    return True


def log_baselines(path):
    data, b = os.path.basename(path)[len("baselines_"):-len(".json")].rsplit("_b", 1); n = 0
    for name, r in json.load(open(path)).items():
        run = _start("baseline", f"{data}_{name}_b{b}")
        if run is None: continue
        with run:
            mlflow.set_tags(dict(data=data, budget=b, agent=name))
            mlflow.log_params(dict(r["params"], pace=r["pace"], budget=b))
            mlflow.log_metrics(dict(train_accuracy=r["train"], **{f"test_{k}": r["test"][k] for k in ("acc", "retrains", "probes", "labels_used")}))
        n += 1
    return n


def log_gate(data, budget, champion, decisions):
    mlflow.set_experiment("promotion-gate")
    with mlflow.start_run(run_name=f"{data}_b{budget}", tags=dict(data=data, budget=budget, champion=champion)):
        for d in decisions:
            mlflow.log_metrics({f"{d['challenger']}_vs_{d['against']}_{k}": d[k] for k in ("diff", "lo", "hi")})
        mlflow.log_dict(decisions, "decisions.json"); mlflow.log_artifact("deploy/champion.json")


if __name__ == "__main__":
    n = sum(log_run(os.path.dirname(f)) for f in sorted(glob.glob("runs/*/result.json")))
    m = sum(log_baselines(f) for f in sorted(glob.glob("results/baselines_*.json")))
    print(f"logged {n} PPO runs and {m} baselines; open them with: mlflow ui --backend-store-uri sqlite:///mlflow.db")
