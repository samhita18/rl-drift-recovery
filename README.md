# RL for budget-aware model recovery under data drift

[![tests](https://github.com/samhita18/rl-drift-recovery/actions/workflows/tests.yml/badge.svg)](https://github.com/samhita18/rl-drift-recovery/actions/workflows/tests.yml)

A model deployed on live data goes stale as the data drifts, and fixing it needs labels, which cost money.
**With a fixed label budget, when should you spend labels, and on what, to keep the model accurate?**

This project has two halves:

1. **Experiment.** A reinforcement-learning agent (PPO) makes that call one batch at a time on two real drifting
   streams, against the rules engineers actually use, all tuned on the same data with the same budget.
2. **Deployment.** The winning policy runs as a live service that serves predictions, asks for the labels it wants,
   retrains itself, and is tracked and monitored. A promotion gate decides what may be deployed.

**The result: RL did not earn deployment.** It ties tuned rules on one stream and loses on the other, so the gate
deploys a simple probe-and-retrain rule instead.

| At every batch the policy can | Cost |
|---|---|
| wait | free |
| probe: buy a few labels to check accuracy | 8 labels (Elec2) / 20 (Covertype) |
| retrain on the last 1, 3, 7, 14 or 30 batches | the labels of those batches not already bought |

It sees only label-free signals (model confidence, feature drift), what it paid to measure, and its budget.
The true accuracy, which is the reward, is never shown to it.

## The experiment

Accuracy of the deployed model on the held-out last 40% of each stream, averaged over every 120-batch period.
RL is the mean of 5 seeds. Full tables, ablations and spending habits: [results/summary.md](results/summary.md).

| Method | Elec2, 5% labels | 10% | 20% | Covertype, 5% labels | 10% | 20% |
|---|---|---|---|---|---|---|
| Never retrain | 67.0% | 67.0% | 67.0% | 57.0% | 57.0% | 57.0% |
| Periodic retrain | 69.1% | 68.9% | 70.1% | **68.6%** | **75.7%** | **81.8%** |
| Confidence-drop detector | 68.6% | 69.0% | 69.2% | 66.9% | 71.4% | 80.0% |
| Feature-drift detector | 69.0% | 69.3% | 69.6% | 66.4% | 74.2% | 78.8% |
| Probe-and-retrain | 69.1% | 69.3% | **71.3%** | 65.8% | 73.5% | 81.5% |
| RL agent (PPO) | 69.1% | **69.5%** | **71.3%** | 63.7% | 68.5% | 69.2% |
| Residual RL (starts as the periodic rule) | 69.1% | 68.7% | 70.1% | 62.5% | 73.5% | 80.6% |

![Elec2](results/elec2_accuracy_vs_budget.png) ![Covertype](results/covertype_accuracy_vs_budget.png)

- **Elec2 (gradual drift): a tie.** The agent learned a fixed schedule, not a reaction to drift: spend the budget at
  the start of the period, then stop. Taking away its drift signals or its probe changes nothing.
- **Covertype (abrupt drift): tuned rules win.** Plain RL is 2 to 12 points behind the rule a practitioner would pick.
  Starting it from the tuned rule closes most of the gap but does not beat it.
- **Planning matters, a little:** an agent that only looks one batch ahead loses 1.2 points on Elec2.
- **There is little room to win.** Even a trigger that sees the true accuracy for free is at most about a point better
  than the best honest rule.

### How sure is this?

The test periods above overlap, so the data holds far fewer independent periods than it seems (about 3 on Elec2, 2 on
Covertype). `scripts/continuous.py` therefore compares methods batch by batch over periods that do not overlap, with
a bootstrap that resamples blocks of 20 consecutive batches. The rule is the one with the best *training* score:

| Stream | Budget | Compared with | RL minus rule | 95% interval | Seeds ahead |
|---|---|---|---|---|---|
| Elec2 | 5% | Periodic retrain | +0.0 pts | +0.0 to +0.0 | 0/5 |
| Elec2 | 10% | Periodic retrain | +3.1 pts | +0.5 to +5.6 | 5/5 |
| Elec2 | 20% | Periodic retrain | +3.8 pts | -0.1 to +8.5 | 5/5 |
| Covertype | 5% | Probe-and-retrain | -2.1 pts | -6.3 to +2.4 | 0/5 |
| Covertype | 10% | Feature-drift detector | -2.9 pts | -8.2 to +2.5 | 0/5 |
| Covertype | 20% | Probe-and-retrain | -14.0 pts | -19.4 to -8.1 | 0/5 |

On Elec2 at 10% the interval happens to exclude zero, but it is one way of cutting the stream into periods: averaged over
all starting days, the lead shrinks to 0.5 points. That is a tie, not a win.

**A reality check.** Repeating the previous row's true label scores **85.9%** on Elec2 and **96.2%** on Covertype, far
above every method here, because neighbouring rows are alike in both streams. It needs every true label, immediately,
for free, which is exactly what this setting rules out. But if you had them, you would not need any of this.

## The deployment

```
batch of features ──► service ──► predictions
                        │  policy: wait / probe / retrain ──► "label these rows, please"
  labels, when ready ──►│  retrains the model, saves its state
                        └─► /metrics ──► Prometheus (alerts) ──► Grafana dashboard
```

- **What runs is what was tested.** The service uses the same decision code as the experiments. A test plays real days
  through both and checks that accuracy, labels bought and actions are identical for six policies, RL included.
- **Labels can be late.** The old model keeps serving, nothing is paid twice, and an alert fires after 5 batches.
- **Restarts are safe.** State is saved after every change. Bad batches and wrong labels are refused without side effects.

### What happened when it ran without a break

In the experiments every period starts with a fully labelled history. A real deployment only owns labels it bought.
Running the held-out stream front to back that way changes the picture:

- **Rules that retrain on 30 batches lock themselves out:** after two weeks of waiting they need more labels than the
  whole budget holds, so they never retrain again. Tuning on short, clean periods hides this.
- **A single run can be luck.** Which 8 rows a probe buys moves the 5% result on Elec2 between 60% and 72%, so probing rules are
  scored over 20 different draws.

### The promotion gate

Start from "do nothing". A challenger is deployed only if the whole 95% interval of its advantage is above zero,
against the current champion and against doing nothing, and every seed or draw is ahead. Points of accuracy, with 95% intervals:

| Stream | Budget | Tuned rule vs nothing | RL vs nothing | RL vs tuned rule | Deployed |
|---|---|---|---|---|---|
| Elec2 | 5% | -1.2 (-7.4 to +4.9) | -0.6 (-2.1 to +0.9) | +0.6 (-4.6 to +5.9) | nothing |
| Elec2 | 10% | -2.2 (-4.5 to +0.2) | +1.3 (-1.3 to +3.9) | +3.4 (+0.4 to +6.4) | nothing |
| Elec2 | 20% | +4.9 (+1.5 to +8.7) | +3.4 (-1.7 to +8.3) | -1.5 (-5.1 to +1.6) | **the rule** |
| Covertype | 5% | +4.3 (-0.2 to +8.7) | +3.7 (-0.8 to +8.3) | -0.6 (-3.5 to +2.0) | nothing |
| Covertype | 10% | +10.8 (+3.3 to +17.9) | +9.8 (+4.5 to +14.9) | -1.1 (-6.8 to +5.3) | **the rule** |
| Covertype | 20% | +21.2 (+17.2 to +25.1) | +8.6 (+1.0 to +16.6) | -12.5 (-17.8 to -6.8) | **the rule** |

The service runs the Elec2 rule for a 20% budget ([deploy/champion.json](deploy/champion.json)): check 8 labels every 3 days,
and retrain on the last 7 days when fewer than 80% are right.

The RL agent is never deployed. Its one lead over the tuned rule (Elec2 at 10%) comes from 3 of 5 seeds, against a rule that
did worse than doing nothing. The residual agent comes closest
(+2.7 points on Covertype at 10%, interval -0.4 to +6.0) and is also held back.

## Run it

**The service, with monitoring** (needs Docker):
```bash
docker compose up -d --build
pip install -r requirements-serve.txt requests
python scripts/replay.py --pause 0.3        # plays 378 real held-out days into it
```
Service: http://localhost:8000/docs · Prometheus: http://localhost:9090/alerts · Dashboard: http://localhost:3000/d/drift-recovery

Without Docker: `uvicorn driftrl.service:app`, then the same replay.

**The experiments:**
```bash
pip install -r requirements.txt
python -m pytest -q                         # on real Elec2 days
python -m driftrl.precompute elec2          # ~3 min: trains all 4,570 (day, window) models; covertype takes ~20 min on 2 cores
python scripts/verify.py elec2              # reruns every saved agent and baseline: must match results/
python scripts/continuous.py elec2          # non-overlapping comparison and the unbroken deployment
python scripts/promote.py                   # the gate -> deploy/champion.json
python -m driftrl.tracking                  # all 75 agents and 36 baselines into MLflow
mlflow ui --backend-store-uri sqlite:///mlflow.db
streamlit run app/app.py                    # replay any held-out period, method by method
```
Train from scratch with `python scripts/run_all.py --data elec2` (resumable), or one agent with
`python -m driftrl.ppo --data elec2 --budget 0.1 --out runs/new --track`.

![Demo](results/demo.png)

## Layout

| | |
|---|---|
| `driftrl/env.py`, `baselines.py`, `ppo.py` | the decision problem, five rules plus a cheating reference, PPO with budget masking |
| `driftrl/precompute.py` | trains every (time, window) model once, so an episode is a table look-up |
| `driftrl/live.py`, `service.py` | the same decisions on a live stream, and the HTTP service |
| `driftrl/continuous.py`, `gate.py`, `tracking.py` | unbroken runs with honest intervals, promotion gate, MLflow |
| `monitoring/`, `docker-compose.yml` | Prometheus, five alert rules with tests, Grafana dashboard |
| `runs/`, `results/` | all 75 trained agents and every result behind the tables |

CI runs the tests and alert-rule tests, then starts the whole stack, feeds it 60 real days, restarts it and checks that
nothing was lost and that Prometheus and Grafana see it.

## Limits

- Two streams, one model type (gradient boosting). Training streams are short (318 to 536 batches), so a learned policy
  has little to learn from.
- The RL agent was trained on separate 120-batch periods, not on the unbroken deployment it is gated on.
- The gate reads the held-out stream. That is fine for choosing what to deploy, but the champion's own accuracy there is
  no longer an untouched estimate.
- One service process, one stream, no authentication: it listens on this machine only.

## Data

Elec2 (45,312 half-hourly electricity-market records, Harries 1999; 1 batch = 1 day) and Covertype (581,012 forest
cells, Blackard & Dean, UCI; 1 batch = 1,000 records) are downloaded from Hugging Face mirrors and read in their
original order. Policies are tuned on the first 60% and tested on the last 40%.
