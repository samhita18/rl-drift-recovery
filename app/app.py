"""Interactive demo: replay a real held-out period of the stream and watch how the RL agent and the baselines
spend the same label budget.        streamlit run app/app.py   (from the repository root)"""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import pandas as pd, streamlit as st

from driftrl.env import Cache, DriftEnv, PROBE
from driftrl.ppo import load_policy, split
from driftrl import baselines as B

st.set_page_config(page_title="RL model recovery under drift", layout="wide")
st.title("Keeping a deployed model accurate under drift, on a label budget")
st.caption("Each step is one real batch of the stream (one day for Elec2). Accuracy is measured on the true labels, "
           "which the methods never see unless they pay for them.")

data = st.sidebar.selectbox("Stream", [d for d in ("elec2", "covertype") if os.path.exists(f"cache/{d}.npz")])
budget = st.sidebar.select_slider("Label budget", options=[0.05, 0.1, 0.2], value=0.1, format_func=lambda b: f"{int(b*100)}%")
c = Cache(data); tr, te = split(c)
start = st.sidebar.slider("Start of the 120-batch held-out period", te[0], te[1] - 120, te[0], step=10)
seed = st.sidebar.selectbox("RL seed", [0, 1, 2, 3, 4])

res_f = f"results/baselines_{data}_b{budget}.json"
if not os.path.exists(res_f):
    st.error("Run scripts/run_all.py first."); st.stop()
base = json.load(open(res_f))
pol_f = f"runs/{data}_b{budget}_s{seed}/policy.pt"


def trace(policy_fn, pace=False):
    e = DriftEnv(c, budget, start, start + 120); B.rollout(e, policy_fn, pace)
    return e


methods = {"RL agent": (load_policy(pol_f, c.nA), False)} if os.path.exists(pol_f) else {}
NAMES = {"periodic": "Periodic", "feat_drift": "Feature-drift detector", "probe": "Probe-and-retrain", "never": "Never retrain"}
for n, label in NAMES.items():
    methods[label] = (B.make(n, base[n]["params"]), base[n]["pace"])
traces = {n: trace(f, p) for n, (f, p) in methods.items()}

cols = st.columns(len(traces))
for col, (n, e) in zip(cols, traces.items()):
    s = e.summary()
    col.metric(n, f"{s['acc']:.1%}"); col.caption(f"{s['retrains']} retrains, {s['probes']} probes")
df = pd.DataFrame({n: pd.Series(e.accs).rolling(7, min_periods=1).mean() for n, e in traces.items()})
st.subheader("Accuracy over the period (7-batch rolling mean)")
st.line_chart(df)
st.subheader("When each method acted")
rows = []
for n, e in traces.items():
    for t, a in enumerate(e.actions):
        if a == PROBE: rows.append(dict(method=n, step=t, action="probe"))
        elif a >= 2: rows.append(dict(method=n, step=t, action=f"retrain on last {c.windows[a-2]}"))
st.dataframe(pd.DataFrame(rows), width='stretch', height=250)
