"""Real data streams, kept in their original time order.

Elec2      : 45,312 half-hourly records of the New South Wales electricity market (1996-1998).
             Task: will the price go up vs the last 24h average? One batch = one day (48 records).
Covertype  : 581,012 forest cells (US Forest Service), 54 features, 7 cover types; a standard drift
             benchmark when read in file order. One batch = 1,000 records.
"""
import os, urllib.request
import numpy as np
import pandas as pd

DATA = os.path.join(os.path.dirname(__file__), "..", "data")
WINDOWS = [1, 3, 7, 14, 30]          # retraining window sizes the agent can choose (in batches)
URLS = {
    "elec2": "https://huggingface.co/datasets/mstz/electricity/resolve/main/electricity/train.csv",
    "covertype": "https://huggingface.co/datasets/mstz/covertype/resolve/main/covtype.data",
}


def _get(name):
    os.makedirs(DATA, exist_ok=True)
    path = os.path.join(DATA, os.path.basename(URLS[name]))
    if not os.path.exists(path):
        print("downloading", name); urllib.request.urlretrieve(URLS[name], path)
    return path


def load_stream(name):
    if name == "elec2":
        d = pd.read_csv(_get(name))
        X = d[["day", "period", "nswprice", "nswdemand", "vicprice", "vicdemand", "transfer"]].values.astype(np.float32)
        y = d["is_up"].values.astype(np.int64)
        B, eval_rows, probe = 48, 48, 8
    elif name == "covertype":
        d = pd.read_csv(_get(name), header=None, skiprows=1)   # original UCI rows; the header line is malformed
        X = d.iloc[:, :-1].values.astype(np.float32); y = d.iloc[:, -1].values.astype(np.int64)
        B, eval_rows, probe = 1000, 200, 20
    else:
        raise ValueError(name)
    T = len(y) // B
    return dict(X=X[:T * B], y=y[:T * B], batch=B, T=T, eval_rows=eval_rows, probe=probe)
