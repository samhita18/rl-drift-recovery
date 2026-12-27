"""The tests run on the first 330 days of the real Elec2 stream (downloaded once, ~1 minute to prepare)."""
import os
import numpy as np, pytest
from driftrl import env, precompute
from driftrl.data import load_stream

N = 330


@pytest.fixture(scope="session")
def stream():
    S = load_stream("elec2")
    return dict(S, X=S["X"][:N * S["batch"]], y=S["y"][:N * S["batch"]], T=N)


@pytest.fixture(scope="session")
def c(stream, tmp_path_factory):
    path = os.path.join(precompute.OUT, f"test_elec2_{N}.npz")
    if not os.path.exists(path):
        os.makedirs(precompute.OUT, exist_ok=True)
        np.savez_compressed(path, **precompute.compute(stream, "elec2 (test)"))
    return env.Cache(f"test_elec2_{N}")
