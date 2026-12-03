import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from trajlen import cells
from trajlen.integrate import circle_input, integrate, interp_input, run_model, time_grid

# SHA-256 of the weight bytes for draws 1-20 at k = 100, sigma = 2, recorded from the earlier port
# (julschmidtJJL/lnn-vs-classical-forecasting): the draws, their order and their values are unchanged.
GOLDEN = json.loads((Path(__file__).parent / "golden" / "weights_sha256.json").read_text())
FIELDS = ("W_in", "b_in", "W_rec", "b_rec", "c_in", "c_rec", "tau")


def digest(w):
    h = hashlib.sha256()
    for f in FIELDS:
        h.update(getattr(w, f).tobytes())
    return h.hexdigest()


@pytest.mark.parametrize("key", sorted(GOLDEN))
def test_weights_bit_identical_to_golden(key):
    k, sigma, seed = (p.split("=")[1] for p in key.split(","))
    assert digest(cells.build_weights(int(seed), int(k), 2, sigma=float(sigma))) == GOLDEN[key]


def test_paper_scaling_is_the_same_draw_rescaled():
    k = 100
    w = cells.build_weights(4, k, 2)
    p = cells.apply_init(w, "paper", k)
    s = np.sqrt(2.0 / k) / 2.0
    for f in ("W_in", "W_rec", "c_in", "c_rec"):
        assert np.array_equal(getattr(p, f), getattr(w, f) * s)
    for f in ("b_in", "b_rec", "tau"):
        assert np.array_equal(getattr(p, f), getattr(w, f))
    assert cells.apply_init(w, "code", k) is w
    # column sums of k entries with per-entry variance 2/k have variance 2 = sigma_w^2
    big = cells.apply_init(cells.build_weights(9, 400, 2), "paper", 400)
    assert np.var(np.r_[big.c_in, big.c_rec]) == pytest.approx(2.0, rel=0.15)


@pytest.fixture
def setup():
    w = cells.build_weights(3, 20, 2)
    grid = time_grid(1)
    x = interp_input(grid, circle_input(grid))
    rng = np.random.default_rng(0)
    return w, x, rng.normal(size=20), rng.normal(size=20)


def test_node_ignores_state(setup):
    w, x, y, d = setup
    f = cells.make_rhs("node", w, x)
    assert np.array_equal(f(1.3, y + d), f(1.3, y))


def test_ctrnn_is_linear_decay_only(setup):
    w, x, y, d = setup
    f = cells.make_rhs("ctrnn", w, x)
    assert np.allclose(f(1.3, y + d) - f(1.3, y), -d / w.tau, rtol=1e-12, atol=1e-12)


def test_ltc_couples_through_W_rec(setup):
    w, x, y, _ = setup
    f = cells.make_rhs("ltc", w, x)
    w0 = cells.Weights(**{**w.__dict__, "W_rec": np.zeros_like(w.W_rec)})
    assert not np.allclose(cells.make_rhs("ltc", w0, x)(1.3, y), f(1.3, y))


def test_hard_tanh_clips():
    assert np.array_equal(cells.hard_tanh(np.array([0.5, 2.0, -3.0])), [0.5, 1.0, -1.0])


@pytest.mark.parametrize("P", [1, 3, 5])
def test_grid(P):
    grid = time_grid(P)
    assert grid.shape[0] == 99 * P + 1
    assert grid[-1] == pytest.approx(2 * np.pi * P)
    assert np.allclose(np.diff(grid), 2 * np.pi / 99)
    tj = run_model("ctrnn", cells.build_weights(1, 10, 2), periods=P)
    assert np.array_equal(tj.t, grid)


def test_nan_reported_as_non_finite():
    def rhs(t, y):
        return np.full_like(y, np.nan) if t > 1.0 else -y
    assert not integrate(rhs, np.ones(3), time_grid(1)).finite
