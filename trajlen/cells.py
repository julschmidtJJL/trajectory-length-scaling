"""The three systems and their random coefficients.

A port of the trajectory-length code released with Hasani et al., "Liquid time-constant networks" (AAAI 2021):
raminmh/liquid_time_constant_networks, folder trajectory_length_analysis/ (Apache-2.0), files ltc_def.m,
ctrnn_def.m and node_def.m. The port went through julschmidtJJL/lnn-vs-classical-forecasting
(src/analysis/hasani_trajectory.py); ``build_weights`` draws the same numbers in the same order as that file.

    node    dy/dt = f(W_in.x + b_in)
    ctrnn   dy/dt = -y/tau + f(W_in.x + b_in)
    ltc     dy/dt = -y*(1/tau + |f_in| + |f_rec|) + c_in*f_in + c_rec*f_rec,
            f_in = f(W_in.x + b_in), f_rec = f(W_rec.y + b_rec)

f is the hard tanh, a true clip to [-1, 1]. (The released Htanh.m does not clip a vector; see README.)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np

MODELS = ("node", "ctrnn", "ltc")
INITS = ("code", "paper")


def hard_tanh(x: np.ndarray) -> np.ndarray:
    return np.clip(x, -1.0, 1.0)


ACTIVATIONS: Dict[str, Callable[[np.ndarray], np.ndarray]] = {"hard_tanh": hard_tanh}


@dataclass
class Weights:
    W_in: np.ndarray   # (m, k)
    b_in: np.ndarray   # (k,)
    W_rec: np.ndarray  # (k, k)
    b_rec: np.ndarray  # (k,)
    c_in: np.ndarray   # (k,) column sums of E_in
    c_rec: np.ndarray  # (k,) column sums of E_rec
    tau: np.ndarray    # (k,)


def build_weights(seed: int, k: int, m: int = 2, sigma: float = 2.0, sigma_b: float = 1.0) -> Weights:
    """The released code's init: every weight N(0, sigma^2) per entry. Do not change the order of draws
    (tests/test_cells.py checks the bytes)."""
    rng = np.random.default_rng(seed)
    E_in = rng.normal(0.0, sigma, (k, k))
    E_rec = rng.normal(0.0, sigma, (k, k))
    return Weights(
        W_in=rng.normal(0.0, sigma, (m, k)),
        b_in=rng.normal(0.0, sigma_b, k),
        W_rec=rng.normal(0.0, sigma, (k, k)),
        b_rec=rng.normal(0.0, sigma_b, k),
        c_in=E_in.sum(axis=0),
        c_rec=E_rec.sum(axis=0),
        tau=np.abs(rng.normal(0.0, sigma_b, k)),
    )


def apply_init(w: Weights, init: str, k: int, sigma: float = 2.0, sigma_w2: float = 2.0) -> Weights:
    """Rescale ``build_weights``' draws, so both scalings use the same random numbers.

    code    unchanged: per-entry standard deviation sigma (the released implementation)
    paper   W_in, W_rec, E_in, E_rec (so c_in, c_rec) times s = sqrt(sigma_w2 / k) / sigma: per-entry variance
            sigma_w2 / k (the paper's Section 5.1)
    Biases and tau are unchanged.
    """
    if init == "code":
        return w
    if init != "paper":
        raise ValueError(f"unknown init {init!r}")
    s = np.sqrt(sigma_w2 / k) / sigma
    return Weights(W_in=w.W_in * s, b_in=w.b_in, W_rec=w.W_rec * s, b_rec=w.b_rec,
                   c_in=w.c_in * s, c_rec=w.c_rec * s, tau=w.tau)


def make_rhs(model: str, w: Weights, x_of_t: Callable[[float], np.ndarray],
             activation: str = "hard_tanh") -> Callable[[float, np.ndarray], np.ndarray]:
    """Right-hand side f(t, y) of ``model``."""
    f = ACTIVATIONS[activation]

    def f_in(t):
        return f(w.W_in.T @ x_of_t(t) + w.b_in)

    def f_rec(y):
        return f(w.W_rec.T @ y + w.b_rec)

    if model == "node":
        return lambda t, y: f_in(t)
    if model == "ctrnn":
        return lambda t, y: -y / w.tau + f_in(t)
    if model == "ltc":
        def ltc(t, y):
            fi, fr = f_in(t), f_rec(y)
            return -y * (1.0 / w.tau + np.abs(fi) + np.abs(fr)) + w.c_in * fi + w.c_rec * fr
        return ltc
    raise ValueError(f"unknown model {model!r}")
