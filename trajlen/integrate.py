"""Time grid, circle input and integration.

Grid spacing dt = 2*pi / 99 (100 samples per period, as in the released code's ``linspace(0, 2*pi, 100)``).
P periods: t_i = i*dt for i = 0..99*P, T = 99*P + 1. The input u(t) = (sin t, cos t) is linearly interpolated
on that array, and the solver reports on the same array. Every system starts at y(0) = 0.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.integrate import solve_ivp

from .cells import make_rhs

SAMPLES_PER_PERIOD = 100


def time_grid(periods: int = 1, samples_per_period: int = SAMPLES_PER_PERIOD) -> np.ndarray:
    if periods < 1 or samples_per_period < 2:
        raise ValueError("need periods >= 1 and samples_per_period >= 2")
    n = (samples_per_period - 1) * periods
    return np.linspace(0.0, 2.0 * np.pi * periods, n + 1)


def circle_input(grid: np.ndarray) -> np.ndarray:
    """[sin t; cos t] on ``grid``, shape (2, T)."""
    return np.vstack([np.sin(grid), np.cos(grid)])


def interp_input(grid: np.ndarray, inputs: np.ndarray) -> Callable[[float], np.ndarray]:
    def x_of_t(t):
        return np.array([np.interp(t, grid, inputs[i]) for i in range(inputs.shape[0])])
    return x_of_t


@dataclass
class Trajectory:
    t: np.ndarray       # (T,)
    y: np.ndarray       # (T, k), NaN-padded if the solver stopped early
    success: bool
    message: str
    finite: bool = field(init=False)

    def __post_init__(self):
        self.finite = bool(np.all(np.isfinite(self.y)))


def integrate(rhs: Callable, y0: np.ndarray, grid: np.ndarray, rtol: float = 1e-6,
              atol: float = 1e-8) -> Trajectory:
    """Adaptive Runge-Kutta (4,5) (scipy RK45), reported on ``grid``."""
    with np.errstate(all="ignore"):
        sol = solve_ivp(rhs, (grid[0], grid[-1]), y0, method="RK45", rtol=rtol, atol=atol, t_eval=grid)
    k, T = y0.shape[0], grid.shape[0]
    y = np.full((k, T), np.nan)
    ys = np.asarray(sol.y, dtype=float)
    if ys.ndim == 2 and ys.shape[0] == k:
        y[:, : ys.shape[1]] = ys[:, :T]
    return Trajectory(t=grid, y=y.T, success=bool(sol.success) and ys.shape[1] == T, message=str(sol.message))


def run_model(model: str, w, periods: int = 1, activation: str = "hard_tanh", rtol: float = 1e-6,
              atol: float = 1e-8) -> Trajectory:
    grid = time_grid(periods)
    x_of_t = interp_input(grid, circle_input(grid))
    rhs = make_rhs(model, w, x_of_t, activation=activation)
    return integrate(rhs, np.zeros(w.tau.shape[0]), grid, rtol=rtol, atol=atol)


def window(y: np.ndarray, drop_periods: int, samples_per_period: int = SAMPLES_PER_PERIOD) -> np.ndarray:
    """Measurement window: from the start of period drop_periods + 1 to the end."""
    return y[drop_periods * (samples_per_period - 1):]
