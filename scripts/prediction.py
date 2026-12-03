"""Heuristic prediction of the LTC / CT-RNN radius ratio R(k), and a check of its assumptions (note, Section 3).

    python -m scripts.prediction            prediction for k = 10 ... 200, both scalings (~10 min)
    python -m scripts.prediction check      the assumptions on simulated LTC solutions, k = 100, draws 1-5 (~1 min)

No network is simulated for the prediction and nothing is fitted. Each LTC coordinate is replaced by a scalar
equation with a frozen recurrent drive r = f(hbar):

    LTC   dy/dt = -y (1/tau + |f(u)| + |r|) + c_in f(u) + c_rec r

hbar is the time-mean recurrent pre-activation. Mean field (large k, the column W_rec[:, i] independent of the
states): hbar ~ N(0, sigma_b^2 + k s^2 q), q = E[ybar^2] (ybar = window mean of y), solved self-consistently by
iteration. Under the code's scaling k s^2 q >> 1, so |r| = 1 (saturation). Under the paper's, k s^2 = sigma_w^2 = 2
and hbar has spread of order one, so r takes values in (-1, 1).

By linearity in (c_in, c_rec): y = c_in phi + c_rec psi and E[Var y] = k s^2 (E Var phi + E Var psi). CT-RNN
is exact given its coefficients. Expectations are taken over 20,000 sampled coordinates; the window is the one
of ``length_ratio width`` (5 periods from y(0) = 0, the first 2 dropped).

Writes results/prediction/prediction.csv and predicted_slopes.csv, or results/prediction/assumption_check.csv.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import trajlen  # noqa: E402,F401  (pins BLAS to one thread before numpy loads)

import numpy as np
import pandas as pd

from trajlen import cells  # noqa: E402
from trajlen.integrate import run_model, time_grid, window  # noqa: E402

OUT = ROOT / "results" / "prediction"
PERIODS, DROP, S = 5, 2, 100
SIGMA, SIGMA_B, SIGMA_W2 = 2.0, 1.0, 2.0
KS = (10, 25, 50, 100, 150, 200)


def scale(init, k):
    """Per-entry standard deviation of W_in, W_rec and the E matrices."""
    if init == "code":
        return SIGMA
    if init == "paper":
        return np.sqrt(SIGMA_W2 / k)
    raise ValueError(init)


def simulate(win_std, r, n=20_000, sub=10, seed=2026):
    """RK4 (``sub`` steps per grid interval) for n coordinates of four scalar systems (phi, psi, CT-RNN,
    Neural-ODE). Returns the per-coordinate window variance and window mean, and the excluded fraction."""
    f = cells.hard_tanh
    rng = np.random.default_rng(seed)
    a, b = rng.normal(0, 1, n) * win_std, rng.normal(0, 1, n) * win_std
    beta, tau = rng.normal(0, SIGMA_B, n), np.abs(rng.normal(0, SIGMA_B, n))
    grid = time_grid(PERIODS, S)
    sg, cg = np.sin(grid), np.cos(grid)
    absr = np.abs(r)
    keep = tau >= (grid[1] - grid[0]) / sub / 2          # taus too small for explicit RK4 count as zero variance
    tau = np.where(keep, tau, 1.0)                       # harmless placeholder, zeroed below

    def rhs(t, Y):
        fu = f(a * np.interp(t, grid, sg) + b * np.interp(t, grid, cg) + beta)
        lam = 1 / tau + np.abs(fu) + absr
        return np.stack([-lam * Y[0] + fu, -lam * Y[1] + r, -Y[2] / tau + fu, fu + 0 * Y[3]])

    Y = np.zeros((4, n))
    start = DROP * (S - 1)
    traj = []
    for i in range(len(grid) - 1):
        if i >= start:
            traj.append(Y.copy())
        h = (grid[i + 1] - grid[i]) / sub
        t = grid[i]
        for _ in range(sub):
            k1 = rhs(t, Y); k2 = rhs(t + h / 2, Y + h / 2 * k1)
            k3 = rhs(t + h / 2, Y + h / 2 * k2); k4 = rhs(t + h, Y + h * k3)
            Y = Y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            t += h
    traj.append(Y.copy())
    Tr = np.array(traj)                                  # (298, 4, n)
    var, mean = Tr.var(axis=0), Tr.mean(axis=0)
    var[:, ~keep] = 0.0
    mean[:, ~keep] = 0.0
    return var, mean, float(1 - keep.mean())


def predict(init, k, n=20_000, sub=10, iters=30, tol=1e-4):
    se = scale(init, k)
    sc2 = k * se ** 2                                   # variance of c_in, c_rec
    z = np.random.default_rng(7).normal(0, 1, n)        # standard normal for hbar (mean field)
    f = cells.hard_tanh
    q, hist = 0.0, []
    n_it = n // 4                                       # fixed-point iteration on a quarter of the coordinates
    for _ in range(iters):
        r = f(np.sqrt(SIGMA_B ** 2 + k * se ** 2 * q) * z[:n_it])
        var, mean, excl = simulate(se, r, n=n_it, sub=sub)
        q_new = sc2 * float((mean[0] ** 2).mean() + (mean[1] ** 2).mean())
        hist.append(q_new)
        if abs(q_new - q) <= tol * max(q_new, 1e-12):
            q = q_new
            break
        q = q_new
    r = f(np.sqrt(SIGMA_B ** 2 + k * se ** 2 * q) * z)
    var, mean, excl = simulate(se, r, n=n, sub=sub)
    EV1, EV2, EVCT, EVND = (float(var[j].mean()) for j in range(4))
    ltc = sc2 * (EV1 + EV2)
    h_spread = np.sqrt(SIGMA_B ** 2 + k * se ** 2 * q)
    dh = np.sqrt(k * se ** 2 * ltc)   # size of the neglected temporal fluctuation of h
    return {"init": init, "k": k, "sd_weights": se, "var_c": sc2, "q": q, "meanfield_iters": len(hist),
            "hbar_sd": h_spread,
            "pred_frac_rec_saturated": float(np.mean(np.abs(h_spread * z) > 1)),
            "neglected_dh_sd": dh, "E_Vphi": EV1, "E_Vpsi": EV2, "E_VCT": EVCT,
            "excluded_tau_fraction": excl, "R_pred_ltc_ctrnn": float(np.sqrt(ltc / EVCT))}


def assumption_check(seeds=range(1, 6), k=100):
    """The assumption quantities on simulated LTC solutions (same window), after the fact."""
    rows = []
    for init in cells.INITS:
        for s in seeds:
            w = cells.apply_init(cells.build_weights(s, k, 2), init, k, SIGMA)
            Y = window(run_model("ltc", w, periods=PERIODS).y, DROP)
            h = Y @ w.W_rec + w.b_rec
            rows.append({"init": init, "seed": s, "frac_rec_saturated": float((np.abs(h) > 1).mean()),
                         "frac_neurons_sign_flip": float((np.sign(h) != np.sign(h[0])).any(axis=0).mean()),
                         "h_temporal_sd": float(h.std(axis=0).mean()), "hbar_spread": float(h.mean(axis=0).std())})
    df = pd.DataFrame(rows).groupby("init").mean(numeric_only=True).drop(columns="seed")
    df.to_csv(OUT / "assumption_check.csv")
    return df


def _predict_one(args):
    return predict(*args)


def main():
    from multiprocessing import Pool
    tasks = [(init, k) for init in cells.INITS for k in KS]
    with Pool(4) as pool:
        df = pd.DataFrame(pool.map(_predict_one, tasks))
    df.to_csv(OUT / "prediction.csv", index=False)
    sl = [{"init": init, "pred_slope_logR_logk": float(np.polyfit(np.log(g.k), np.log(g.R_pred_ltc_ctrnn), 1)[0])}
          for init, g in df.groupby("init")]
    pd.DataFrame(sl).to_csv(OUT / "predicted_slopes.csv", index=False)
    pd.set_option("display.width", 200)
    print(df[["init", "k", "R_pred_ltc_ctrnn", "hbar_sd", "neglected_dh_sd"]].round(4).to_string(index=False))
    print(pd.DataFrame(sl).round(4).to_string(index=False))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    if sys.argv[1:] == ["check"]:
        print(assumption_check().round(4))
    else:
        main()
