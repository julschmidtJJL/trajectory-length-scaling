"""Standalone re-implementation of main.m (raminmh/liquid_time_constant_networks, trajectory_length_analysis/),
written without trajlen/, to compare with the lengths printed in Hasani et al. (2021), Fig. 2. One period of
u(t) = (sin t, cos t), RK45 at the released code's tolerances (rtol 1e-2, atol 1e-4), as in main.m.

    python scripts/fig2_reimpl.py K SIGMA ACT GRID NSEEDS [RTOL]

act:  'identity' = what Htanh.m returns for a vector in MATLAB (`if` on a vector is true only if ALL elements
      satisfy it), 'clip' = true hard tanh, 'tanh', 'relu'.
grid: 'adaptive' = solver steps with 4 interpolated points per step (ode45 Refine = 4, MATLAB's default),
      'uniform'  = 100 points per period.
"""
import sys, numpy as np
from scipy.integrate import solve_ivp

def acts(name):
    return {"identity": lambda x: x, "clip": lambda x: np.clip(x, -1, 1), "tanh": np.tanh,
            "relu": lambda x: np.maximum(x, 0)}[name]

def draw(seed, k, s, sb=1.0):
    r = np.random.default_rng(seed)
    return dict(W=r.normal(0, s, (2, k)), b=r.normal(0, sb, k), E=r.normal(0, s, (k, k)).sum(0),
                tau=np.abs(r.normal(0, sb, k)), Wr=r.normal(0, s, (k, k)), br=r.normal(0, sb, k),
                Er=r.normal(0, s, (k, k)).sum(0))

def pc2_len(Y):
    Yc = Y - Y.mean(0)
    U, S, Vt = np.linalg.svd(Yc, full_matrices=False)
    P = Yc @ Vt[:2].T
    return float(np.sqrt((np.diff(P, axis=0) ** 2).sum(1)).sum())

def run(seed, k, s, act, grid, rtol=1e-2, atol=1e-4, steps=100):
    w = draw(seed, k, s); f = acts(act)
    gt = np.linspace(0, 2 * np.pi, steps); inp = np.vstack([np.sin(gt), np.cos(gt)])
    g = lambda t: np.array([np.interp(t, gt, inp[0]), np.interp(t, gt, inp[1])])
    fin = lambda t: f(w["W"].T @ g(t) + w["b"])
    frec = lambda y: f(w["Wr"].T @ y + w["br"])
    rhs = {"node": lambda t, y: fin(t),
           "ctrnn": lambda t, y: -y / w["tau"] + fin(t),
           "ltc": lambda t, y: -y * (1 / w["tau"] + abs(fin(t)) + abs(frec(y))) + w["E"] * fin(t) + w["Er"] * frec(y)}
    out = {}
    for name, fn in rhs.items():
        sol = solve_ivp(fn, (0, 2 * np.pi), np.zeros(k), method="RK45", rtol=rtol, atol=atol,
                        dense_output=(grid == "adaptive"), t_eval=(gt if grid == "uniform" else None))
        if sol.status != 0:
            out[name] = (np.nan, 0); continue
        if grid == "adaptive":
            ts = [sol.t[0]]
            for a, b in zip(sol.t[:-1], sol.t[1:]):
                ts.extend(a + (b - a) * np.array([.25, .5, .75, 1.0]))
            Y = sol.sol(np.array(ts)).T
        else:
            Y = sol.y.T
        out[name] = (pc2_len(Y), len(sol.t) - 1)
    return out

if __name__ == "__main__":
    k = int(sys.argv[1]); s = float(sys.argv[2]); act = sys.argv[3]; grid = sys.argv[4]
    seeds = range(1, int(sys.argv[5]) + 1)
    rtol = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-2
    res = [run(sd, k, s, act, grid, rtol=rtol, atol=rtol * 1e-2) for sd in seeds]
    line = f"k={k} s={s} act={act:8s} grid={grid:8s} rtol={rtol:g}: "
    for m in ("node", "ctrnn", "ltc"):
        v = np.array([r[m][0] for r in res]); n = np.array([r[m][1] for r in res])
        line += f"{m} med={np.nanmedian(v):10.1f} [{np.nanmin(v):.0f},{np.nanmax(v):.0f}] steps/sample={np.median(n)/100:.2f} | "
    r_ = np.array([r['ltc'][0] / r['ctrnn'][0] for r in res])
    print(line + f"LTC/CT med={np.nanmedian(r_):.1f}", flush=True)
