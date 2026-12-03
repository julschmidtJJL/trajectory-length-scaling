"""LTC / CT-RNN length and radius ratios on identical draws, under the code's and the paper's weight scaling.

    python -m scripts.length_ratio settled      k = 100, 23 periods, first 20 dropped   (the headline, ~3 min)
    python -m scripts.length_ratio width        k = 10 ... 200, 5 periods, first 2 dropped  (Figure 1, ~15 min)

Options: --seeds N (draws 1..N, default 20), --workers W (default 4), --out DIR (default results/<experiment>),
--check (run into a temporary folder and compare with the committed results/<experiment>/rows.csv instead of
overwriting it; exits non-zero on a mismatch, tolerances in check_passes).

Per experiment writes rows.csv (one row per init x k x model x draw) and summary.csv (per init x k: geometric
mean over draws of the per-draw ratio LTC / CT-RNN for length and radius, 95% bootstrap interval over draws,
10,000 resamples, plus min and max). ``width`` also writes slopes.csv: least-squares slope of the mean log
radius ratio on log k, with a 95% bootstrap interval over draws.

Fixed protocol: hard tanh (true clip), y(0) = 0, RK45 with rtol 1e-6 and atol 1e-8, 100 samples per period of
u(t) = (sin t, cos t), sigma = 2, sigma_b = 1, sigma_w^2 = 2.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import trajlen  # noqa: E402,F401  (pins BLAS to one thread before numpy loads)

import numpy as np
import pandas as pd

from trajlen import cells  # noqa: E402
from trajlen.integrate import run_model, window  # noqa: E402
from trajlen.measures import DegenerateTrajectoryError, measures  # noqa: E402

SIGMA, SIGMA_B, SIGMA_W2 = 2.0, 1.0, 2.0
MODELS = ("ctrnn", "ltc")
EXPERIMENTS = {
    "settled": {"ks": [100], "periods": 23, "drop": 20},
    "width": {"ks": [10, 25, 50, 100, 150, 200], "periods": 5, "drop": 2},
}
N_BOOT = 10_000
RTOL_CHECK = 1e-4          # rows other than LTC under the code's scaling
RTOL_SENSITIVE = 0.1       # LTC under the code's scaling, per draw (see check_passes)
GM_TOL = 0.01              # geometric means in summary.csv


def run_draw(args):
    init, k, seed, periods, drop = args
    w = cells.apply_init(cells.build_weights(seed, k, 2, sigma=SIGMA, sigma_b=SIGMA_B), init, k, SIGMA,
                         sigma_w2=SIGMA_W2)
    rows = []
    for model in MODELS:
        tj = run_model(model, w, periods=periods)
        row = {"init": init, "k": k, "model": model, "seed": seed, "periods": periods, "drop_periods": drop}
        if not tj.success:
            row["status"] = "solver_failed"
        elif not tj.finite:
            row["status"] = "non_finite"
        else:
            try:
                row.update(measures(window(tj.y, drop)))
                row["status"] = "ok"
            except DegenerateTrajectoryError:
                row["status"] = "degenerate"
        rows.append(row)
    return rows


def simulate(exp: str, n_seeds: int, workers: int) -> pd.DataFrame:
    e = EXPERIMENTS[exp]
    tasks = [(init, k, s, e["periods"], e["drop"]) for init in cells.INITS for k in e["ks"]
            for s in range(1, n_seeds + 1)]
    if workers == 1:
        out = [r for t in tasks for r in run_draw(t)]
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            out = [r for rs in ex.map(run_draw, tasks) for r in rs]
    return pd.DataFrame(out)


def per_draw_ratios(rows: pd.DataFrame, measure: str) -> pd.DataFrame:
    """(init, k, seed) -> LTC / CT-RNN for draws where both are ok."""
    ok = rows[rows.status == "ok"]
    piv = ok.pivot_table(index=["init", "k", "seed"], columns="model", values=measure).dropna()
    return (piv["ltc"] / piv["ctrnn"]).rename("ratio").reset_index()


def geomean_ci(r: np.ndarray, seed: int = 12345):
    lr = np.log(r)
    idx = np.random.default_rng(seed).integers(0, r.size, size=(N_BOOT, r.size))
    lo, hi = np.quantile(np.exp(lr[idx].mean(axis=1)), [0.025, 0.975])
    return float(np.exp(lr.mean())), float(lo), float(hi)


def summary(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for measure in ("raw_2pc", "rms_radius"):
        rat = per_draw_ratios(rows, measure)
        for (init, k), g in rat.groupby(["init", "k"]):
            g = g.sort_values("seed")
            gm, lo, hi = geomean_ci(g.ratio.to_numpy())
            out.append({"init": init, "k": k, "measure": measure, "n_draws": len(g), "gm": gm, "ci_lo": lo,
                        "ci_hi": hi, "min": g.ratio.min(), "max": g.ratio.max()})
    return pd.DataFrame(out).sort_values(["measure", "init", "k"])


def slopes(rows: pd.DataFrame) -> pd.DataFrame:
    out = []
    for measure in ("rms_radius", "raw_2pc"):
        rat = per_draw_ratios(rows, measure)
        for init, g in rat.groupby("init"):
            piv = g.pivot(index="seed", columns="k", values="ratio").dropna()
            ks = sorted(piv.columns)
            lr = np.log(piv[ks].to_numpy())
            xc = np.log(np.asarray(ks, float))
            xc = xc - xc.mean()

            def slope(m):
                y = m.mean(axis=0)
                return float((xc * (y - y.mean())).sum() / (xc ** 2).sum())

            idx = np.random.default_rng(4242).integers(0, lr.shape[0], size=(N_BOOT, lr.shape[0]))
            lo, hi = np.quantile([slope(lr[i]) for i in idx], [0.025, 0.975])
            out.append({"init": init, "measure": measure, "n_draws": lr.shape[0], "slope": slope(lr),
                        "ci_lo": float(lo), "ci_hi": float(hi)})
    return pd.DataFrame(out)


def compare(new: pd.DataFrame, committed: Path) -> pd.DataFrame:
    """Largest relative difference from the committed rows, per (init, model)."""
    old = pd.read_csv(committed)
    key = ["init", "k", "model", "seed"]
    m = new.merge(old, on=key, suffixes=("", "_old"))
    if len(m) != len(new):
        raise SystemExit(f"{len(new) - len(m)} new rows have no committed counterpart")
    rel = pd.concat([(m[c] - m[f"{c}_old"]).abs() / m[f"{c}_old"].abs() for c in ("raw_2pc", "rms_radius")], axis=1)
    m["rel"] = rel.max(axis=1)
    return m.groupby(["init", "model"])["rel"].max().rename("max_rel_diff").reset_index()


def check_passes(diffs: pd.DataFrame) -> bool:
    """LTC under the code's scaling amplifies rounding (98% of its coordinates switch the sign of their feedback
    within the window), so a different CPU, BLAS build or even memory layout moves single draws by up to a few
    percent; every other system agrees to about the solver tolerance. Hence two tolerances."""
    tol = np.where((diffs.init == "code") & (diffs.model == "ltc"), RTOL_SENSITIVE, RTOL_CHECK)
    return bool((diffs.max_rel_diff <= tol).all())


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("experiment", choices=sorted(EXPERIMENTS))
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args(argv)
    committed = ROOT / "results" / a.experiment / "rows.csv"
    out = Path(a.out) if a.out else (Path(tempfile.mkdtemp()) if a.check else ROOT / "results" / a.experiment)
    out.mkdir(parents=True, exist_ok=True)

    rows = simulate(a.experiment, a.seeds, a.workers)
    rows.to_csv(out / "rows.csv", index=False)
    summ = summary(rows)
    summ.to_csv(out / "summary.csv", index=False)
    if a.experiment == "width" and rows.k.nunique() > 1:
        slopes(rows).to_csv(out / "slopes.csv", index=False)
    pd.set_option("display.width", 200)
    print(f"wrote {out}")
    print(summ.round(4).to_string(index=False))
    n_bad = int((rows.status != "ok").sum())
    print(f"rows not ok: {n_bad}")
    if a.check:
        diffs = compare(rows, committed)
        print(f"largest relative difference per draw from {committed.relative_to(ROOT)}:")
        print(diffs.to_string(index=False))
        old = pd.read_csv(committed.parent / "summary.csv")
        g = summ.merge(old, on=["init", "k", "measure"], suffixes=("", "_old"))
        gm_rel = float(((g.gm - g.gm_old).abs() / g.gm_old).max()) if len(g) else float("nan")
        print(f"largest relative difference of a geometric mean: {gm_rel:.1e}")
        ok = check_passes(diffs) and (a.seeds != 20 or gm_rel <= GM_TOL)
        if not ok:
            raise SystemExit("check failed")
        print("check passed")

if __name__ == "__main__":
    main()
