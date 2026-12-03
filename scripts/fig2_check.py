"""The lengths printed in Hasani et al. (2021), Fig. 2, against 20 draws of the standalone re-implementation of
the released main.m (fig2_reimpl.py), with the activation the released code actually executes.

    python scripts/fig2_check.py [--seeds 20] [--workers 4]        (~15 min)

Writes results/fig2/fig2_check.csv: one row per panel x model with the median, min and max over the draws, the
printed value, whether it lies inside [min, max], and printed / median; on the LTC rows also the median over
draws of the per-draw ratio LTC / CT-RNN.
"""
from __future__ import annotations

import argparse
import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fig2_reimpl import run  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "fig2"
PAPER_S = float(np.sqrt(2 / 100))

# Printed values, read from arXiv 2006.04439v4, p. 5 (Fig. 2). In main.m the panel label "sigma_w^2 = s" is the
# variable `sigma`, used as the per-entry standard deviation. "identity" is what Htanh.m computes on a vector.
PANELS = [
    # id, figure panel, k, s, activation as executed, printed (node, ctrnn, ltc) or None
    ("2B_htanh_k100_s1", "Fig. 2B, Hard tanh, sigma_w^2 = 1", 100, 1.0, "identity", (76.8928, 28.807, 3052.0265)),
    ("2B_htanh_k100_s2", "Fig. 2B, Hard tanh, sigma_w^2 = 2", 100, 2.0, "identity", (105.3978, 84.3868, 16889.202)),
    ("2B_htanh_k100_s4", "Fig. 2B, Hard tanh, sigma_w^2 = 4", 100, 4.0, "identity", (227.3078, 208.133, 276980.4953)),
    ("2E_htanh_k100_s2", "Fig. 2E, Hard tanh, width 100", 100, 2.0, "identity", (104.5981, 87.9204, 18339.8985)),
    ("2E_htanh_k200_s2", "Fig. 2E, Hard tanh, width 200", 200, 2.0, "identity", (138.4056, 120.58, 53858.6441)),
    ("2C_relu_k100_s2", "Fig. 2C, ReLU, width 100", 100, 2.0, "relu", (81.0841, 39.9081, 266.2873)),
    ("2C_relu_k200_s2", "Fig. 2C, ReLU, width 200", 200, 2.0, "relu", (110.943, 54.5492, 527.0816)),
    ("2D_tanh_k100_s2_layer1", "Fig. 2D, tanh, layer 1", 100, 2.0, "tanh", (37.1075, 29.4344, 438.7242)),
    ("clip_k100_s2", "true clip, k = 100, sigma = 2 (not in the paper)", 100, 2.0, "clip", None),
    ("paper_identity_k100", "paper scaling, unclipped, k = 100 (not in the paper)", 100, PAPER_S, "identity", None),
    ("paper_clip_k100", "paper scaling, clipped, k = 100 (not in the paper)", 100, PAPER_S, "clip", None),
]
MODELS = ("node", "ctrnn", "ltc")
FIELDS = ["panel", "label", "k", "s", "activation", "model", "n_finite", "median", "min", "max",
          "solver_steps_per_input_sample", "printed", "printed_inside_range", "printed_over_median",
          "ltc_over_ctrnn_per_draw_median"]


def one_draw(args):
    seed, k, s, act = args
    r = run(seed, k, s, act, "adaptive")
    return seed, {m: r[m][0] for m in MODELS}, {m: r[m][1] for m in MODELS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=20)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for pid, label, k, s, act, printed in PANELS:
        with ProcessPoolExecutor(max_workers=a.workers) as ex:
            res = list(ex.map(one_draw, [(sd, k, s, act) for sd in range(1, a.seeds + 1)]))
        for i, m in enumerate(MODELS):
            v = np.array([r[1][m] for r in res], dtype=float)
            steps = np.array([r[2][m] for r in res], dtype=float)
            ok = v[np.isfinite(v)]
            row = {"panel": pid, "label": label, "k": k, "s": s, "activation": act, "model": m,
                   "n_finite": int(ok.size), "median": float(np.median(ok)), "min": float(ok.min()),
                   "max": float(ok.max()), "solver_steps_per_input_sample": float(np.median(steps) / 100),
                   "printed": printed[i] if printed else "", "printed_inside_range": "", "printed_over_median": "",
                   "ltc_over_ctrnn_per_draw_median": ""}
            if printed:
                row["printed_inside_range"] = bool(ok.min() <= printed[i] <= ok.max())
                row["printed_over_median"] = printed[i] / float(np.median(ok))
            if m == "ltc":
                ratio = np.array([r[1]["ltc"] / r[1]["ctrnn"] for r in res], dtype=float)
                row["ltc_over_ctrnn_per_draw_median"] = float(np.nanmedian(ratio))
            rows.append(row)
            print(f"{pid:24s} {m:5s} median {row['median']:12.1f} [{row['min']:.1f}, {row['max']:.1f}]"
                  f"  printed {row['printed']}", flush=True)
    with open(OUT / "fig2_check.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {OUT / 'fig2_check.csv'}")


if __name__ == "__main__":
    main()
