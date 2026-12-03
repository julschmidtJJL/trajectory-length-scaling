"""The note's two figures.

    python -m scripts.figures

Figure 0 (note/fig_trajectories.*): the CT-RNN and LTC curves of draw 1 at k = 100 under both scalings, each
projected onto its own first two principal components. It re-simulates that one draw exactly as
``length_ratio width`` does and stops unless length and radius match results/width/rows.csv (tolerances as in
``length_ratio --check``).
Draw 1 was fixed in advance, not picked for looks.

Figure 1 (note/fig_ratio.*): LTC / CT-RNN length and radius ratios against k, from results/width/summary.csv,
with the heuristic prediction from results/prediction/prediction.csv. Runs no simulation.
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import trajlen  # noqa: E402,F401  (pins BLAS to one thread before numpy loads)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from trajlen.cells import apply_init, build_weights  # noqa: E402
from trajlen.integrate import run_model, window  # noqa: E402
from trajlen.measures import measures, pca  # noqa: E402

OUT = ROOT / "note"
SEED, K = 1, 100
PERIODS, DROP = 5, 2
INITS = {"code": ("o", "(C) scaling of the released implementation", r"(C) per-entry s.d. $\sigma=2$"),
         "paper": ("s", "(P) scaling stated in the paper", r"(P) per-entry variance $\sigma_w^2/k$")}
MODELS = ("ctrnn", "ltc")
STYLE = {"font.size": 9, "font.family": "serif", "mathtext.fontset": "cm", "axes.linewidth": 0.6,
         "xtick.major.width": 0.6, "ytick.major.width": 0.6, "pdf.fonttype": 42}


def figure0() -> None:
    rows = pd.read_csv(ROOT / "results" / "width" / "rows.csv")
    rows = rows[(rows.seed == SEED) & (rows.k == K)].set_index(["init", "model"])
    sims = {}
    for init in INITS:
        w = apply_init(build_weights(SEED, K, 2), init, K)
        sims[init] = {}
        for model in MODELS:
            tj = run_model(model, w, periods=PERIODS)
            assert tj.success and tj.finite, (init, model, tj.message)
            win = window(tj.y, DROP)
            m = measures(win)
            for col in ("raw_2pc", "rms_radius"):
                old = float(rows.loc[(init, model), col])
                tol = 0.1 if (init, model) == ("code", "ltc") else 1e-4   # see length_ratio.check_passes
                if abs(m[col] - old) > tol * abs(old):
                    raise SystemExit(f"draw {SEED}, {init}, {model}, {col}: {m[col]} vs committed {old}")
            sims[init][model] = {"proj": pca(win, 2)[0], "meas": m}
    print(f"Figure 0: draw {SEED} matches results/width/rows.csv")

    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.75))
    for ax, (init, (_, label, _)) in zip(axes, INITS.items()):
        s = sims[init]
        ax.plot(*s["ctrnn"]["proj"].T, color="0.55", lw=1.6, solid_capstyle="round", zorder=2)
        ax.plot(*s["ltc"]["proj"].T, color="black", lw=0.9, zorder=3)
        ax.set_aspect("equal", adjustable="box")
        lim = 1.12 * max(np.abs(s[mo]["proj"]).max() for mo in MODELS)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.axhline(0, color="0.85", lw=0.5, zorder=0)
        ax.axvline(0, color="0.85", lw=0.5, zorder=0)
        r = s["ltc"]["meas"]["raw_2pc"] / s["ctrnn"]["meas"]["raw_2pc"]
        ax.set_title(f"{label}\nlength ratio LTC / CT-RNN = {r:.3g}", fontsize=9)
        top = {mo: s[mo]["proj"][:, 1].max() for mo in MODELS}
        ax.annotate("CT-RNN", xy=(0, top["ctrnn"]), xytext=(0, 4), textcoords="offset points",
                    ha="center", va="bottom", fontsize=8, color="0.35")
        ax.annotate("LTC", xy=(0, top["ltc"]), xytext=(0, -4), textcoords="offset points",
                    ha="center", va="top", fontsize=8)
        ax.set_xlabel("first principal component")
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    axes[0].set_ylabel("second principal component")
    fig.tight_layout(pad=0.4, w_pad=1.5)
    fig.savefig(OUT / "fig_trajectories.pdf")
    fig.savefig(OUT / "fig_trajectories.png", dpi=200)
    plt.close(fig)


def figure1() -> None:
    obs = pd.read_csv(ROOT / "results" / "width" / "summary.csv")
    pred = pd.read_csv(ROOT / "results" / "prediction" / "prediction.csv")
    assert (obs.n_draws == 20).all(), "expected 20 draws per cell"
    measures_ = {"raw_2pc": ("black", 0.97), "rms_radius": ("white", 1.03)}
    fig, ax = plt.subplots(figsize=(3.6, 2.05))
    ax.axhline(1.0, color="0.6", lw=0.6, ls=":", zorder=0)
    for init, (marker, _, _) in INITS.items():
        pr = pred[pred.init == init].sort_values("k")
        ax.plot(pr.k, pr.R_pred_ltc_ctrnn, color="black", lw=1.0, ls="--", zorder=1)
        for meas, (fill, shift) in measures_.items():
            o = obs[(obs.init == init) & (obs.measure == meas)].sort_values("k")
            y = o.gm.to_numpy()
            err = np.vstack([y - o.ci_lo.to_numpy(), o.ci_hi.to_numpy() - y])
            ax.errorbar(o.k.to_numpy() * shift, y, yerr=err, fmt=marker, ms=4.5, mfc=fill, mec="black", mew=0.8,
                        ecolor="black", elinewidth=0.7, capsize=1.8, zorder=3)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ks = sorted(obs.k.unique())
    ax.set_xticks(ks)
    ax.set_xticklabels([str(k) for k in ks])
    ax.minorticks_off()
    yt = [0.5, 1, 2, 5, 10, 20]
    ax.set_yticks(yt)
    ax.set_yticklabels([f"{v:g}" for v in yt])
    ax.set_xlim(8, 240)
    ax.set_ylim(0.5, 30)
    ax.set_xlabel(r"dimension $k$")
    ax.set_ylabel("LTC / CT-RNN ratio")
    ax.text(45, 3.6, INITS["code"][2], fontsize=8, ha="left", va="center")
    ax.text(11, 1.12, INITS["paper"][2], fontsize=8, ha="left", va="bottom")
    handles = [
        plt.Line2D([], [], ls="none", marker="o", mfc="black", mec="black", ms=4.5,
                   label=r"length ratio $L_{\rm LTC}/L_{\rm CT}$"),
        plt.Line2D([], [], ls="none", marker="o", mfc="white", mec="black", ms=4.5,
                   label=r"radius ratio $\rho_{\rm LTC}/\rho_{\rm CT}$"),
        plt.Line2D([], [], color="black", lw=1.0, ls="--", label=r"prediction for $\rho$ ratio"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=7, handlelength=1.6)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout(pad=0.3)
    fig.savefig(OUT / "fig_ratio.pdf")
    fig.savefig(OUT / "fig_ratio.png", dpi=200)
    plt.close(fig)
    print("Figure 1 written")


def main() -> None:
    plt.rcParams.update(STYLE)
    OUT.mkdir(exist_ok=True)
    figure0()
    figure1()


if __name__ == "__main__":
    main()
