# What trajectory length measures in LTC networks at initialisation

Hasani et al. (2021) argue that liquid time-constant (LTC) networks are more expressive than continuous-time RNNs
(CT-RNNs) because, at random initialisation and driven by a circular input, LTC's latent trajectory is much
longer. This repository checks where that difference in length comes from.

## The finding

1. **LTC's lead in trajectory length comes from how the weights are scaled.** On the same 20 random draws at
   width k = 100, LTC's curve is **12.9×** as long as CT-RNN's under the per-entry weight scaling of the released
   code, and **0.80×** as long under the 1/k variance scaling stated in the paper.
2. **The reason is elementary:** LTC multiplies its drive by column sums of k random weights, which grow like √k
   under the code's scaling and stay of order one under the paper's. A heuristic calculation, with nothing
   fitted, predicts an LTC/CT-RNN radius ratio of **0.78** under the paper's scaling, against 0.80 observed.
3. **The released `Htanh.m` does not clip a vector.** MATLAB evaluates `if x>=1` on a whole vector as true only
   if every entry is, so the released code runs its "Hard tanh" networks with the identity. That is asked as a
   question upstream: [raminmh/liquid_time_constant_networks#21](https://github.com/raminmh/liquid_time_constant_networks/issues/21).

Point 3 does not drive points 1 and 2: this study uses a true clip throughout.

The note [`note/note.pdf`](note/note.pdf) (4 pages) gives the setting, the heuristic and the comparison.

## Numbers

All systems start at y(0) = 0 and are driven by u(t) = (sin t, cos t); hard tanh (a true clip); RK45 with
rtol 1e-6, atol 1e-8; 100 samples per period. Length L is the arc length of the state curve in its first two
principal components (the quantity in Hasani et al., Fig. 2); radius ρ is its RMS distance from the mean.
Ratios are LTC / CT-RNN per draw, summarised as the geometric mean over 20 draws.

| k = 100 | code's scaling (per-entry s.d. σ = 2) | paper's scaling (per-entry variance σ_w²/k, σ_w² = 2) |
|---|---|---|
| length ratio, 20-period transient | **12.9** (range 9.9–15.4) | **0.80** (range 0.60–1.18) |
| length ratio, 2-period transient | 12.9 [12.3, 13.5] | 0.80 [0.74, 0.87] |
| radius ratio, 2-period transient | 12.8 [12.2, 13.5] | 0.80 [0.74, 0.87] |
| heuristic prediction for the radius ratio | 9.5 | 0.78 |

Brackets: 95% bootstrap interval over draws. Sources: [`results/settled/summary.csv`](results/settled/summary.csv),
[`results/width/summary.csv`](results/width/summary.csv), [`results/prediction/prediction.csv`](results/prediction/prediction.csv).
The paper's scaling is the code's draw multiplied by √(σ_w²/k)/σ, so both columns use the same random numbers.

Across k = 10 … 200 (2-period transient), the slope of log radius ratio on log k is 0.57 [0.53, 0.60] under the
code's scaling (predicted 0.50) and 0.06 [0.02, 0.11] under the paper's (predicted 0.005). The prediction is
too low under the code's scaling, where one of its assumptions (a frozen recurrent drive) fails; the note says
which assumption holds where. The small positive slope under the paper's scaling is not explained.

### The released activation

`trajectory_length_analysis/Htanh.m` in the released code:

```matlab
function y =Htanh(x)
if x>=1
    y = 1;
elseif x<=-1
    y = -1;
else
    y = x;
end
```

In MATLAB Online, `Htanh([0.5; 2; -3])` returns `0.5 2 -3`, the input unchanged
([`matlab/htanh_check.m`](matlab/htanh_check.m)). ReLU, tanh and sigmoid are elementwise and not affected.

With the identity in place of the clip, a standalone re-implementation of the released `main.m`
([`scripts/fig2_reimpl.py`](scripts/fig2_reimpl.py)) reproduces the lengths printed in the paper's "Hard tanh"
panels, and a true clip does not (k = 100, σ = 2, medians over 20 draws, [`results/fig2/fig2_check.csv`](results/fig2/fig2_check.csv)):

| | Neural-ODE | CT-RNN | LTC | LTC / CT-RNN, per-draw median |
|---|---|---|---|---|
| printed in Hasani et al., Fig. 2B and 2E | 105.4, 104.6 | 84.4, 87.9 | 16,889, 18,340 | |
| released code run in MATLAB, 9 draws | 107 | 70 | 16,183 | 222 |
| re-implementation, identity (what `Htanh.m` computes) | 104 | 69 | 21,049 | 290 |
| re-implementation, true clip | 40 | 26 | 357 | 14 |

In all five "Hard tanh" panels the printed Neural-ODE and LTC lengths lie inside the range of the 20 unclipped
draws. The printed CT-RNN lengths do not in four of them: they lie above all nine MATLAB draws of the released
code too (62–75 at k = 100), so the figure was presumably made with a different version or setting. In the ReLU
and tanh panels, which `Htanh.m` does not affect, two printed values lie outside the range: ReLU, k = 100, LTC
(266.3 against [271.9, 482.4]) and tanh, CT-RNN (29.4 against [21.3, 26.8]). The MATLAB numbers are from one run of the unmodified released `main.m` with only
`k` changed to 100 ([`results/fig2/matlab_main_k100.csv`](results/fig2/matlab_main_k100.csv)).

## What this does not claim

- Nothing about whether LTC is more or less expressive than CT-RNN. It says what the length measures at
  initialisation (mostly the scale of the state), not what a good measure of expressivity would be.
- Nothing about the paper's other results, or about trained networks.
- The heuristic is a heuristic: its assumptions are checked after the fact on 5 draws, not proved.

## Check it yourself with an agent

Paste this into Claude Code. It works the same in Codex or Cursor.

```
Check the trajectory-length study for me. Clone
https://github.com/julschmidtJJL/trajectory-length-scaling, then read
skills/verify-study/SKILL.md in it and follow it step by step. Be sceptical:
re-run, compare every headline number with the file it comes from, and report
anything that does not match. Never overwrite results/, stay inside the
repository and do not change any global agent configuration.
```

The agent installs the dependencies into `.venv/`, runs the tests and the
headline re-run (about 5 minutes on a laptop), checks the 12.9×, 0.80× and 0.78
against the result files, checks the `Htanh.m` claim if MATLAB or Octave is
installed, and reports a table of claim, source, its value and whether they
agree. [`skills/verify-study/SKILL.md`](skills/verify-study/SKILL.md) is the
whole procedure, if you would rather do it by hand.

## Help me check it

I would like this checked by someone other than me. Three checks help most:

- **The headline on your machine.** Run the quick start above and post its table
  as an issue ("Verification report"), with your OS, CPU and Python version. A
  different CPU or BLAS build is exactly what the tolerances below are meant to
  cover, so reports from other hardware are the most useful.
- **`Htanh.m` on another MATLAB or Octave version.** Run
  [`matlab/htanh_check.m`](matlab/htanh_check.m) and post what it prints.
- **A flaw in the argument.** If the heuristic in [`note/note.pdf`](note/note.pdf)
  or a comparison in `scripts/` is wrong, an issue saying where is the best
  outcome this repository can have.

Reports that find nothing wrong count too: please post them.

## Reproduce

Python 3.11:

```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest                              # unit tests + draw 1 re-run against the committed rows, ~1 min
.venv/bin/python -m scripts.length_ratio settled --check  # the headline, all 20 draws, ~3 min on 4 cores
```

`--check` writes to a temporary folder and compares with the committed `rows.csv`; without it, the results are
overwritten in place. The other scripts:

| Command | Writes | Time |
|---|---|---|
| `python -m scripts.length_ratio width [--check]` | `results/width/` (k = 10 … 200, Figure 1) | ~15 min |
| `python -m scripts.prediction` | `results/prediction/prediction.csv`, `predicted_slopes.csv` | ~10 min |
| `python -m scripts.prediction check` | `results/prediction/assumption_check.csv` | ~1 min |
| `python scripts/fig2_check.py` | `results/fig2/fig2_check.csv` | ~15 min |
| `python -m scripts.figures` | `note/fig_*.pdf`, `note/fig_*.png` | ~10 s |
| `tectonic note/note.tex` | `note/note.pdf` | |

Times are for a 2020 laptop CPU.

**How exactly it reproduces.** All systems except one agree with the committed rows to about the solver
tolerance. LTC under the code's scaling amplifies rounding: 98% of its coordinates switch the sign of their
feedback within the window, so a different CPU, BLAS build or memory layout moves a single draw's length by up
to a few percent (6.4% at most between the machine that made these rows and another one, for the width sweep). The
geometric means move by less than 0.5%. `--check` therefore allows 10% per draw for that system, 1e-4 for the
others, and 1% for each geometric mean.

## Layout

```
trajlen/            the three systems (cells.py), integration (integrate.py), length and radius (measures.py)
scripts/            length_ratio.py, prediction.py, figures.py, fig2_reimpl.py + fig2_check.py (standalone)
results/            settled/, width/, prediction/, fig2/  (committed outputs of the scripts)
matlab/             htanh_check.m
note/               note.tex, note.pdf, figures
tests/              pytest
skills/verify-study/ the procedure the agent prompt above follows
```

## References

- R. Hasani, M. Lechner, A. Amini, D. Rus, R. Grosu. Liquid time-constant networks. AAAI 2021.
  [arXiv:2006.04439](https://arxiv.org/abs/2006.04439). Code: [raminmh/liquid_time_constant_networks](https://github.com/raminmh/liquid_time_constant_networks)
  (Apache-2.0); `trajlen/cells.py` ports its `ltc_def.m`, `ctrnn_def.m` and `node_def.m`.
- M. Raghu, B. Poole, J. Kleinberg, S. Ganguli, J. Sohl-Dickstein. On the expressive power of deep neural
  networks. ICML 2017. [arXiv:1606.05336](https://arxiv.org/abs/1606.05336).
- B. Hanin, R. Jeong, D. Rolnick. Deep ReLU networks preserve expected length.
  [arXiv:2102.10492](https://arxiv.org/abs/2102.10492).
