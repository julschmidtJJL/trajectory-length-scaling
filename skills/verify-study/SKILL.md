---
name: verify-study
description: Check the trajectory-length study for yourself. Installs it, runs the tests and the headline re-run, checks the Htanh claim if MATLAB or Octave is available, and reports every headline number of the README next to the file it comes from and whether your re-run agrees.
---

# Verify the study

You are checking someone else's claims. Be a sceptical reader: re-run, compare,
and report what you saw, including anything that does not match.

## Ground rules

- Stay inside this repository. Do not change global configuration.
- Never overwrite `results/`. Every re-run uses `--check`, which writes to a
  temporary folder and compares with the committed rows.
- Report differences as they are. Do not edit a number in `README.md` or
  `note/note.tex` to make it match.

## Steps

1. **Install.** Python 3.11:
   `python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt`.
   If 3.11 is missing, say so and try the newest 3.x available; note the version.
2. **Tests** (~1 min): `.venv/bin/python -m pytest`. Report passed/failed.
   One test re-simulates draw 1 and compares it with the committed rows.
3. **Headline re-run** (~3 min on 4 cores):
   `.venv/bin/python -m scripts.length_ratio settled --check`.
   The README section "How exactly it reproduces" explains the tolerances:
   10% per draw for LTC under the code's scaling (it amplifies rounding), 1e-4
   for the other systems, 1% per geometric mean.
4. **Headline numbers against their files.** Open `results/settled/summary.csv`
   and `results/prediction/prediction.csv` and confirm the three numbers in
   "The finding": 12.9× (code scaling, `gm`), 0.80× (paper scaling, `gm`) and
   the predicted 0.78.
5. **The Htanh claim (optional).** Only if MATLAB or Octave is installed: clone
   `https://github.com/raminmh/liquid_time_constant_networks`, set the path in
   `matlab/htanh_check.m` to its `trajectory_length_analysis/` folder and run
   it. A true hard tanh prints `0.5 1 -1`; the identity prints `0.5 2 -3`.
   Without MATLAB/Octave, read the released `Htanh.m` and explain in one line
   what `if x>=1` does with a vector. Say which of the two you did.
6. **Longer runs, only if asked** (10–15 min each, run in the background):
   `width --check`, `scripts.prediction`, `scripts/fig2_check.py`. The README
   table "Reproduce" lists them.

## Report

A short table: claim · source file · your value · agrees (yes/no/not run).
Then the Python version, the CPU, the test result, and any mismatch with the
size of the difference. End with one sentence: what you could not check.

Format it so it can be pasted into a GitHub issue with the "Verification report"
template (`.github/ISSUE_TEMPLATE/verification-report.md`), and offer the user
to open one. Do not open an issue yourself unless the user asks.
