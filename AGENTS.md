# Agent quick start

A small numerical study: LTC vs CT-RNN trajectory length at random initialisation, under the released code's
weight scaling and the paper's. The finding and the numbers are in `README.md`; the argument is in
`note/note.tex`.

## Set up and check

To verify the study end to end, follow `skills/verify-study/SKILL.md`.


```bash
python3.11 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python -m pytest          # ~1 min; includes a re-run of draw 1 against the committed rows
```

## Map

- `trajlen/cells.py`: the three systems (Neural-ODE, CT-RNN, LTC) and the weight draws. `build_weights` must keep
  its order of draws: `tests/test_cells.py` checks the bytes against `tests/golden/weights_sha256.json`.
  `apply_init(..., "paper")` rescales the same draw, so the two scalings are always compared on identical draws.
- `trajlen/integrate.py`: grid (100 samples per period), circle input, RK45, measurement window.
- `trajlen/measures.py`: length and radius in the first two principal components.
- `scripts/length_ratio.py`: the experiments (`settled` = headline, `width` = k sweep). `--check` re-runs into a
  temp folder and compares with `results/<experiment>/rows.csv`.
- `scripts/prediction.py`: the heuristic prediction (no network simulated) and the after-the-fact assumption check.
- `scripts/fig2_reimpl.py`, `scripts/fig2_check.py`: standalone re-implementation of the released `main.m`; does not
  import `trajlen/` on purpose, so it is an independent check.
- `scripts/figures.py`: the note's figures; Figure 0 re-simulates draw 1 and stops if it differs from the rows.

## Rules for changes

- Every number in `README.md` and `note/note.tex` comes from a file in `results/`. If you change a number, change
  it from a re-run, not by hand, and say which file it comes from.
- Do not overwrite `results/` to "fix" a mismatch. Run with `--check` first and report the difference.
- The study uses a true clip as hard tanh. The released `Htanh.m` is the identity on vectors; keep the two apart
  (`fig2_reimpl.py` names the latter `identity`).
- Long runs (`width`, `prediction`, `fig2_check`) take 10–15 min each; run them in the background.
- Build the note with `tectonic note/note.tex` (or `pdflatex` twice in `note/`).
