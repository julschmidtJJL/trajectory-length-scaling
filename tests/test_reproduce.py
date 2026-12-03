"""Re-run draw 1 of both experiments and compare with the committed rows (about 20 s)."""
from pathlib import Path

import pandas as pd
import pytest

from scripts import length_ratio

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("experiment", ["settled", "width"])
def test_draw_1_matches_committed_rows(experiment, monkeypatch):
    if experiment == "width":   # k = 100 only, to keep it short
        monkeypatch.setitem(length_ratio.EXPERIMENTS, "width", {**length_ratio.EXPERIMENTS["width"], "ks": [100]})
    rows = length_ratio.simulate(experiment, n_seeds=1, workers=1)
    assert (rows.status == "ok").all()
    diffs = length_ratio.compare(rows, ROOT / "results" / experiment / "rows.csv")
    assert length_ratio.check_passes(diffs), diffs


def test_headline_numbers_in_committed_summary():
    s = pd.read_csv(ROOT / "results" / "settled" / "summary.csv").set_index(["measure", "init"])
    assert round(s.loc[("raw_2pc", "code"), "gm"], 1) == 12.9
    assert round(s.loc[("raw_2pc", "paper"), "gm"], 2) == 0.80
    p = pd.read_csv(ROOT / "results" / "prediction" / "prediction.csv").set_index(["init", "k"])
    assert round(p.loc[("paper", 100), "R_pred_ltc_ctrnn"], 2) == 0.78
