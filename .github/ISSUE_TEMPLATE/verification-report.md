---
name: Verification report
about: You re-ran the study (by hand or with the agent quick start). Post what you got, whether it agrees or not.
title: "Verification report: <OS> / <CPU>"
---

**Setup:** OS, CPU, Python version, by hand or which agent (Claude Code / Codex / Cursor)

**Tests:** passed / failed (paste the last line)

**Headline (`settled --check`):** agrees / differs (paste the output)

| Claim | Source file | Your value | Agrees |
|---|---|---|---|
| 12.9× (code scaling) | `results/settled/summary.csv` | | |
| 0.80× (paper scaling) | `results/settled/summary.csv` | | |
| 0.78 predicted | `results/prediction/prediction.csv` | | |
| `Htanh.m` does not clip a vector | `matlab/htanh_check.m` | | |

**Anything that did not match, or that you could not check:**
