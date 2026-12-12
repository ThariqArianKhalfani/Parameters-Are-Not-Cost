# Reproducing the results

This file says what you can re-run, what you get, and what you cannot re-run. There are two settings, and the answer differs:

- **A clone from GitHub**: the code, per-run results and manuscripts, without the datasets, checkpoints, teacher weights and per-sample predictions.
- **The author's full local folder**: the same files plus that 4.0 GB local-only bundle (listed in `README.md` and `LOCAL_DATA_SHA256.txt`).

Both were checked on 2026-12-02 with `python code/verify_repo.py` (Windows, Python 3.11, NumPy 2.4.6, SciPy 1.17.1, Matplotlib 3.11.2). The six analysis scripts added in the major-revision stage were checked separately on 2026-12-12 (`python code/verify_repo.py analyze_confirm11.py analyze_pe200.py analyze_revision.py analyze_revision_interim.py analyze_rv4.py analyze_variance.py`): two (`analyze_confirm11.py`, `analyze_revision_interim.py`) reproduce every file they write exactly; the other four (`analyze_pe200.py`, `analyze_revision.py`, `analyze_rv4.py`, `analyze_variance.py`) import PyTorch through the shared helper modules and were not run by the checker. The counts above and in the README refer to the check of 2026-12-02.

## How the verification works

`code/verify_repo.py` copies the folder to a temporary location (leaving out `*.pt` files), runs every analysis script that does not need PyTorch, and compares each
file the script writes (`results/**/*.json`) with the shipped file, number by number (relative tolerance 1e-9). Your folder is never modified.

```bash
pip install -r requirements.txt
python code/verify_repo.py                 # all analyses, a few minutes
python code/verify_repo.py analisis_signifikan.py analyze_20.py   # chosen scripts only
```

Run an analysis script directly (`python code/analisis_signifikan.py`) and it overwrites the shipped file in `results/public/`; use `git checkout` to restore it.

## Summary

- A clone from GitHub: of 39 analysis scripts, 36 ran without PyTorch; **26 reproduced every file they write exactly**, 10 wrote files that differ from the shipped ones, 1 could not run and 2 need PyTorch.
- The full local folder: of 39 analysis scripts, 37 ran without PyTorch; **27 reproduced every file they write exactly**, 10 wrote files that differ from the shipped ones, 0 could not run and 2 need PyTorch.

## A clone from GitHub

### Reproduce exactly (26 scripts)

`analisis_signifikan.py`, `analisis_vitoria_extra.py`, `analyze_20.py`, `analyze_apt.py`, `analyze_axes.py`, `analyze_g1.py`, `analyze_g2.py`, `analyze_gap.py`, `analyze_optuna_pls.py`, `analyze_public.py`, `analyze_signifikansi_pls.py`, `analyze_small.py`, `analyze_xa.py`, `analyze_xd2.py`, `analyze_xe2.py`, `analyze_xh.py`, `analyze_xn.py`, `analyze_xo.py`, `analyze_xu.py`, `analyze_xw3.py`, `analyze_xw5.py`, `analyze_xw6.py`, `analyze_xxb.py`, `analyze_xy.py`, `analyze_xz.py`, `analyze_xz_pareto.py`

These include the 72 paired tests of the twenty-dataset benchmark (`analisis_signifikan.py`), the rule checks and predictions behind the twenty-dataset results
(`analyze_20.py`), the extra win counts (`analisis_vitoria_extra.py`) and the significance of PLS-Net v1 against each model on CIFAR-10 (`analyze_signifikansi_pls.py`).

### Run, but the output differs from the shipped file (10 scripts)

Each line gives the file and how many entries are new, removed or changed.

- `analyze_energy.py`: public/analysis_energy.json: +116 new, -0 removed, ~37 changed
- `analyze_infer_frontier.py`: public/analysis_infer_frontier.json: +8 new, -0 removed, ~38 changed
- `analyze_q1.py`: public/analysis_q1.json: +0 new, -0 removed, ~1 changed
- `analyze_train_speed.py`: public/analysis_train_speed.json: +3 new, -0 removed, ~12 changed
- `analyze_xi.py`: public/analysis_xi.json: +14 new, -0 removed, ~1 changed
- `analyze_xl.py`: public/analysis_xl.json: +1 new, -0 removed, ~0 changed
- `analyze_xm.py`: public/analysis_xm.json: +3 new, -0 removed, ~0 changed
- `analyze_xv.py`: public/analysis_xv.json: +0 new, -0 removed, ~1 changed
- `analyze_xx.py`: public/analysis_xx.json: +0 new, -0 removed, ~84 changed
- `analyze_xz_rtx.py`: public/analysis_xz_5060.json: +2 new, -0 removed, ~0 changed

**Why.** Most analysis scripts read *every* run file in `results/` at the moment they are run. The shipped JSON files were written when the analysis was
first made, and run files from later programmes were added afterwards (file dates in the original project show run files newer than these JSON files).
Re-running therefore adds entries or seeds that did not exist then (listed as "new") and can change a Pareto front or a mean that now includes more runs
("changed"). The manuscripts were prepared from the shipped files, not from a re-run. We compared one set of cited cells (the energy of ECN and ResNet-tiny on
CIFAR-10 in `analysis_energy.json`) and they are identical in the two versions; we did not compare every number cited in the manuscripts against a re-run, so treat
the shipped files as the reference and the re-run as an update that includes later runs.

### Cannot be re-run from a clone

- `analyze_xw.py`: RuntimeError: Dataset not found or corrupted. You can use download=True to download it

- `analyze_xw.py` and `analyze_xx.py` need the dataset files and the per-sample predictions (`DATA.md`; the local-only bundle). Without the predictions, `analyze_xx.py`
  writes `null` for balanced accuracy.
- Training and the latency and energy measurements need an NVIDIA GPU. The measured values are in `results/runs_*.jsonl`, `results/latency_*.json` and `logs/power_*.csv`.

## The full local folder

Result with the local-only bundle present: of 39 analysis scripts, 37 ran without PyTorch; **27 reproduced every file they write exactly**, 10 wrote files that differ from the shipped ones, 0 could not run and 2 need PyTorch.

With the bundle present, `analyze_xx.py` now reproduces exactly (it needs the per-sample predictions and test labels); `analyze_xw.py` now runs instead of failing for lack of the datasets, with output that differs from the shipped file for the reason given above (later run files). The scripts that still differ are listed here:

- `analyze_energy.py`: public/analysis_energy.json: +116 new, -0 removed, ~37 changed
- `analyze_infer_frontier.py`: public/analysis_infer_frontier.json: +8 new, -0 removed, ~38 changed
- `analyze_q1.py`: public/analysis_q1.json: +0 new, -0 removed, ~1 changed
- `analyze_train_speed.py`: public/analysis_train_speed.json: +3 new, -0 removed, ~12 changed
- `analyze_xi.py`: public/analysis_xi.json: +14 new, -0 removed, ~1 changed
- `analyze_xl.py`: public/analysis_xl.json: +1 new, -0 removed, ~0 changed
- `analyze_xm.py`: public/analysis_xm.json: +3 new, -0 removed, ~0 changed
- `analyze_xv.py`: public/analysis_xv.json: +0 new, -0 removed, ~1 changed
- `analyze_xw.py`: public/analysis_xw.json: +24 new, -0 removed, ~0 changed
- `analyze_xz_rtx.py`: public/analysis_xz_5060.json: +2 new, -0 removed, ~0 changed

## Scripts that need PyTorch

Importing them needs `torch` and `torchvision` (`requirements-train.txt`); `code/README.md` marks them in the column "PyTorch". They were not run by the verifier.

## Full verifier output

**A clone from GitHub**

| Script | Result | Files written | Differing from shipped | Note |
|---|---|---|---|---|
| `analisis_signifikan.py` | ran in 7s | 3 | 0 |  |
| `analisis_vitoria_extra.py` | ran in 3s | 3 | 0 |  |
| `analyze.py` | needs PyTorch (not run) | 0 | 0 |  |
| `analyze_20.py` | ran in 3s | 2 | 0 |  |
| `analyze_apt.py` | ran in 1s | 1 | 0 |  |
| `analyze_axes.py` | ran in 1s | 1 | 0 |  |
| `analyze_energy.py` | ran in 3s | 1 | 1 | public/analysis_energy.json: +116 new, -0 removed, ~37 changed |
| `analyze_g1.py` | ran in 2s | 1 | 0 |  |
| `analyze_g2.py` | ran in 2s | 1 | 0 |  |
| `analyze_gap.py` | ran in 3s | 1 | 0 |  |
| `analyze_infer_frontier.py` | ran in 1s | 1 | 1 | public/analysis_infer_frontier.json: +8 new, -0 removed, ~38 changed |
| `analyze_mechanism_fit.py` | needs PyTorch (not run) | 0 | 0 |  |
| `analyze_optuna_pls.py` | ran in 1s | 1 | 0 |  |
| `analyze_public.py` | ran in 5s | 1 | 0 |  |
| `analyze_q1.py` | ran in 1s | 1 | 1 | public/analysis_q1.json: +0 new, -0 removed, ~1 changed |
| `analyze_signifikansi_pls.py` | ran in 1s | 1 | 0 |  |
| `analyze_small.py` | ran in 2s | 1 | 0 |  |
| `analyze_train_speed.py` | ran in 2s | 1 | 1 | public/analysis_train_speed.json: +3 new, -0 removed, ~12 changed |
| `analyze_xa.py` | ran in 3s | 1 | 0 |  |
| `analyze_xd2.py` | ran in 3s | 1 | 0 |  |
| `analyze_xe2.py` | ran in 3s | 1 | 0 |  |
| `analyze_xh.py` | ran in 3s | 3 | 0 |  |
| `analyze_xi.py` | ran in 3s | 1 | 1 | public/analysis_xi.json: +14 new, -0 removed, ~1 changed |
| `analyze_xl.py` | ran in 3s | 2 | 1 | public/analysis_xl.json: +1 new, -0 removed, ~0 changed |
| `analyze_xm.py` | ran in 3s | 2 | 1 | public/analysis_xm.json: +3 new, -0 removed, ~0 changed |
| `analyze_xn.py` | ran in 1s | 1 | 0 |  |
| `analyze_xo.py` | ran in 3s | 1 | 0 |  |
| `analyze_xu.py` | ran in 3s | 1 | 0 |  |
| `analyze_xv.py` | ran in 3s | 1 | 1 | public/analysis_xv.json: +0 new, -0 removed, ~1 changed |
| `analyze_xw.py` | failed (exit 1) | 0 | 0 | RuntimeError: Dataset not found or corrupted. You can use download=True to download it |
| `analyze_xw3.py` | ran in 5s | 1 | 0 |  |
| `analyze_xw5.py` | ran in 7s | 1 | 0 |  |
| `analyze_xw6.py` | ran in 5s | 1 | 0 |  |
| `analyze_xx.py` | ran in 9s | 1 | 1 | public/analysis_xx.json: +0 new, -0 removed, ~84 changed |
| `analyze_xxb.py` | ran in 8s | 1 | 0 |  |
| `analyze_xy.py` | ran in 6s | 1 | 0 |  |
| `analyze_xz.py` | ran in 5s | 1 | 0 |  |
| `analyze_xz_pareto.py` | ran in 3s | 2 | 0 |  |
| `analyze_xz_rtx.py` | ran in 6s | 1 | 1 | public/analysis_xz_5060.json: +2 new, -0 removed, ~0 changed |

**The full local folder**

| Script | Result | Files written | Differing from shipped | Note |
|---|---|---|---|---|
| `analisis_signifikan.py` | ran in 6s | 3 | 0 |  |
| `analisis_vitoria_extra.py` | ran in 3s | 3 | 0 |  |
| `analyze.py` | needs PyTorch (not run) | 0 | 0 |  |
| `analyze_20.py` | ran in 3s | 2 | 0 |  |
| `analyze_apt.py` | ran in 1s | 1 | 0 |  |
| `analyze_axes.py` | ran in 1s | 1 | 0 |  |
| `analyze_energy.py` | ran in 4s | 1 | 1 | public/analysis_energy.json: +116 new, -0 removed, ~37 changed |
| `analyze_g1.py` | ran in 4s | 1 | 0 |  |
| `analyze_g2.py` | ran in 2s | 1 | 0 |  |
| `analyze_gap.py` | ran in 8s | 1 | 0 |  |
| `analyze_infer_frontier.py` | ran in 2s | 1 | 1 | public/analysis_infer_frontier.json: +8 new, -0 removed, ~38 changed |
| `analyze_mechanism_fit.py` | needs PyTorch (not run) | 0 | 0 |  |
| `analyze_optuna_pls.py` | ran in 2s | 1 | 0 |  |
| `analyze_public.py` | ran in 7s | 1 | 0 |  |
| `analyze_q1.py` | ran in 2s | 1 | 1 | public/analysis_q1.json: +0 new, -0 removed, ~1 changed |
| `analyze_signifikansi_pls.py` | ran in 2s | 1 | 0 |  |
| `analyze_small.py` | ran in 4s | 1 | 0 |  |
| `analyze_train_speed.py` | ran in 2s | 1 | 1 | public/analysis_train_speed.json: +3 new, -0 removed, ~12 changed |
| `analyze_xa.py` | ran in 6s | 1 | 0 |  |
| `analyze_xd2.py` | ran in 4s | 1 | 0 |  |
| `analyze_xe2.py` | ran in 4s | 1 | 0 |  |
| `analyze_xh.py` | ran in 4s | 3 | 0 |  |
| `analyze_xi.py` | ran in 4s | 1 | 1 | public/analysis_xi.json: +14 new, -0 removed, ~1 changed |
| `analyze_xl.py` | ran in 4s | 2 | 1 | public/analysis_xl.json: +1 new, -0 removed, ~0 changed |
| `analyze_xm.py` | ran in 4s | 2 | 1 | public/analysis_xm.json: +3 new, -0 removed, ~0 changed |
| `analyze_xn.py` | ran in 2s | 1 | 0 |  |
| `analyze_xo.py` | ran in 5s | 1 | 0 |  |
| `analyze_xu.py` | ran in 4s | 1 | 0 |  |
| `analyze_xv.py` | ran in 4s | 1 | 1 | public/analysis_xv.json: +0 new, -0 removed, ~1 changed |
| `analyze_xw.py` | ran in 5s | 1 | 1 | public/analysis_xw.json: +24 new, -0 removed, ~0 changed |
| `analyze_xw3.py` | ran in 4s | 1 | 0 |  |
| `analyze_xw5.py` | ran in 4s | 1 | 0 |  |
| `analyze_xw6.py` | ran in 4s | 1 | 0 |  |
| `analyze_xx.py` | ran in 4s | 1 | 0 |  |
| `analyze_xxb.py` | ran in 4s | 1 | 0 |  |
| `analyze_xy.py` | ran in 5s | 1 | 0 |  |
| `analyze_xz.py` | ran in 4s | 1 | 0 |  |
| `analyze_xz_pareto.py` | ran in 3s | 2 | 0 |  |
| `analyze_xz_rtx.py` | ran in 4s | 1 | 1 | public/analysis_xz_5060.json: +2 new, -0 removed, ~0 changed |

An environment note: on the author's Windows machine, an Application Control policy occasionally blocked NumPy/SciPy DLLs (for example `_mt19937`) in a first run;
the same scripts ran normally when repeated.
