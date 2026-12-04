# Results

All numbers in the article are computed from the files in this folder by the scripts in `../scripts/`.

## `v4/`: main run (5 seeds, transductive)

| File | Content |
|---|---|
| `scores_seed{0-4}.csv.gz` | per-evidence-set gate scores on the conflictQA tests |
| `dev_scores_seed*.csv.gz` | scores on the frozen development questions (used only for thresholds) |
| `hedged_scores_seed*.csv.gz`, `rgb_scores_seed*.csv.gz`, `x_scores_seed*.csv.gz` | hedged stress set, RGB and CONFLICTS (real data) |
| `auroc_per_seed.csv` | AUROC per gate, test and seed |
| `tuning_log.jsonl`, `chosen_params.csv` | every configuration tried for the learned gates (inner validation only) and the selected ones |
| `data_stats.json`, `run_meta.json` | construction counts, seeds, software versions |
| `extra_measures.json` | passage similarity, lengths, RASA latency and hardware |
| `stats_v3.json` | all summary statistics used in the text |
| `tables/` | analysis tables with 95% question-clustered bootstrap intervals and Holm-adjusted p-values |
| `figures/` | Figure 2 and supplementary Figures S1–S6 |
| `gpu_export/` | the evaluation instances exported for the GPU experiments (see `../data/README.md`) |
| `gpu_outputs/` | NLI scores for 33,343 passage pairs, generations, per-set downstream rows, thresholds, environment and log of the GPU run (Tesla T4, about 37 min) |
| `gpu_thresholds.json` | development-F1 thresholds passed to the GPU run |

## `v3_inductive/`: strict inductive run

This run uses the same seeds and splits as `v4/`, but IDF statistics and noise-passage pools are computed only from the training folds. AUROCs differ from the transductive run by at most 0.017 (`v4/tables/inductive_vs_transductive.csv`).

## Run times (2 CPU cores, no GPU)

| Step | Command | Time |
|---|---|---|
| tests | `python -m pytest -q` | < 1 s |
| main run | `python scripts/run_all.py results/v4 transductive` | ~18 min |
| inductive run | `python scripts/run_all.py results/v3_inductive inductive` | ~65 min |
| analysis | `python scripts/analyze_v3.py results/v4 results/v3_inductive` | see `docs/verification.md` |
| GPU analyses | `make gpu-analysis` | a few minutes |
