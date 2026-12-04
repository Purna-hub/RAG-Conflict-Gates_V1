# Cross-construction evaluation of lightweight knowledge-conflict detection in RAG

This repository contains the code, evaluation data, per-instance results and analysis scripts for the article:

> P. Munigadapa, *Cross-construction evaluation of lightweight knowledge-conflict detection in retrieval-augmented generation*, Knowledge-Based Systems (under review).

The study asks whether conflict gates still work when the test conflicts are built differently. A conflict gate is a cheap detector that flags retrieved passages which disagree on the answer, before generation. The same conflictQA questions are presented under several conflict constructions, and every comparison is question-matched:

- **Substituted vs original:** a true passage with the answer swapped, against the true passage.
- **Substituted vs near-copy edit:** the same conflict, against a copy with one non-answer name or year changed.
- **Retrieved + LLM-written:** passages from different sources.
- **LLM + LLM:** pairs balanced for generator identity, built by an integer program.

Controls, reference gates and external tests:

- **Controls:** length, style-only and generator-only (provenance).
- **Reference gates:** trained on independent conflicts, including a variant with the tested generator held out.
- **Stress tests:** alias-paraphrased agreement, a strictly controlled alias intervention, and hedged conflicts.
- **Real data:** CONFLICTS, real search results; this test is not question-paired.
- **GPU baselines:** an NLI cross-encoder, an NLI-plus-mismatch hybrid, and an exploratory gated-generation study.

**RASA** (Relation-Aware Slot Agreement) is a training-free, domain-dependent reference gate built on the PopQA relation schema. It is not a general-purpose conflict detector.

## Repository layout

```
.
├── src/ccgate/            library: text processing, evidence-set construction, features and gates (incl. RASA), BM25, experiment runner
├── scripts/               entry points: experiments, analyses, figures, GPU runner, data download
├── tests/                 unit tests (pytest)
├── configs/               frozen development-question list
├── data/                  pinned dataset commits and SHA-256 checksums (raw data is downloaded, not stored)
├── results/
│   ├── v4/                main run: per-instance scores (5 seeds), tuning log, tables, figures
│   │   ├── gpu_export/    exported evaluation instances used by the GPU experiments
│   │   └── gpu_outputs/   NLI scores, generations and logs from the GPU run
│   └── v3_inductive/      strict inductive run (fold-local IDF and noise pools)
├── docs/                  figure sources and verified-command record
├── DATA_CARD.md · MODEL_CARD.md · reproducibility_checklist.md
└── Makefile · requirements.txt · pyproject.toml · Dockerfile · CITATION.cff · LICENSE
```

See `data/README.md` and `results/README.md` for file-level descriptions.

## Installation

```bash
git clone <this repository> && cd rag-conflict-gates
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The CPU part needs no GPU, no language model and no API key. If `rank_bm25` cannot be installed, `ccgate.bm25` falls back to an identical BM25Okapi implementation, which `tests/test_bm25.py` checks. A `Dockerfile` is provided.

## Data

```bash
bash scripts/download_data.sh
```

The script checks out the three source repositories at the commits listed in `data/*_commit.txt`. It then verifies every data file against `data/checksums.sha256` and stops if any file differs.

| Dataset | Use | Licence |
|---|---|---|
| conflictQA (Xie et al., ICLR 2024) | main benchmark | Apache-2.0 |
| CONFLICTS (Cattan et al., 2025) | real search-result conflicts | Apache-2.0 |
| RGB (Chen et al., AAAI 2024) | external substitution test | CC BY-NC-SA 4.0 |

## Reproducing the results

The commands below reproduce every result. Run times are for two CPU cores.

```bash
make test          # 20 unit tests (< 1 s)
make smoke         # end-to-end smoke test (~40 s)
make experiment    # main run, 5 seeds -> results/v4 (~18 min)
make inductive     # strict inductive run -> results/v3_inductive (~65 min)
make measures      # passage similarity, lengths, latency
make analyze       # clustered bootstrap, Holm tests, Table 1, Figure 2, supplementary tables
make gpu-analysis  # NLI / hybrid / gated-generation tables and supplementary figures from the GPU outputs
```

`make all` runs everything in order. Each target is a single Python command; see the `Makefile`.

### GPU experiments

The NLI cross-encoder (`cross-encoder/nli-deberta-v3-base`) and gated generation (`Qwen2.5-3B-Instruct`) were run on one Tesla T4 GPU. They use exactly the exported instances in `results/v4/gpu_export/`, which `scripts/export_sets.py` produces. The runner is resumable:

```bash
python scripts/kaggle_run_all.py --data <dir with the gpu_export files> --out <output dir>
```

The outputs of that run are included in `results/v4/gpu_outputs/`, so all GPU-based tables can be regenerated on a CPU with `make gpu-analysis`.

## Where each result in the article comes from

| Article item | Produced by | File |
|---|---|---|
| Table 1 (AUROC by construction) | `scripts/analyze_v3.py` | `results/v4/tables/auroc_clustered_ci.csv`, `rasa_vs_comparators.csv` |
| Figure 1 (RASA overview) | `docs/figures/make_rasa_fig.py` | `docs/figures/rasa.pdf` |
| Figure 2 (AUROC by construction) | `scripts/make_fig2.py` | `results/v4/figures/fig_construction_gap.pdf` |
| Generator-only and per-generator results | `scripts/analyze_v3.py` | `generator_only_control.csv`, `generator_stratified.csv` |
| Alias intervention | `scripts/analyze_v3.py` | `alias_controlled.csv` |
| Real data (CONFLICTS) vs length | `scripts/analyze_v3.py` | `conflicts_vs_length.csv`, `secondary_tests.csv` |
| Inductive vs transductive | `scripts/analyze_v3.py` | `inductive_vs_transductive.csv` |
| NLI baseline | `scripts/analyze_gpu.py` | `nli_vs_rasa.csv` |
| Gated generation | `scripts/analyze_downstream_matched.py` | `downstream_matched.csv` |
| NLI + mismatch hybrid | `scripts/analyze_hybrid.py` | `hybrid_vs_rasa.csv` |
| Supplementary figures S1–S6 | `scripts/make_supp_figs.py` | `results/v4/figures/supp/` |
| All summary statistics | `scripts/analyze_v3.py` | `results/v4/stats_v3.json` |

All tables report 95% question-clustered bootstrap intervals. Table 1 of the article gives questions per seed; tables pooled over seeds give distinct questions (L+L cross: 562 per seed, 740 distinct).

## Licence and citation

- **Code:** MIT (see `LICENSE`).
- **Data:** see `DATA_CARD.md` for the licence and source of every dataset.
- **Citation:** please cite the article; citation metadata is in `CITATION.cff`.
