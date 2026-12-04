.PHONY: data test smoke experiment inductive measures analyze gpu-export gpu-analysis all
data: ; bash scripts/download_data.sh
test: ; python -m pytest -q
smoke: ; python scripts/smoke.py
experiment: ; python scripts/run_all.py results/v4 transductive
inductive: ; python scripts/run_all.py results/v3_inductive inductive
measures: ; python scripts/extra_measures.py results/v4
analyze: ; python scripts/analyze_v3.py results/v4 results/v3_inductive
gpu-export: ; python scripts/export_sets.py results/v4/gpu_export
gpu-analysis: ; python scripts/analyze_gpu.py results/v4 results/v4/gpu_outputs && python scripts/analyze_downstream_matched.py results/v4 results/v4/gpu_outputs && python scripts/analyze_hybrid.py results/v4 results/v4/gpu_outputs && python scripts/make_supp_figs.py results/v4 && python scripts/make_fig2.py
all: data test experiment inductive measures analyze gpu-analysis
