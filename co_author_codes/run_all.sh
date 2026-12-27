#!/usr/bin/env bash
# Runs the full PhysSAE pipeline: PINNs, SAEs, interventions, null calibration, held-out PDEs, paper figures/tables.
# Usage: PHYSAE_ROOT=/path/to/workdir bash run_all.sh      (copy this folder's *.py into PHYSAE_ROOT first, or set it to this folder)
# PHYSAE_QUICK=1 runs a tiny smoke test. A single RTX 4090 needs roughly one to two days end to end.
set -eo pipefail
export PHYSAE_ROOT="${PHYSAE_ROOT:-$(pwd)}"
cd "$PHYSAE_ROOT"; mkdir -p logs
PY="${PY:-python3}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 PHYSAE_THREADS=4
run() { echo "== $* =="; "$PY" "$@" 2>&1 | grep -v "UserWarning\|_execution_engine\|FutureWarning\|warnings.warn"; }
run tests.py                                   # unit tests (metric definitions, ESF, helpers)
run stage1_pinn.py; run stage2_sae.py; run stage3_ablate.py; run report.py     # 12 PDEs x 3 PINN seeds, SAEs, ablation
run phase2.py;  run report2.py                 # SAE variants, null baselines, interventions
run phase3.py;  run report3.py                 # null calibration, matched controls, residual damage
run phase4.py;  run report4.py                 # held-out confirmation on new PDEs
run phase5.py;  run report5.py                 # depth null, operator terms (development)
run phase6.py;  run report6.py                 # held-out operator-term confirmation
run figs_final.py                              # paper figures and CSV tables -> paper_figs_final/
