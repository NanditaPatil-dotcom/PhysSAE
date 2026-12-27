# PhysSAE code

Code for "PhysSAE: Mechanistic Interpretability of PINNs with Sparse Autoencoders".

Setup: Python 3.10+, `pip install -r requirements.txt`, one CUDA GPU recommended (developed on an RTX 4090).
Set `PHYSAE_ROOT` to a working directory (default: current folder); results are written to `refs/ pinns/ acts/ results*/ logs/` under it.
`PHYSAE_QUICK=1` runs a small smoke test.

| File | Role |
|---|---|
| common.py | PDE definitions, reference solutions, PINN model, SAE, metrics (ESF80, probes, null helpers) |
| tests.py | unit tests for the metrics |
| stage1_pinn.py | trains 12 PDEs x 3 seeds of 5x128 tanh PINNs |
| stage2_sae.py | trains L1 SAEs (D=512) on layer activations |
| stage3_ablate.py | atom ablation |
| phase2.py | TopK / jet SAE variants, null baselines, interventions |
| phase3.py | null calibration (untrained and other-PDE PINNs), output-matched controls |
| phase4.py | held-out PDEs, confirmation tests |
| phase5.py | depth null and operator-term probes |
| phase6.py | held-out operator-term confirmation |
| report*.py | text reports for each stage |
| figs_v3.py, figs_final.py | paper figures and CSV tables (figs_final.py is the final version) |
| run_all.sh | runs everything in order |

Each script skips finished work, so interrupted runs can be restarted.
