# DisorderNet

Source snapshot accompanying *Crystallographic disorder as a learning resource for molecular crystals* by Wen-Lin Luo and Cheng-Hui Li.

This repository contains the research implementation, data preparation, model training and evaluation scripts, and figure-generation scripts. The numbered files retain their original workflow order and names. The arXiv record is [arXiv:2612.10403](https://arxiv.org/abs/2612.10403).

## Environment

The research environment used Linux, Python 3.10.19, PyTorch 2.5.1 with CUDA 12.1, PyTorch Geometric 2.7.0 and torch-scatter 2.1.2 built for that PyTorch/CUDA combination. Install compatible PyTorch and torch-scatter wheels for your platform before installing the remaining Python dependencies:

```bash
python -m pip install -r requirements.txt
```

Workflows that query the Cambridge Structural Database (CSD) require licensed access to CSD version 6.01, distributed with CSD Portfolio 2025.3, and the CCDC Python API 3.6.0. The original Linux scripts use `/data/disorderGNN` for intermediate datasets and outputs. Use that project path or adjust the path constants and command-line options for your environment. The `run_csd_python.sh` helper also refers to the original Conda installation, so adapt its Python and library paths if using it.

## Workflow map

| Workflow | Entry points |
| --- | --- |
| CSD indexing, disorder assembly extraction and dataset partitions | `04_index_full_csd.py`, `05_export_v1_conformers.py`, `06_dedup_and_split_v1.py`, `07_curate_phase1_core.py` |
| Paired-conformer graphs, baselines, training and evaluation | `08_build_phase1_graphs.py`, `09_run_baselines_b0_b1_b2.py`, `10_train_neural.py`, `11_evaluate_phase1_matrix.py`, `12_launch_phase1_matrix.py` and `disnet/` |
| Thermal-expansion datasets, matched pretraining and label efficiency | `13_build_thermal_expansion_dataset.py`, `18_build_sealed_2025_te_test.py`, `19_build_matched_pretrain_datasets.py`, `20_pretrain_flex_suite.py`, `29_train_e9_hybrid.py`, `31_build_fresh_te_holdout.py`, `37_eval_e9_te_transfer.py`, `47a_run_e9b_fewshot.py` |
| CrystalSwitch-Bench, packing and contact controls | `32_build_crystalswitch_bench.py`, `33_eval_crystalswitch_bench.py`, `33b_expand_cs3b_mmff_and_cases.py`, `38b_run_cs4_complete.py`, `38c_cs4_packing_perturbation_curve.py`, `39_expand_nonswitching_controls.py`, `40_run_contact_ablation_controls.py` |
| Ordered-crystal screening, verification and phase-transition benchmarks | `26_build_p2c01_phase_transition_data.py`, `34_build_c02_csd_pt_benchmark.py`, `35_eval_lce_c02_c04.py`, `36_run_c05_csd_lce_screening.py`, `41_c05_blind_verification.py`, `41b_c05_deep_audit_and_blind90.py` |
| Figure, supplementary data and control exports | `43_generate_manuscript_figures.py`, `43a_extract_chemical_cases.py`, figure exporters `44`–`48`, `50_run_si_p0_p1_controls.py`, supplementary figure exporters `51`–`53` and `54_package_supplementary_data.py` |

Check the training entry point and instantiate the paired model after installing the environment:

```bash
python 10_train_neural.py --help
python -c "from disnet.models import build_model; print(type(build_model('D3')).__name__)"
```

For example, once the phase 1 graph and index files are prepared, a single D3 run is launched with `python 10_train_neural.py --model D3 --seed 42 --gpu 0`. The study used seeds 42, 123 and 2026 for its standard three-seed ensembles. Some evaluation entry points have development defaults, so select the analysis-specific bootstrap settings explicitly. The phase 1 evaluator exposes `--n-boot`.

## Data and checkpoints

This snapshot contains source files and environment documentation. The supplementary data archives and figure-export inputs are separate from this source repository. The CSD records, derived coordinate and graph caches, intermediate results and trained checkpoints are outside the source snapshot. Figure scripts in `manuscript/` use the respective figure-export inputs produced by the analysis workflow. Some figure-generation steps require local access to crystal-coordinate data or external renderers such as PyMOL.
