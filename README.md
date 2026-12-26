# Forecast verification in post-treatment glioma MRI

**Most skill is regression to the mean**

---

## Overview

Generative models that forecast a patient's next MRI are usually judged by image similarity or against other learned models. This repository asks a more basic question: **how much of a forecaster's skill would a forecast that simply shrinks the baseline toward the population mean also attain?**

It contains the code for a verification protocol carried over from weather forecasting, and its application to two forecasters of post-treatment glioma MRI:

- **Bio-SSM-Flow**, a latent flow-matching forecaster with an axis-cycled state-space velocity network on a frozen 3-D VQGAN, producing calibrated 32-member ensembles;
- an **image-space U-Net** trained directly on the MRI volumes.

<p align="center">
  <img src="assets/fig_overview.png" width="100%" alt="Overview of Bio-SSM-Flow">
</p>

The protocol has four parts:

1. **Reference forecasts.** Every forecaster is scored against persistence (no change), climatology, damped persistence and voxel-wise AR(1). Each reference is also scored with a spatially smoothed baseline, the smoothing width chosen by inner cross-validation.
2. **A predicted level of skill.** A single shrinkage coefficient reduces the error of persistence by (1 − ρ)/2, where ρ is the baseline–follow-up correlation. This value can be computed before any model is trained.
3. **Calibration against a finite-ensemble reference.** Ensemble coverage is compared with what a calibrated ensemble of the same size can attain, using temperatures cross-fitted across patients.
4. **Alignment as an experimental factor.** Models are trained on original pairs (arm A) and on pairs co-registered within each patient (arm B), and verified both in latent space and in image space.

The models are developed by five-fold, patient-level cross-validation on LUMIERE and tested unchanged on UCSF-ALPTDG and MU-Glioma-Post.

## Main results

- **Skill was predicted by the correlation alone.** On LUMIERE (ρ = 0.387), (1 − ρ)/2 predicted 30.7% skill over persistence. Bio-SSM-Flow attained 31.2%.
- **Alignment mattered more than the model.** The low correlation between consecutive scans reflected misalignment more than disease change. Training on co-registered pairs reduced external whole-brain error by 36.3% (Holm p = 3.3 × 10⁻⁴⁷). It also cut calibration error fourfold, from 0.085 to 0.021.
- **Little skill survived beyond shrinkage in image space.**
  - On co-registered LUMIERE pairs, the U-Net's whole-brain error was 9.1% (95% CI 7.0–10.8%) lower than that of the most accurate smoothed reference.
  - In the tumor region, the U-Net's error was only 1.7% (−1.9 to 5.1%) lower.
  - Bio-SSM-Flow's latent advantage was lost on decoding.
- **No forecaster predicted enhancing-tumor progression better than the cohort's base rate.**

Skill over persistence in image space (%), held-out co-registered LUMIERE pairs:

| Forecast | Whole brain | Tumor region |
| --- | --- | --- |
| Most accurate smoothed reference | 25.6 | 27.4 |
| Image-space U-Net | 32.4 | 28.7 |
| Bio-SSM-Flow (decoded) | −13.6 | 16.4 |

The paper gives the confidence intervals, external results, statistical tests and full analysis.

## Pre-specified analyses

Two analysis plans were committed to this repository before the analyses they cover.

| Plan | Covers | Commit |
| --- | --- | --- |
| [`EXTERNAL_VALIDATION_PLAN_v1.0.md`](EXTERNAL_VALIDATION_PLAN_v1.0.md) (drafts v0.1–v0.4 kept) | External validation of the original models | `9ace113` (tag `ext-validation-freeze`) |
| [`REVISION_PLAN_v2.0.md`](REVISION_PLAN_v2.0.md) | Training arms A and B, hypotheses H1–H4, image-space and clinical analyses | `8aa23a7` (tag `revision-plan-v2-freeze`) |

A clarification of Section 3.1 of the second plan was recorded in [`DEVIATIONS_v2.md`](DEVIATIONS_v2.md) before any analysis (`3646187`); the plan itself is unchanged since its freeze. The arms' model hashes, temperatures and reference fits were frozen in `1cbdf57`. Every deviation from the plans is listed in `DEVIATIONS_v2.md` and in Supplementary Table S1 of the paper.

To inspect a freeze:

```bash
git show --stat ext-validation-freeze revision-plan-v2-freeze 1cbdf57   # files frozen and the commit dates
git diff ext-validation-freeze -- eval_external.py EXTERNAL_VALIDATION_PLAN_v1.0.md   # empty: unchanged since the freeze
git diff revision-plan-v2-freeze -- REVISION_PLAN_v2.0.md train.py train_arms.py       # empty: unchanged since the freeze
```

`eval_external.py` refuses to run on external data without the freeze commit (`--plan_commit`), and verifies the hashes of all frozen artifacts before computing any forecast.

## Repository structure

All code sits in the repository root. Scripts import one another as sibling modules, and resolve paths relative to their own location. The files are listed by role below:

| Role | Files |
| --- | --- |
| Data and preprocessing | `lumiere_dataset.py`, `cached_pair_dataset.py`, `transforms.py`, `cache_latents.py`, `register_pairs.py`, `ingest_alptdg.py`, `ingest_mu.py` |
| Model | `vqgan3d.py`, `velocity_net_v2.py`, `flow.py`, `seg_head_img.py` |
| Training | `train.py`, `train_ddpm.py`, `train_arms.py`, `train_seghead_img.py`, `run_arms.sh` |
| Evaluation | `eval_unified.py`, `eval_external.py`, `eval_arms.py`, `metrics.py`, `dump_ensembles.py` |
| Reference forecasts and comparators | `baseline_ar1.py`, `baseline_probreg.py` |
| Statistics and calibration | `aggregate_unified.py`, `revision_common.py`, `revision_data.py`, `revision_stats.py`, `calibration_analyses.py`, `calib_s4_s5.py`, `ci_full_model.py` |
| Regression to the mean and other analyses | `s3_moments.py`, `s3_regression_to_mean.py`, `s3_tables.py`, `s6_volume.py`, `s7_mse_only.py`, `s9_multivariate.py`, `s10_fold_ensemble.py`, `s11_change_direction.py`, `s12_review_diagnostics.py`, `ablate_unified.py`, `autoencoder_fidelity.py`, `image_metrics_internal.py` |
| Image-space forecasting and verification | `s8_image_unet.py`, `s13_image_space.py`, `s14_armB_image.py`, `s15_unet_external.py`, `run_s14.sh`, `run_s15.sh` |
| Tables | `make_table2.py`, `make_supp_tables.py` |
| Figures | `figstyle.py`, `plot_fig_intro.py`, `plot_fig1_overview.py`, `make_fig_rtm.py`, `make_fig_coreg.py`, `make_fig_calibration.py`, `make_fig_local_recal.py`, `plot_fig_qualitative_v2.py`, `make_fig_supp.py`, `make_fig_s3_rtm.py`, `make_fig_s4_flow.py`, `make_fig_s5_planes.py`, `export_ga_slices.py`, `run_supp_figs.sh` |
| Analysis plans | `EXTERNAL_VALIDATION_PLAN_*.md`, `REVISION_PLAN_v2.0.md` |
| Outputs | `figures/` (paper figures), `results/` (summary files behind the tables), `assets/` (images for this page) |

## Installation

The paper's results were produced on Ubuntu with Python 3.10, PyTorch 2.5.1 built for CUDA 11.8 (`cu118`), on an NVIDIA RTX 5880 Ada (48 GB). `requirements.txt` pins the versions used.

```bash
git clone https://github.com/ekwadwo1/Bio-SSM-Flow.git
cd Bio-SSM-Flow
conda create -n biossmflow python=3.10 -y && conda activate biossmflow
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cu118
pip install -r requirements.txt
pip install causal-conv1d==<version> mamba-ssm==<version> --no-build-isolation   # compiles CUDA kernels
source setup_paths.sh                                                           # lets scripts in different folders import each other
```

`mamba-ssm` and `causal-conv1d` compile against the installed PyTorch, so they need a CUDA toolkit that matches it and are installed last. `antspyx` is needed only for within-patient co-registration and external-cohort registration. Newer package versions may work but were not tested.

## Data

This repository includes no patient data. The datasets are publicly available from their providers; follow each provider's terms of use.

| Dataset | Role | Patients (pairs) used | Source |
| --- | --- | --- | --- |
| LUMIERE | Development, five-fold cross-validation | 72 (395) primary analysis; 81 (469) first plan | Suter et al., *Scientific Data*, 2022 |
| UCSF-ALPTDG | External test | 292 (292) | Fields et al., *Radiology: Artificial Intelligence*, 2024 |
| MU-Glioma-Post | External test | 149 (371); 147 (365) co-registered | The Cancer Imaging Archive, 2025 |
| BraTS 2021 | Autoencoder pre-training only | all training cases | Baid et al., 2021 |

Before running the scripts, set the data and checkpoint paths at the top of `cache_latents.py`, `eval_unified.py`, `ingest_alptdg.py` and `ingest_mu.py`.

## Usage

Run commands from the repository root. Each Python script accepts `--help` for its full set of options.

**1. Encode the development cohort and co-register pairs**

```bash
python cache_latents.py
python register_pairs.py          # within-patient co-registration (arm B)
```

**2. Train and evaluate the original models (five folds)**

```bash
python train.py --fold 0                      # repeat for folds 0-4
python eval_unified.py --transport flow
python eval_unified.py --transport ddpm       # diffusion comparator (after train_ddpm.py)
python baseline_ar1.py                        # reference forecasts
python aggregate_unified.py --runs runs/eval_unified/flow runs/eval_unified/ar1 --names Bio-SSM-Flow AR1
```

**3. Ablations and the probabilistic regressor**

```bash
python ablate_unified.py eval --variant ssm_off --folds 0 1 2 3 4
python ablate_unified.py summary
python baseline_probreg.py train --fold 0     # repeat for folds 0-4
python baseline_probreg.py eval
python baseline_probreg.py compare
```

**4. External validation of the original models (first plan)**

```bash
python ingest_alptdg.py
python ingest_mu.py
python eval_external.py --cohort alptdg --plan_commit 9ace1138d97ce8f19ca498c0d4c53d0627054b63
python eval_external.py --cohort mu     --plan_commit 9ace1138d97ce8f19ca498c0d4c53d0627054b63
python eval_external.py --summarize
```

**5. Training arms A and B, hypotheses H1–H4 (second plan)**

```bash
bash run_arms.sh                  # train_arms.py and eval_arms.py over both arms and all folds
```

**6. Regression to the mean, calibration and sensitivity analyses**

Run `s3_regression_to_mean.py`, `s3_moments.py` and `s3_tables.py`, then `calibration_analyses.py`, `s6_volume.py`, `s7_mse_only.py`, `s9_multivariate.py`, `s10_fold_ensemble.py`, `s11_change_direction.py` and `s12_review_diagnostics.py`. Each script's `--help` lists its options.

**7. Image-space verification and external U-Net test**

```bash
python s8_image_unet.py --help    # image-space U-Net, original pairs
bash run_s14.sh                   # arm B in image space and the co-registered U-Net
bash run_s15.sh                   # smoothed references and frozen U-Nets on the external cohorts
```

**8. Tables and figures**

```bash
python make_table2.py
python make_supp_tables.py
python plot_fig_intro.py
python plot_fig1_overview.py
python make_fig_rtm.py
python make_fig_coreg.py
python make_fig_calibration.py
python make_fig_local_recal.py
CUDA_VISIBLE_DEVICES=0 python plot_fig_qualitative_v2.py --failure    # Fig. 5
bash run_supp_figs.sh                                                 # Figs. S1-S4
CUDA_VISIBLE_DEVICES=0 python make_fig_s5_planes.py --failure         # Fig. S5
```

## Pretrained models

The frozen fold models used in the paper are attached to the [GitHub release](https://github.com/ekwadwo1/Bio-SSM-Flow/releases). The archived release is at `[Zenodo DOI]`.

## Citation

```
```

## License

MIT; see [`LICENSE`](LICENSE).

## Acknowledgments

We thank the investigators who collected and publicly shared the LUMIERE, UCSF-ALPTDG and MU-Glioma-Post datasets, and The Cancer Imaging Archive for hosting MU-Glioma-Post.
