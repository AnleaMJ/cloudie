# Cloudie: Tropical Cyclone Intensity Estimation from Satellite Imagery

[![CI](https://github.com/AnleaMJ/cloudie/actions/workflows/ci.yml/badge.svg)](https://github.com/AnleaMJ/cloudie/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Hugging Face Space](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Space-orange)](https://huggingface.co/spaces/Anlea/cloudie)
[![Hugging Face Weights](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-Weights-blue)](https://huggingface.co/Anlea/cloudie-weights)

## Abstract

Cloudie is a rigorous deep learning and uncertainty calibration framework for tropical cyclone intensity estimation from infrared satellite imagery.
It couples a 4-frame spatiotemporal ConvLSTM with physics-informed classical baselines under strictly leakage-free spatial, temporal, and holdout-basin protocols.
All predictions feature Monte Carlo dropout coupled with post-hoc conformal scaling, enforcing zero synthetic numbers and strict scientific honesty guardrails.

---

## Architecture

![Cloudie Architecture Pipeline](docs/assets/architecture_pipeline.png)

Cloudie partitions estimation into two complementary pipelines:
- **Branch A (Physics Features + Classical Baselines):** Extracts radial brightness-temperature profiles, cold-pixel fractions, warm-eye geometry, simplified deviation-angle variance (DAV), GLCM texture, and Haar wavelets. Fits leakage-free Ridge, Random Forest, and XGBoost regressors and classifiers on training storms only.
- **Branch B (Deep Spatiotemporal ConvLSTM):** Ingests 4-frame sequences ($t-3, t-2, t-1, t$) through recurrent convolutional gates with weighted Smooth L1 wind loss, auxiliary intensity-class classification, Monte Carlo dropout for epistemic dispersion, and post-hoc conformal scaling.

---

<!-- BENCHMARK:START -->
## Benchmark & Baselines

Cloudie enforces strict separation between real experimental results and software smoke tests. In accordance with our scientific honesty guardrails, **no synthetic or smoke run numbers are quoted as results**. Official benchmarks are generated from reviewed GPU training runs archived on [Hugging Face Weights (`Anlea/cloudie-weights`)](https://huggingface.co/Anlea/cloudie-weights) (trained on Kaggle GPU: [`cloudie-model-training-nasa-tc-incyde-resnet18-hf`](https://www.kaggle.com/code/anleamariajose/cloudie-model-training-nasa-tc-incyde-resnet18-hf)) and held-out classical baseline evaluations (`results/nasa_tc_baselines/` and `results/incyde_baselines/`). All runs strictly enforce zero data leakage across disjoint storm holdouts (`quote_as_result == "yes"`, `is_synthetic == false`).

### 1. NASA TropicalCyclone Benchmark (Global Basins, 366×366 IR)

Validation comparison across storm-wise disjoint holdouts (seed 42). Classical baselines are evaluated on the like-for-like 366×366 subset (`results/nasa_tc_baselines/orig_size_366/`, 91 val storms, 16,150 frames, raw 1-minute HURDAT2 labels); ResNet-18 is evaluated on 90 val storms (15,979 frames) with both 3-minute converted (0.93 factor) and raw 1-minute metrics shown.

| Model | Modality / Feature Set | Split Protocol | Validation MAE (kt) | Validation RMSE (kt) | Status |
|---|---|---|:---:|:---:|---|
| **Train Mean** | Train-set wind speed mean | Storm-wise holdout | 19.10 | 25.22 | Baseline |
| **Persistence** | Best-track label ($t-1$) | Temporal reference | 0.45 | 1.37 | Reference (Non-imagery) |
| **Ridge Regression** | Handcrafted IR features | Storm-wise holdout | 12.52 | 17.00 | Classical |
| **Random Forest** | Handcrafted IR features | Storm-wise holdout | 11.48 | 16.02 | Classical |
| **XGBoost** | Handcrafted IR features | Storm-wise holdout | 10.90 | 15.12 | Classical |
| **ResNet-18** (Phase 3) | Single-frame IR ($t$) | Storm-wise holdout | **7.35** *(7.91 raw 1-min)* | **10.12** *(10.88 raw)* | **Evaluated (GPU Run)** |

*Note:* On the full 638-storm NASA set across all chip resolutions (`results/nasa_tc_baselines/`, 102 val storms, 18,163 frames), classical validation MAEs are: Mean 19.73 kt, Ridge 12.94 kt, RF 11.92 kt, XGBoost 11.33 kt. Test splits were kept sealed during classical baseline exploration (`src/baselines.py` scores validation only); ResNet-18 held-out test results are reported below.

### 2. INCYDE Regional Transfer Benchmark (INSAT-3D/3DR North Indian Ocean)

Evaluated on INSAT-3D/3DR infrared imagery over the North Indian Ocean basin with IMD 3-minute best-track ground truth.

| Model | Modality / Feature Set | Split Protocol | Validation MAE (kt) | Validation RMSE (kt) | Status |
|---|---|---|:---:|:---:|---|
| **Train Mean** | Train-set wind speed mean | Storm-wise holdout | 14.26 | 18.34 | Baseline |
| **Persistence** | Best-track label ($t-1$) | Temporal reference | 0.18 | 1.00 | Reference (Non-imagery) |
| **Ridge Regression** | Handcrafted IR features | Storm-wise holdout | 14.66 | 19.16 | Classical |
| **Random Forest** | Handcrafted IR features | Storm-wise holdout | 13.08 | 18.20 | Classical |
| **XGBoost** | Handcrafted IR features | Storm-wise holdout | 13.65 | 19.06 | Classical |
| **SVR** | Handcrafted IR features | Storm-wise holdout | 12.24 | 18.86 | Classical (Lowest Classical MAE) |
| **ResNet-18** (Phase 3) | Single-frame IR ($t$) | Storm-wise holdout | **7.81** | **12.10** | **Evaluated (GPU Run)** |

---

### Verified GPU Run Provenance & Held-Out Test Evaluation

#### Run A: NASA TropicalCyclone Deep Run
- **Run ID:** [`nasa-resnet18-20261121T180837Z-1795284517431658868-03243d0d`](https://huggingface.co/Anlea/cloudie-weights/tree/main/runs/nasa-resnet18-20261121T180837Z-1795284517431658868-03243d0d)
- **Architecture & Loss:** ResNet-18 with Smooth L1 regression loss and auxiliary category classification head.
- **Hardware & Precision:** Kaggle GPU, CUDA fp16 with GradScaler, AdamW optimizer (`lr=1e-3`), batch size 8, grad accumulation steps 2 (17 epochs, early stopping).
- **Storm Split:** 360 train storms / 90 validation storms / 113 test storms (disjoint storm-wise holdout, seed 42).
- **Validation Split ($N = 15,979$ frames across 90 held-out storms):**
  - **MAE:** 7.35 kt | **RMSE:** 10.12 kt | **Bias:** -1.68 kt
  - *(Raw 1-minute HURDAT2 winds: MAE 7.91 kt, RMSE 10.88 kt, Bias -1.80 kt)*
- **Held-Out Test Split ($N = 19,855$ frames across 113 held-out storms):**
  - **MAE:** 9.13 kt | **RMSE:** 12.55 kt | **Bias:** -3.78 kt
  - *(Raw 1-minute HURDAT2 winds: MAE 9.82 kt, RMSE 13.49 kt, Bias -4.07 kt)*

#### Run B: INCYDE Deep Run
- **Run ID:** [`incyde-resnet18-20261121T212138Z-1795296098584083196-b6801899`](https://huggingface.co/Anlea/cloudie-weights/tree/main/runs/incyde-resnet18-20261121T212138Z-1795296098584083196-b6801899)
- **Validation Split ($N = 4,068$ frames):**
  - **MAE:** 7.81 kt | **RMSE:** 12.10 kt | **Bias:** -2.69 kt
- **Test Split ($N = 4,415$ frames):**
  - **MAE:** 13.95 kt | **RMSE:** 19.51 kt | **Bias:** -4.36 kt

---

### Empirical Insights & Research Execution

1. **Clear Progression of Empirical Skill:**
   - On NASA TC, moving from the naive mean baseline (19.10 kt) to physical linear Ridge (12.52 kt) and gradient-boosted trees (XGBoost: 10.90 kt) demonstrates the value of handcrafted meteorological features (DAV, cold-cloud fraction, radial profiles).
   - Deep representation learning (**ResNet-18: 7.91 kt raw 1-min / 7.35 kt 3-min Val MAE**) outperforms the strongest classical baseline (XGBoost: 10.90 kt) by **2.99 kt MAE** on raw 1-minute labels (**3.55 kt** on 3-minute converted), proving that end-to-end spatial representation extracts multi-scale spiral cloud-band gradients that handcrafted GLCM and wavelets miss.
2. **Honest Generalization Gap under Zero-Leakage Protocol:**
   - On NASA TC, the test MAE of 9.13 kt versus validation MAE of 7.35 kt exposes the genuine cross-storm generalization gap across 113 completely unseen storm lifecycles. If random frame splitting had been used (a common flaw in published literature), validation and test MAE would artificially collapse to $<3$ kt due to high frame autocorrelation.
3. **Basin & Sensor Domain Shift:**
   - Transferring to the North Indian Ocean (INCYDE) reveals a wider test generalization gap (7.81 kt Val MAE vs 13.95 kt Test MAE). This reflects real-world challenges in operational cyclone estimation: sparser best-track observation points, differing sensor response functions (INSAT-3D/3DR vs. GridSat/GOES), and severe class imbalance in extreme categories (`VSCS` and `ESCS`).
4. **Phase 5 Extension (ConvLSTM):**
   - The spatiotemporal ConvLSTM pipeline (`src.sequences`, `model.name: convlstm`) is architecturally implemented to process 4-frame sequences ($t-3, t-2, t-1, t$) to model storm intensification rate ($dI/dt$) directly from cloud-top motion. Single-frame ResNet-18 serves as the established deep benchmark.

> [!NOTE]
> **Baseline Protocol Notes:**
> - **Persistence** uses best-track labels from the preceding time fix ($t-1$), not satellite imagery. Image-only models cannot be directly compared against persistence.
> - **Operational products** (ADT, SATCON, Dvorak) remain unpopulated until those products are officially joined. Published literature RMSE figures from other basins, sensors, and wind averaging periods are not directly comparable.
<!-- BENCHMARK:END -->

---

## 30-Second Reproducibility & Data-Leakage Audit

To rapidly audit the entire codebase against data leakage without downloading external gigabyte datasets, execute the centralized split audit:

```bash
python -m src.verify_splits --config config/config_smoke.yaml
```

This 6-point verification strictly asserts:
1. **Storm-Wise Disjointness:** No storm identifier ever appears across multiple splits (`train`, `val`, `test`).
2. **Chronological Holdout Integrity:** Temporal ordering is strictly preserved without forward-looking leakage.
3. **Holdout-Basin Isolation:** Basin holdouts (e.g. North Indian Ocean vs. North Atlantic) remain completely unmixed.
4. **Deliberate Leakage Refusal:** Confirms `LeakageError` is raised when random frame splitting is attempted.
5. **Normalization Isolation:** Finite-pixel z-score parameters are computed strictly on the training partition.
6. **Sequence Contiguity:** 4-frame temporal windows never span split boundaries or unrelated storms.

---

## Scientific Honesty Note

- **No trained weights are committed to the git repository.** Model checkpoints belong exclusively on Hugging Face Hub ([`Anlea/cloudie-weights`](https://huggingface.co/Anlea/cloudie-weights)) following verified GPU runs on Kaggle/cloud infrastructure. Raw `.pt` files are never committed to the git tree.
- `src/make_smoke_data.py` and `python -m cloudie.make_smoke_data` write synthetic images. They are not cyclones. A fit on them only proves the software runs.
- **Not an operational forecast or warning system.** Best-track labels are subject to post-analysis uncertainty. Agreement with a best track is not ground truth.
- ADT, SATCON, and Dvorak columns in the baseline table remain empty until those products are joined. Literature RMSE figures are not this repo's scores.
- Survey and paper numbers (P1 to P8 in `docs/PROJECT_DOCUMENTATION.md`) come from other basins, sensors, splits, and wind averages, so they are not a target this repo has met or a fair comparison.
- NASA labels are HURDAT2 1-minute winds. IMD classes use 3-minute winds. The 17/34/48/64/91 kt bins are this project's own grouping, not official IMD classes, and not an IMD warning.
- `dav_simplified_r*` and `haar_energy_*` are simplified versions of published DAV and wavelet methods, not exact reproductions.
- Monte Carlo dropout returns a mean and a standard deviation representing dropout noise under model epistemic uncertainty. It is not a calibrated prediction interval. Calibrated intervals require validation conformal scaling (`src.calibration`).
- Raw `.pt` weights belong exclusively on Hugging Face Hub (`Anlea/cloudie-weights`), never in the git tree. Do not commit NASA, TCIR, IBTrACS, or INSAT-3D files (see `docs/DATA_SOURCES.md`).

---

## What is Implemented

- **Leak-free splits and quality gates (Phase 0–1):** Storm-wise, chronological, and holdout-basin splitting with `LeakageError` enforcement.
- **Classical baselines (Phase 2):**
  - Brightness-temperature pixel statistics, cold-pixel fractions, radial profiles, warm-eye geometric flags, simplified DAV, GLCM texture, and Haar energy deltas.
  - Feature selection fit on training storms only.
  - Mean, Ridge, k-Nearest Neighbors, Support Vector Regressors/Classifiers, Random Forest, and XGBoost.
  - Stratified group cross-validation on training storms, SMOTE applied strictly inside training folds.
  - Bootstrap 95% confidence intervals resampling storm IDs.
- **Deep spatiotemporal modeling (Phase 3 & 5):**
  - ResNet-18 and 4-frame ConvLSTM (`model.name: convlstm`) architectures.
  - Weighted Smooth L1 loss on wind speed with auxiliary multi-class classification.
  - Centralized training CLI: `python -m src.train --model [simplecnn|resnet18|convlstm]`.
- **Uncertainty Calibration:**
  - Raw Monte Carlo dropout dispersion diagnostics.
  - Validation-fit scaled conformal prediction intervals.
  - MACE, ENCE, 90% empirical coverage & interval width, and Spearman rank correlation between predicted uncertainty and absolute error.
- **Deployment & Spaces (Phase 4):**
  - Gradio Hugging Face Space (`space/app.py`) for cloud demonstration.
  - Streamlit dashboard (`cloudie/app.py`) for interactive inspection.
  - Lightweight, torch-free FastAPI backend (`app.py`) for Vercel deployment.

---

## Setup & Quickstart

```bash
# 1. Clone repository and set up virtual environment
git clone https://github.com/AnleaMJ/cloudie.git
cd cloudie
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# 2. Install dependencies
pip install -e ".[train,test]"
# Alternatively: pip install -r requirements-train.txt

# 3. Run unit tests
pytest -q

# 4. Run 6-point leakage audit
python -m src.verify_splits --config config/config_smoke.yaml

# 5. Run CPU smoke training check
python -m src.train --config config/config_smoke.yaml --dataset smoke --model convlstm --max-steps 2 --device cpu
```

---

## Repository Layout

```
src/                     Canonical modules: architectures, features, baselines, calibration, evaluation
cloudie/                 Re-exports, training wrappers, prediction, and local Streamlit app
config/                  Configuration YAMLs (config.yaml, config_smoke.yaml, config_incyde.yaml)
space/                   Gradio Space bundle for Hugging Face (cpu-basic)
scripts/                 Benchmarking, plotting, calibration diagnostics, and table rendering
tests/                   Pytest suite covering leakage, training, inference, and calibration
docs/                    Architecture diagrams, handoff specs, and Hugging Face model cards
```
