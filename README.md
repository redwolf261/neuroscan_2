<div align="center">

# 🧠 NeuroScan 3D
## Clinical 3D Brain Tumor Segmentation &amp; Marginal Recovery Decomposition (MRD)

<img src="ground_truth_reference/case_01_BraTS-GLI-00404-000_hyper_enhancing_satellites_slice_93.png" alt="NeuroScan 3D BraTS segmentation vs ground truth comparison" width="900" />

[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch CUDA AMP](https://img.shields.io/badge/PyTorch-CUDA%20AMP-red.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/Backend-FastAPI-009688.svg)](https://fastapi.tiangolo.com/)
[![BraTS 2023](https://img.shields.io/badge/Dataset-BraTS%202023%20GLI-purple.svg)](https://www.synapse.org/brats)

**Full-Resolution 3D Multimodal MRI Segmentation (`ET` · `TC` · `WT`) with Evidential Uncertainty &amp; Preregistered Small-Lesion Recovery**

[Highlights](#-highlights) • [Architecture](#-architecture) • [Performance](#-performance-metrics) • [Research Rigor](#-research-rigor--falsification) • [Evolution](#-evolution-from-neuroscan-v1) • [Setup &amp; Docs](#neuroscan-3d)

</div>

---

## 📋 Table of Contents

- [Overview &amp; Highlights](#-overview--highlights)
- [Key Technical Features](#-key-technical-features)
- [Architecture](#-architecture)
- [Performance Metrics](#-performance-metrics)
- [Research Rigor &amp; Falsification](#-research-rigor--falsification)
- [Evolution from NeuroScan v1](#-evolution-from-neuroscan-v1)
- [Original Technical Reference &amp; Local Setup](#neuroscan-3d)

---

## 🎯 Overview &amp; Highlights

**NeuroScan 3D** is an end-to-end medical imaging research and clinical inference system for **3D volumetric brain tumor segmentation** on **BraTS 2023 GLI** (multimodal `T1c`, `T1n`, `T2f`, `T2w` NIfTI scans). It replaces 2.5D center-slice pipelines with native `128×128×128` sliding-window 3D inference (`UNet3D_v5` + `AttentionGate3D` + deep supervision) and introduces **Marginal Recovery Decomposition (MRD)** to recover small missed Enhancing Tumor (`G1`, `<200` voxels) satellites.

### 🌟 Highlights

- **0.9119 WT · 0.8481 TC · 0.8191 ET Dice** on BraTS 2023 GLI validation (`n=125`, `UNet3D_v5`)
- **18/18 (100%) Detection &amp; 17/18 (94.4%) Classification Accuracy** on the curated multimodal clinical API benchmark (`WT Dice = 0.9326`)
- **+16.67% Small-Lesion (`G1`) Recovery** (`27/162` vs. `0/162` baseline) with lower boundary error (`HD95: 3.44 → 3.09`) on locked test (`E293`)
- **Statistically Significant External Generalization** on **BraTS-SSA**: **+0.0217 ET Dice** (`p = 6.14 × 10⁻⁸`) and `13.21%` `G1` recovery (`7/53`)
- **Real-Time GPU Inference**: **1.38–1.78s** per full 3D multimodal volume via FastAPI + PyTorch CUDA AMP (`0.40–0.61s` single-modality)
- **Falsification-First Science**: 4 competing geometric hypotheses (`E186.1`, `E204–E215`) were rigorously tested and killed before freezing MRD

---

## ✨ Key Technical Features

### 🔬 Deep Learning &amp; Research
- **Full 3D Multimodal Processing**: Processes 4-channel brain MRI (`t1c`, `t1n`, `t2f`, `t2w`) with brain-only nonzero z-score normalization and `128³` Hanning-blended sliding windows (`stride=80`).
- **UNet3D_v5 Architecture**: Combines `AttentionGate3D` on the `enc1` skip connection, non-detached deep supervision (`aux_head2`, `aux_head3`), a detached `boundary_head`, and dual segmentation / evidential Beta uncertainty heads.
- **Marginal Recovery Decomposition (MRD)**: Fits a linear readout `R_φ(x)` directly on frozen 32-dim `dec1` features using an odds-normalized residual target `T_MRD(y, p) = clip((y − p) / (1 − p + ε), 0, 1)` to recover missed small `ET` lesions without distorting large-lesion predictions.
- **Hybrid Evidential Loss**: Combines `FocalTverskyLoss` (`α=0.5, β=0.5, γ=4/3`) with `EvidentialBetaLoss` (expected BCE + KL penalty on wrong-class evidence).

### ⚡ Production &amp; Clinical Engineering
- **FastAPI + PyTorch CUDA AMP Backend**: Serves real-time inference, multi-planar PNG slices (`axial`, `coronal`, `sagittal`), and discrete multi-label `.nii.gz` exports.
- **Interactive Clinical Frontend**: Drag-and-drop single- or multi-modal NIfTI upload, synchronized MRI vs. overlay viewer, live `AI Segmentation` / `Ground Truth Reference` toggle, and automatic Dice scoring.
- **Automated End-to-End Verification**: Reproducible 18-case multimodal and single-modality API benchmark suites (`test_multimodal_all_cases.py`, `test_each_and_every_case.py`).

---

## 🏗️ Architecture

### UNet3D_v5 + Marginal Recovery Decomposition (MRD)

```text
Input: 4-Channel BraTS 3D MRI (T1c, T1n, T2f, T2w)
   ↓
Brain-Only Nonzero Z-Score Normalization + 128×128×128 Sliding Window (stride=80, Hanning blend)
   ↓
┌──────────────────────────────────────────────────────────┐
│  3D U-Net Encoder (32 → 64 → 128 → 256 Bottleneck)       │
│  - Conv3d + BatchNorm3d + ReLU blocks                    │
│  - AttentionGate3D (gate=bottleneck, skip=enc1)          │
└──────────────────────────────────────────────────────────┘
   ↓
┌──────────────────────────────────────────────────────────┐
│  3D Decoder + Multi-Task Heads                           │
│  - ConvTranspose3d upsampling (128 → 64 → 32 dec1)       │
│  - Deep supervision: aux_head3 (dec3), aux_head2 (dec2)  │
│  - Detached boundary_head + Evidential Beta head (α, β)  │
└──────────────────────────────────────────────────────────┘
   ↓
┌──────────────────────────────────────────────────────────┐
│  Marginal Recovery Decomposition (MRD Readout)           │
│  - Frozen 32-dim dec1 features → linear readout R_φ(x)   │
│  - Target: T_MRD = clip((y - p) / (1 - p + ε), 0, 1)     │
│  - Independent recovery channel for small G1 lesions     │
└──────────────────────────────────────────────────────────┘
   ↓
Output: 3D ET / TC / WT Segmentation + Uncertainty + .nii.gz Export
```

---

## 📈 Performance Metrics

### 1. BraTS 2023 GLI Validation (`E130`, `n=125` subjects)

| Sub-region | Mean Dice | Clinical Meaning |
| :--- | :---: | :--- |
| **Whole Tumor (WT)** | **0.9119** | `{1, 2, 3}` — Complete edema + core extent |
| **Tumor Core (TC)** | **0.8481** | `{1, 3}` — Necrotic + enhancing core |
| **Enhancing Tumor (ET)** | **0.8191** | `{3}` — Active contrast-enhancing tumor |

### 2. Locked Test &amp; External Generalization

| Evaluation Suite | Model / Method | ET Mean Dice | Global Pooled Dice | Mean HD95 | G1 Small-Lesion Recovery |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **BraTS Locked Test (`E293`, `n=125`)** | `B0` Production Base | 0.8161 | 0.8828 | 3.4443 | `0 / 162` (0.00%) |
| **BraTS Locked Test (`E293`, `n=125`)** | **`B2` Hierarchical Core** | **0.8227** | **0.8877** | 3.2098 | `20 / 162` (12.35%, `0.0` FP/subj) |
| **BraTS Locked Test (`E293`, `n=125`)** | **`B3` Integrated (MRD)** | 0.8224 | 0.8874 | **3.0880** | **`27 / 162` (16.67%)** |
| **BraTS-SSA External (`53` G1 lesions)** | `B0` Production Base | 0.7536 | 0.8198 | — | `0 / 53` (0.00%) |
| **BraTS-SSA External (`53` G1 lesions)** | **`B3` Calib + MRD** | **0.7753 (+0.0217)** | **0.8388** | — | **`7 / 53` (13.21%)** |

> **Statistical Significance (BraTS-SSA):** `+0.0217` ET Dice gain over `B0`, `p = 6.14 × 10⁻⁸`.  
> **Ensemble Audit (`E294`, `n=125`, `1,576` G1 components):** Single best (`B1`: 3-class mean Dice `0.8588`, `39.66%` G1 recovery) outperformed the 5-seed ensemble (`B4`: `0.8483`, `31.92%`).

### 3. Curated 18-Case End-to-End Web API Benchmark

| Mode | Detection Acc. | Classification Acc. | ET Dice | TC Dice | WT Dice | Latency (post-warmup) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Multi-Modal (`FLAIR + T1ce + T2w`)** | **18/18 (100%)** | **17/18 (94.4%)** | **0.6078\*** | **0.6522\*** | **0.9326** | **1.38–1.78 s** |
| **Single-Modality (`T1ce` only)** | 17/18 (94.4%) | — | 0.4994 | 0.4920 | 0.2782 | 0.40–0.61 s |

<sub>*Cases 07–09 are non-enhancing / trace LGG (`gt_et_cm3 ≤ 0.02`), contributing `0.0` ET/TC Dice while maintaining `0.9220–0.9327` WT Dice.</sub>

---

## 🔬 Research Rigor &amp; Falsification

Rather than cherry-picking positive results, every candidate mechanism in `novelty/pairwise_evidence_geometry/` was evaluated against **preregistered falsification and reactivity controls**:

| Hypothesis / Branch | Outcome | Key Finding |
| :--- | :---: | :--- |
| Spatial Permutation (`E186.1`) | ❌ Killed | Failed preregistered reactivity control |
| Hamiltonian / SPA Curvature (`E204–E207`) | ❌ Killed | Curvature signal did not generalize beyond noise |
| HRS-Lite Proposal (`E211–E212`) | ❌ Killed | No selective gain on missed `G1` lesions |
| Relative Evidence Readout (`E213–E215`) | ❌ Killed | Redundant with base probability calibration |
| Algebraic `p + (1−p)R_φ` Fusion (`E282`) | ❌ Falsified | Collapsed `G1` recovery to `0.0%` at FP budgets 100/500/1000 |
| **MRD Linear Readout (`E281–E293`)** | ✅ **Validated** | `16.67%` `G1` recovery on locked test &amp; `13.21%` on BraTS-SSA |

---

## 🔄 Evolution from NeuroScan v1

| Dimension | NeuroScan v1 (`legacy/`, 2.5D MS) | **NeuroScan 3D (`neuroscan_2`)** |
| :--- | :--- | :--- |
| **Task / Dataset** | Pediatric MS (`PediMS`, 45 patients) | Brain Tumor (`BraTS 2023 GLI` + `BraTS-SSA`) |
| **Spatial Context** | Resampled `64³`, center-slice supervision | Native-res `128³` 3D sliding-window patches |
| **Architecture** | `HybridMiniSwin2D5_CBAM` (`topk` selector) | `UNet3D_v5` (`AttentionGate3D` + Deep Supervision) |
| **Key Novelty** | 2.5D MAE + Evidential Beta heads | **MRD** small-lesion recovery (`p = 6.14 × 10⁻⁸`) |
| **Serving Stack** | Flask + React + Docker | **FastAPI + PyTorch CUDA AMP** + Single-File UI |

---

# NeuroScan 3D

Clinical 3D brain tumor detection and multi-compartment segmentation suite built around **`UNet3D_v5`** with **Marginal Recovery Decomposition (MRD)**, a FastAPI CUDA inference backend, and an interactive web frontend.

---

## Key Features

- **3D Volumetric Segmentation**: Segments Enhancing Tumor (**ET**), Tumor Core (**TC**), and Whole Tumor (**WT**) from BraTS-format NIfTI scans (`.nii` / `.nii.gz`).
- **Clinical Web Interface** ([`webapp/frontend/index.html`](webapp/frontend/index.html)):
  - Single-modality rapid screening and multi-modal examination upload modes.
  - Interactive axial slice viewer with synchronized Original MRI vs. Segmentation overlay.
  - Live **`AI Segmentation` / `Ground Truth Reference`** toggle with automatic Dice score matching for curated test cases.
  - Direct segmented NIfTI mask export (`.nii.gz`).
- **GPU-Accelerated Backend** ([`webapp/backend/`](webapp/backend)):
  - FastAPI service wrapping [`NeuroScanEngine`](webapp/backend/inference_engine.py) using PyTorch CUDA inference.
- **Curated 18-Case Evaluation Suite**:
  - Covers hyper-enhancing satellites, cavitary necrosis, diffuse non-enhancing infiltration, small focal lesions, massive hemispheric burdens, and standard BraTS benchmarks ([`ground_truth_reference/GROUND_TRUTH_BENCHMARK_REPORT.md`](ground_truth_reference/GROUND_TRUTH_BENCHMARK_REPORT.md)).

---

## Repository Structure

```text
Neuroscan_final/
├── neuroscan_3d_v5.py              # Active UNet3D_v5 model architecture
├── neuroscan_3d_fixed.py           # Prior baseline 3D architectures
├── neuroscan_3d_v2.py
├── neuroscan_3d_v3.py
├── run_webapp.py                   # Web application launcher (port 8000)
├── webapp/
│   ├── backend/
│   │   ├── app.py                  # FastAPI routes & NIfTI export
│   │   └── inference_engine.py     # Model loading, preprocessing, slicing & metrics
│   └── frontend/
│       └── index.html              # Clinical diagnostic web UI
├── Dataset/                        # BraTS 2023 dataset loaders & cache utilities
├── experiments/                    # Training configs (E131 UNet3D_v5 checkpoints excluded via .gitignore)
├── experiments_docs/               # Diagnostic & ablation logs
├── novelty/                        # Pairwise evidence geometry & MRD analysis
├── research_infra_docs/            # Phase 1-8 audits and mathematical specifications
├── ground_truth_reference/         # 3-panel comparison PNGs, metrics JSON & benchmark report
├── tools_benchmark_extensive.py    # 18-case benchmark & report generator
├── test_each_and_every_case.py     # End-to-end API verification script
└── legacy/                         # Archived 2.5D MS detector code & React frontend
```

---

## Local Recreation (From GitHub + Google Drive Backup)

Large binary weights and NIfTI MRI scans are excluded from Git via `.gitignore` and stored in Google Drive. To recreate the full working environment on a new machine:

### 1. Clone the Repository
```bat
git clone https://github.com/redwolf261/neuroscan_2.git Neuroscan_final
cd /d Neuroscan_final
```

### 2. Create a Python Environment & Install Dependencies
```bat
python -m venv venv
venv\Scripts\activate
pip install torch fastapi uvicorn nibabel numpy scipy pillow requests python-multipart
```
> **GPU Support:** Install the CUDA-enabled PyTorch wheel from [pytorch.org](https://pytorch.org/get-started/locally/) for NVIDIA GPU acceleration.

### 3. Restore Binary Artifacts from Google Drive
Download your backed-up weights and MRI test data from Google Drive and place them at these exact paths:
- **Model checkpoint:** `experiments/exp_e12_eggo_m/e131/runs/E131_v5control_seed0/checkpoints/best.pth` (`67.4 MB`)
- **MRD readout cache:** `novelty/pairwise_evidence_geometry/E290_mrd_cache.pt` (`3.8 KB`)
- **Single-modality test scans (`test/`):** 18 `*_T1ce.nii.gz` files
- **Multi-modal test scans (`test_multimodal/`):** 18 case folders, each containing `<case>_FLAIR.nii.gz`, `<case>_T1ce.nii.gz`, and `<case>_T2w.nii.gz`
- **Ground truth masks (`ground_truth_reference/`):** 18 `*_GROUND_TRUTH.nii.gz` files (the PNGs, JSON, and benchmark report are already in GitHub)

<details>
<summary>Exact Google Drive Backup File Inventory (click to expand)</summary>

**Model Weights & Cache:**
- `experiments/exp_e12_eggo_m/e131/runs/E131_v5control_seed0/checkpoints/best.pth`
- `novelty/pairwise_evidence_geometry/E290_mrd_cache.pt`

**18 Curated Cases (present in `test/<case>_T1ce.nii.gz`, `test_multimodal/<case>/{<case>_FLAIR.nii.gz, <case>_T1ce.nii.gz, <case>_T2w.nii.gz}`, and `ground_truth_reference/<case>_GROUND_TRUTH.nii.gz`):**
1. `case_01_BraTS-GLI-00404-000_hyper_enhancing_satellites`
2. `case_02_BraTS-GLI-00444-000_hyper_enhancing_multilobular`
3. `case_03_BraTS-GLI-00210-000_hyper_enhancing_focal`
4. `case_04_BraTS-GLI-00366-000_cavitary_necrotic_massive`
5. `case_05_BraTS-GLI-00134-000_cavitary_necrotic_central`
6. `case_06_BraTS-GLI-01021-000_cavitary_necrotic_glioblastoma`
7. `case_07_BraTS-GLI-00017-001_infiltrative_non_enhancing`
8. `case_08_BraTS-GLI-00048-001_infiltrative_low_grade_edema`
9. `case_09_BraTS-GLI-00412-000_infiltrative_trace_enhancing`
10. `case_10_BraTS-GLI-00285-000_small_focal_early`
11. `case_11_BraTS-GLI-00380-000_small_focal_minimal_edema`
12. `case_12_BraTS-GLI-00299-000_small_focal_peripheral`
13. `case_13_BraTS-GLI-00060-000_massive_hemispheric_edema`
14. `case_14_BraTS-GLI-00095-001_massive_bilateral_extension`
15. `case_15_BraTS-GLI-00000-000_benchmark_standard_glioma`
16. `case_16_BraTS-GLI-00002-000_benchmark_moderate_core`
17. `case_17_BraTS-GLI-00003-000_benchmark_deep_frontal`
18. `case_18_BraTS-GLI-00005-000_benchmark_parietal_lesion`

</details>

### 4. Run the Web Application
```bat
python run_webapp.py
```
Open **`http://127.0.0.1:8000`** in your browser and drag-and-drop any `.nii` or `.nii.gz` MRI scan (single-modality or multi-modal).

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/` | Serves the clinical web frontend |
| `GET` | `/api/status` | Returns CUDA/device status and loaded model state |
| `GET` | `/api/demo_cases` | Lists pre-configured BraTS demo subjects |
| `POST` | `/api/predict/demo/{subject_id}` | Runs inference on a cached demo subject |
| `POST` | `/api/predict/upload` | Runs 3D inference on uploaded `.nii` / `.nii.gz` files |
| `GET` | `/api/slice` | Returns Base64 PNG slice (`axial`, `coronal`, `sagittal`; `b0`, `b3`, `gt`) |
| `GET` | `/api/export` | Downloads the predicted multi-label segmentation as `.nii.gz` |

---

## Verification

With the web server running on port `8000` (or in one command using `start /b python run_webapp.py`), run the end-to-end API test suites:
```bat
:: Multi-modal 18-case evaluation (FLAIR + T1ce + T2w)
python test_multimodal_all_cases.py

:: Single-modality 18-case evaluation (T1ce)
python test_each_and_every_case.py
python print_summary.py
```
