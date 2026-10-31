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
