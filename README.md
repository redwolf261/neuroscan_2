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
- **Model checkpoint:** `experiments/exp_e12_eggo_m/e131/runs/E131_v5control_seed0/checkpoints/best.pth`
- **MRD readout cache:** `novelty/pairwise_evidence_geometry/E290_mrd_cache.pt`
- **Single-modality test scans:** `test/` (`*.nii.gz`)
- **Multi-modal test scans:** `test_multimodal/` (`case_XX_*/` containing `*_FLAIR.nii.gz`, `*_T1ce.nii.gz`, `*_T2w.nii.gz`)
- **Ground truth masks (for comparison/testing):** `ground_truth_reference/*.nii.gz`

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
