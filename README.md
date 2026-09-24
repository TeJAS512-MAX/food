# Deepfake Image Detection System

> A CNN-based deepfake detector using MobileNetV2, Grad-CAM explainability, and MongoDB logging. Built for CPU-only environments with a FastAPI backend and minimal frontend.

Training, evaluation, and API inference automatically use CUDA when a compatible NVIDIA driver and CUDA-enabled PyTorch are installed; otherwise they fall back to CPU.

## Project Overview

**Problem**: Distinguish real faces from AI-generated/deepfake images using deep neural networks.

**Why it matters**: Deepfakes pose real threats to security, fraud detection, and misinformation prevention.

**Scope**: College major project demonstrating DNN fundamentals, explainability, and end-to-end ML pipeline.

---

## Project Structure

```
deepfake-detector/
├── data/                    # Raw + processed dataset (downloaded from Kaggle)
├── models/                  # Saved model checkpoints (.pt files)
├── notebooks/               # Jupyter notebooks for experimentation
├── api/                     # FastAPI backend + MongoDB integration
│   ├── main.py             # FastAPI app
│   └── mongo_client.py      # MongoDB utilities
├── frontend/                # HTML/CSS/JavaScript frontend
│   ├── index.html          # Main page (upload + history)
│   ├── style.css           # Styling
│   └── app.js              # Frontend logic
├── utils/                   # Helper scripts
│   ├── preprocessing.py     # Data preprocessing, face detection
├── .env                    # (Create this after setup—never commit to git)
└── README.md               # This file
```

---

## Phase 1: Project Setup — COMPLETED ✓

### What was done:
- ✓ Folder structure scaffolded
- ✓ `requirements.txt` created with CPU-only PyTorch 2.1.2 and all pinned versions
- ✓ `.env.example` template created for MongoDB URI and Kaggle API keys
- ✓ This README initiated

### How to set up your environment (Windows + VS Code)

#### Step 1: Create a Python virtual environment

Open **PowerShell** in your project root (`c:\Users\bhumika\OneDrive\DNN Lab\`) and run:

```powershell
python -m venv venv
```

This creates a `venv/` folder. Activation coming next.

#### Step 2: Activate the virtual environment

```powershell
.\venv\Scripts\Activate.ps1
```

You should see `(venv)` at the start of your PowerShell prompt.

> **If you get an execution policy error**, run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Then run the Activate command again.

#### Step 3: Upgrade pip, setuptools, and wheel

```powershell
python -m pip install --upgrade pip setuptools wheel
```

#### Step 4: Install dependencies

```powershell
pip install -r requirements.txt
```

This will take 2–5 minutes. PyTorch CPU build is ~200 MB. **Go grab a coffee** ☕

#### Step 5: Verify installation

```powershell
```

You should see:
```
PyTorch 2.1.2
CPU: cpu
CUDA Available: False

✓ **If all above is green, Phase 1 is ready to go.**

2. Choose the one showing `./venv/Scripts/python.exe`
---

## Remaining Phases

- **Phase 2**: Data pipeline (download Kaggle dataset, preprocessing, train/val/test split)
- **Phase 3**: Baseline model training (MobileNetV2, PyTorch training loop)
- **Phase 4**: Evaluation & explainability (metrics, Grad-CAM, generalization test)
- **Phase 5**: Backend API with MongoDB (FastAPI endpoints, prediction logging)
- **Phase 6**: Frontend UI (image upload, prediction history)
- **Phase 7**: Documentation & viva prep (results, limitations, Q&A)

---
## Key Design Decisions (CPU-Only)

| Decision | Rationale |
|----------|-----------|
| **MobileNetV2 backbone** | Lightweight (~3.5M params), optimized for mobile/CPU inference, proven on ImageNet |
| **128×128 or 160×160 images** | Reduces memory footprint; real/fake patterns detectable at small resolution |
| **3–5k image subset** | Full 140k dataset would require ~4–8 hrs per epoch on CPU; subset trains in ~20–30 min/epoch |
| **Batch size = 32** | Balances gradient stability vs. memory; CPU can handle 32 without OOM on small images |
| **Frozen base + fine-tuned head** | Leverage ImageNet pretraining; freeze early layers to reduce backprop cost |
| **No data augmentation** | CPU training is already slow; skip aggressive augmentation for quick baseline |

---

## Phase 2: Data Pipeline

The pipeline uses a balanced 4,000-image subset by default: 2,000 real and 2,000 fake images. Haar Cascade face detection, `128x128` images, and a 70/15/15 split keep preprocessing and later CPU training practical.

### 1. Configure Kaggle

The Kaggle CLI is included in `requirements.txt`. Install it in the supported environment:

```powershell
.\venv311\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

From Kaggle, open **Settings -> API -> Create New Token**. Place the downloaded `kaggle.json` at:

```text
C:\Users\<your-windows-user>\.kaggle\kaggle.json
```

Alternatively, set `KAGGLE_USERNAME` and `KAGGLE_KEY` in the terminal. Do not commit either credential.

### 2. Download the dataset

From the project root:

```powershell
python utils\download_dataset.py
```

This downloads `xhlulu/140k-real-and-fake-faces` and extracts it into `data/raw/`. The script expects extracted image folders named `real` and `fake`, including when they are nested below the dataset root.

### 3. Preprocess and split

```powershell
python utils\preprocess_dataset.py --images-per-class 2000 --image-size 128
```

The output is:

```text
data/processed/
├── train/real, train/fake
├── val/real, val/fake
└── test/real, test/fake
```

Use `--images-per-class 1500` for a faster first run. The script validates and crops faces before splitting, so failed detections cannot make the classes imbalanced. It uses a fixed seed, crops the largest detected face with a small margin, and writes exact counts plus skipped-file reasons to `data/processed/manifest.json`. If rebuilding an existing output, add `--overwrite`.

### CPU design choices

- `128x128` reduces convolution cost and RAM compared with the usual `224x224` input.
- 4,000 total images is enough for a meaningful college baseline while remaining manageable locally.
- Haar Cascade is lighter than MTCNN and does not require a second neural network.
- Images are stored as JPEG folders because `torchvision.datasets.ImageFolder` can load them directly in Phase 3.

After preprocessing completes, inspect the counts under `data/processed/` and confirm that you are ready for Phase 3.

## Phase 3: Train

```powershell
python utils\train.py --epochs 8 --batch-size 16
```

The default is intentionally conservative for CPU: frozen MobileNetV2 features, a trainable two-class head, batch size 16, and early stopping. The best checkpoint is saved to `models/best_model.pt`.

## Phase 4: Evaluate and Explain

```powershell
python utils\evaluate.py
```

This writes `results/metrics.json`, `confusion_matrix.png`, `roc_curve.png`, and `metrics_summary.png`. A useful generalization experiment is to prepare another real/fake ImageFolder dataset and run:

```powershell
python utils\generalization.py --second-test data\other_dataset\test
```

Different generators, compression, lighting, and image sources can reduce performance. This is an important limitation to report: a high in-domain score does not prove reliable detection of every future generator.

## Phase 5: API and MongoDB

Copy the environment template and replace the placeholder URI:

```powershell
Copy-Item .env.example .env
uvicorn api.main:app --reload
```

Open `http://127.0.0.1:8001/docs`. Without MongoDB credentials, predictions still work but are not persisted. For Atlas, create a free M0 cluster, create a database user, add your IP under **Network Access**, choose **Connect -> Drivers -> Python**, and put the resulting URI in `.env` with the password URL-encoded.

## Phase 6: Frontend

With the API running, serve the frontend from the project root in another terminal:

```powershell
python -m http.server 5500 --directory frontend
```

Open `http://127.0.0.1:8001`. The page sends uploads to `/predict`, displays the verdict and Grad-CAM image, and refreshes `/history`.

## Viva Notes

- **Why MobileNetV2?** It is lightweight, pretrained, and practical for CPU inference.
- **Why Grad-CAM?** It uses gradients from a convolutional layer to show influential image regions; it explains focus, not proof of causality.
- **Why is deepfake detection difficult?** Generators evolve, images are compressed, and models can learn dataset artifacts instead of manipulation evidence.
- **Why face cropping?** It reduces background shortcuts and concentrates the input on the region being classified.
- **What is the main limitation?** This educational baseline is trained on a small, single-source subset and may not generalize to unseen generators.
- **What does CPU constrain?** Resolution, subset size, batch size, and tuning budget. A larger experiment can be moved to Colab, but the local demo remains CPU-compatible.

