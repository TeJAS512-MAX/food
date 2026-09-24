# Phase 1: SETUP INSTRUCTIONS — Windows + VS Code

## Goal
Create a Python virtual environment and install all CPU-only dependencies for the deepfake detection project.

---

## Prerequisites Checklist

- ✓ Python 3.10+ installed (verified: 3.14.6)
- ✓ VS Code installed
- ✓ Kaggle account (for Phase 2)
- ✓ MongoDB Atlas account (for Phase 5)
- ✓ Project folder: `c:\Users\bhumika\OneDrive\DNN Lab\`

---

## Step-by-Step Setup (Windows PowerShell)

### Step 1: Open PowerShell in Project Root

1. Open **VS Code**
2. Open **Integrated Terminal** (Ctrl+`)
3. Ensure you're in the project directory:
   ```powershell
   cd "c:\Users\bhumika\OneDrive\DNN Lab"
   ```
4. Verify with:
   ```powershell
   pwd
   ```
   Should print: `c:\Users\bhumika\OneDrive\DNN Lab`

---

### Step 2: Create Virtual Environment

Run this command:

```powershell
python -m venv venv
```

**What this does:**
- Creates a folder named `venv/` in your project directory
- Contains isolated Python interpreter and package installation
- Prevents conflicts with other Python projects

**Expected output:**
```
(takes 5-10 seconds)
```

---

### Step 3: Activate Virtual Environment

Run this command:

```powershell
.\venv\Scripts\Activate.ps1
```

**Expected output:**
```
(venv) PS c:\Users\bhumika\OneDrive\DNN Lab>
```

Notice the `(venv)` prefix — this means the virtual environment is **active**.

> **If you get an execution policy error:**
> ```
> cannot be loaded because running scripts is disabled on this system
> ```
> 
> Run this ONCE (will ask for permission):
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```
> Then repeat the `Activate.ps1` command.

---

### Step 4: Upgrade Core Tools

With venv active, run:

```powershell
python -m pip install --upgrade pip setuptools wheel
```

**Why:**
- Ensures pip is latest version
- Avoids installation issues with legacy wheel formats

**Expected output:**
```
Successfully installed pip-X.Y.Z setuptools-X.Y.Z wheel-X.Y.Z
```

---

### Step 5: Install Project Dependencies

Run:

```powershell
pip install -r requirements.txt
```

**What this does:**
- Downloads and installs all packages listed in `requirements.txt`
- CPU-only PyTorch build (~200 MB)
- All supporting libraries (torchvision, OpenCV, FastAPI, etc.)

**⏱️ Time estimate: 3–10 minutes** (depending on internet speed)

**Expected final output:**
```
Successfully installed torch-2.1.2 torchvision-0.16.2 ... (many packages)
```

---

### Step 6: Verify Installation

Run this Python command to test PyTorch and check CPU availability:

```powershell
python -c "import torch; print(f'PyTorch version: {torch.__version__}'); print(f'CUDA available: {torch.cuda.is_available()}'); print(f'Using device: {torch.device(\"cpu\")}'); print('✓ All imports successful')"
```

**Expected output:**
```
PyTorch version: 2.1.2
CUDA available: False
Using device: cpu
✓ All imports successful
```

**Troubleshooting if it fails:**
- Make sure venv is activated (look for `(venv)` prefix)
- Run `pip list` to see installed packages
- If PyTorch is missing, try: `pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu`

---

### Step 7: Verify OpenCV and Other Libraries

Run:

```powershell
python -c "import cv2; import fastapi; import pymongo; import numpy; import sklearn; print('✓ All libraries imported successfully')"
```

**Expected output:**
```
✓ All libraries imported successfully
```

---

## VS Code Python Interpreter Setup

To make VS Code aware of your venv:

1. Press `Ctrl+Shift+P` to open Command Palette
2. Search for and select **"Python: Select Interpreter"**
3. Choose the one showing:
   ```
   ./venv/Scripts/python.exe
   ```
   Or the path containing `venv`

4. You should now see `(venv)` in the VS Code terminal

---

## Daily Workflow

Every time you work on this project:

1. **Open VS Code** in the project folder
2. **Open Integrated Terminal** (Ctrl+`)
3. **Activate venv**:
   ```powershell
   .\venv\Scripts\Activate.ps1
   ```
4. Run Python scripts, notebooks, or API server
5. When done, you can deactivate:
   ```powershell
   deactivate
   ```

---

## Important: .env File

Before Phase 5 (MongoDB), you'll need to create a `.env` file:

1. Copy `.env.example` → `.env`
   ```powershell
   cp .env.example .env
   ```
2. Open `.env` and fill in your MongoDB URI

**NEVER commit `.env` to git — it contains secrets!**

---

## Project Structure After Phase 1

```
DNN Lab/
├── venv/                 ← Virtual environment (do not edit)
├── data/                 ← Will download Kaggle dataset here (Phase 2)
├── models/               ← Will save model checkpoints here (Phase 3)
├── notebooks/            ← Jupyter notebooks (Phase 2–4)
├── api/                  ← FastAPI backend code (Phase 5)
├── frontend/             ← HTML/CSS/JS files (Phase 6)
├── utils/                ← Preprocessing, Grad-CAM, metrics (All phases)
├── requirements.txt      ← Dependency list
├── .env.example          ← Template for .env
├── .env                  ← (Create before Phase 5; keep secret)
├── .gitignore            ← Git ignore rules
└── README.md             ← Project documentation
```

---

## Next Steps

Once you confirm venv is working (Step 6 passes):

1. **Acknowledge Phase 1 is complete** ✓
2. I'll proceed with **Phase 2: Data Pipeline**
   - Download Kaggle "140k Real and Fake Faces" dataset
   - Preprocess: face detection, cropping, resizing
   - Split into train/val/test
   - Create sample visualization

---

## Troubleshooting

| Issue | Solution |
|-------|----------|
| **"python: command not found"** | Python not installed or not in PATH. Download from python.org |
| **"venv already exists"** | Delete `venv/` folder and recreate: `rmdir /s venv` then `python -m venv venv` |
| **"pip: command not found"** | Activate venv first: `.\venv\Scripts\Activate.ps1` |
| **"PyTorch not found"** | Run: `pip install torch==2.1.2 --index-url https://download.pytorch.org/whl/cpu` |
| **Long installation time** | Normal for CPU PyTorch; be patient. Close other apps if needed |

---

## Need Help?

1. Check your Python version: `python --version`
2. Check venv is active (should show `(venv)` in prompt)
3. List installed packages: `pip list`
4. Check for errors: `pip show torch`

---

**Ready for Phase 2?** Confirm that all verification steps (6 & 7) pass, and I'll create the data pipeline! 🚀
