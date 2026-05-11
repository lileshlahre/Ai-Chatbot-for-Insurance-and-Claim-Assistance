# LIC RAG System - Windows Setup Guide

Complete step-by-step guide to run the LIC RAG System on Windows with UTF-8 support.

---

## Prerequisites

- **Windows 10/11** (64-bit)
- **Python 3.10 or 3.11** (recommended: 3.11)
- **Git** (optional, for cloning)
- **NVIDIA GPU** with CUDA support (optional, for faster inference)
- **~20GB disk space** for models

---

## Step 1: Enable UTF-8 Support (CRITICAL)

Windows has issues with UTF-8 encoded files containing emojis. Fix this FIRST:

### Option A: Set System-Wide UTF-8 (Recommended)
1. Open **Settings** → **Time & Language** → **Language & Region**
2. Click **Administrative language settings**
3. Click **Change system locale...**
4. Check ✅ **Beta: Use Unicode UTF-8 for worldwide language support**
5. **Restart your computer**

### Option B: Set Environment Variable (Per-Session)
Open PowerShell as Administrator and run:
```powershell
# Add to your PowerShell profile for persistence
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUTF8 = "1"
$env:PYTHONIOENCODING = "utf-8"
```

### Option C: Set via System Environment Variables (Permanent)
1. Open **System Properties** → **Advanced** → **Environment Variables**
2. Add these **System variables**:
   - `PYTHONUTF8` = `1`
   - `PYTHONIOENCODING` = `utf-8`

---

## Step 2: Install Python

Download Python 3.11 from https://www.python.org/downloads/

**IMPORTANT during installation:**
- ✅ Check "Add Python to PATH"
- ✅ Check "Install pip"

Verify installation:
```cmd
python --version
pip --version
```

---

## Step 3: Create Virtual Environment

```cmd
cd C:\Users\YourName\Desktop\LIC_RAG_System

:: Create virtual environment
python -m venv venv

:: Activate it
venv\Scripts\activate
```

---

## Step 4: Install PyTorch (FIRST!)

Choose ONE option based on your hardware:

### For NVIDIA GPU (CUDA 12.4):
```cmd
pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu124
```

### For NVIDIA GPU (CUDA 12.8):
```cmd
pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cu128
```

### For CPU Only (No GPU):
```cmd
pip install torch==2.9.1 torchvision==0.24.1 torchaudio==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

Verify PyTorch:
```cmd
python -c "import torch; print(f'PyTorch: {torch.__version__}'); print(f'CUDA: {torch.cuda.is_available()}')"
```

---

## Step 5: Install All Dependencies

```cmd
pip install -r win_require.txt
```

If you encounter errors, try upgrading pip first:
```cmd
python -m pip install --upgrade pip setuptools wheel
```

---

## Step 6: Download NLTK Data

```cmd
python -c "import nltk; nltk.download('punkt'); nltk.download('punkt_tab')"
```

---

## Step 7: Download ML Models

Run the model downloader script:
```cmd
python download_models.py
```

This downloads:
- **Qwen/Qwen2.5-3B-Instruct** (~6GB) - LLM
- **openai/whisper-medium** (~3GB) - ASR
- **facebook/hf-seamless-m4t-medium** (~4GB) - TTS/Translation
- **BAAI/bge-m3** (~2GB) - Embeddings
- **BAAI/bge-reranker-v2-m3** (~1GB) - Reranker

**First run takes 30-60 minutes depending on internet speed.**

---

## Step 8: Fix JSON Files (If UTF-8 Errors Persist)

If you still get encoding errors, re-save JSON files with UTF-8:

```python
# Run this script once: fix_encoding.py
import json
import os

files_to_fix = [
    'index.json',
    'policy_spec.json',
    'rag_knowledge_base.json',
    'kg/lic_kg_triples.json'
]

for filepath in files_to_fix:
    if os.path.exists(filepath):
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
            with open(filepath, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"Fixed: {filepath}")
        except Exception as e:
            print(f"Error with {filepath}: {e}")
```

Save as `fix_encoding.py` and run:
```cmd
python fix_encoding.py
```

---

## Step 9: Run the Application

```cmd
python app.py
```

Expected output:
```
[OK] Menu system loaded: 4 categories, 22 policies
[OK] Database tables created successfully
[LOADING] Loading Models...
[INIT] Initializing RAG Engine...
✅ Loaded cached embeddings for 953 chunks (hash: a1b2c3d4)
[INFO] Self-RAG initialized
* Running on http://127.0.0.1:5000
```

Open browser: http://localhost:5000

---

## Step 10: Run Tests (Optional)

In a second terminal (while app.py is running):
```cmd
venv\Scripts\activate
python testframework.py
```

---

## Troubleshooting

### Error: `UnicodeDecodeError`
- Run Step 1 (UTF-8 support) and restart computer
- Run Step 8 (fix JSON encoding)

### Error: `ModuleNotFoundError: No module named 'torch'`
- Make sure venv is activated: `venv\Scripts\activate`
- Reinstall PyTorch (Step 4)

### Error: `CUDA out of memory`
- Use CPU version of PyTorch
- Or reduce batch sizes in `rag_engine.py`

### Error: `huggingface_hub cache symlinks`
This is a warning, not an error. To fix:
1. Enable Developer Mode in Windows Settings
2. Or ignore the warning (system still works)

### Slow Model Loading
- First run downloads models (~15GB total)
- Subsequent runs use cache in `~/.cache/huggingface/`

---

## Quick Reference

| Command | Description |
|---------|-------------|
| `venv\Scripts\activate` | Activate virtual environment |
| `python app.py` | Start the application |
| `python download_models.py` | Download/verify all models |
| `python testframework.py` | Run test suite |
| `deactivate` | Exit virtual environment |

---

## Hardware Requirements

| Component | Minimum | Recommended |
|-----------|---------|-------------|
| RAM | 16GB | 32GB |
| GPU VRAM | 8GB | 12GB+ |
| Disk | 20GB | 50GB |
| CPU | 4 cores | 8+ cores |

---

## Files Created During Setup

- `venv/` - Virtual environment
- `embeddings_cache.pt` - Cached embeddings (auto-generated)
- `faiss_index.bin` - FAISS vector index (auto-generated)
- `lic_chatbot.db` - SQLite database (auto-generated)

---

*Last Updated: 2026-01-05*
