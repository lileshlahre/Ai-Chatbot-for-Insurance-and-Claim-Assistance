# LIC RAG System - Installation and Run Guide

This document provides step-by-step instructions on how to install and run the LIC RAG System from scratch, including setting up a new virtual environment and installing all necessary dependencies.

## 1. Prerequisites

Before you begin, ensure you have the following installed on your system:

*   **Python 3.8 or higher**: [Download Python](https://www.python.org/downloads/)
*   **Git**: [Download Git](https://git-scm.com/downloads)
*   **Rust**: Required for compiling some high-performance Python extensions (like `tokenizers` and `safetensors`).

### Installing Rust (Required)

Some dependencies (e.g., `transformers`, `tokenizers`) may require Rust to compile from source if pre-built wheels are not available for your platform.

**Linux / macOS:**
Open your terminal and run:
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
```
Follow the on-screen instructions (usually just press `1` to proceed with default installation).
After installation, restart your terminal or run:
```bash
source $HOME/.cargo/env
```

**Windows:**
Download and run the `rustup-init.exe` installer from [rustup.rs](https://rustup.rs/).

---

## 2. Project Setup

### Step 1: Clone the Repository
If you haven't already, clone the project repository to your local machine:
```bash
git clone <repository_url>
cd LIC_RAG_System
```

### Step 2: Create a Virtual Environment
It is highly recommended to use a virtual environment to manage dependencies and avoid conflicts.

**Linux / macOS:**
```bash
# Create a new virtual environment named 'venv'
python3 -m venv venv

# Activate the virtual environment
source venv/bin/activate
```

**Windows:**
```bash
# Create a new virtual environment named 'venv'
python -m venv venv

# Activate the virtual environment
venv\Scripts\activate
```

*You should see `(venv)` appear at the start of your terminal prompt.*

---

## 3. Installing Dependencies

With your virtual environment activated, install the required Python packages.

### Step 1: Upgrade pip
Ensure you have the latest version of pip:
```bash
pip install --upgrade pip
```

### Step 2: Install Project Requirements
Install the core dependencies listed in `requirements.txt`:
```bash
pip install -r requirements.txt
```

### Step 3: Install Additional NLP Models
The system requires specific models for Natural Language Processing (NLP).

1.  **Install spaCy and download the English model:**
    (Note: While the core engine primarily uses NLTK, spaCy is listed in the documentation and may be used for specific extraction tasks.)
    ```bash
    pip install spacy
    python -m spacy download en_core_web_sm
    ```

2.  **Download NLTK Data:**
    The system will attempt to download this automatically, but you can pre-install it to avoid runtime delays:
    ```bash
    python -m nltk.downloader punkt
    ```

---

## 4. Running the System

### Start the Application
Once all dependencies are installed, you can start the Flask application:

```bash
python app.py
```

*   The server will start, typically on `http://localhost:5000`.
*   You should see initialization logs for the RAG Engine, Hybrid ASR, and other components.

### Initial Setup (First Run)
If this is the first time you are running the system, it may take a few minutes to:
1.  Download the embedding models (`BAAI/bge-m3`) and LLM (`Qwen/Qwen2.5`).
2.  Build the vector index from the documents in the `docs/` folder.

If you need to rebuild the index manually, you can run:
```bash
python rebuild_enhanced_index.py
```

---

## 5. Troubleshooting

### Common Issues

**1. `error: command 'cargo' failed` during pip install**
*   **Cause:** Rust is not installed or not in your PATH.
*   **Solution:** Install Rust using the instructions in Section 1, and ensure you've restarted your terminal or sourced the env file.

**2. `ModuleNotFoundError: No module named 'spacy'`**
*   **Cause:** spaCy was not installed.
*   **Solution:** Run `pip install spacy` and then `python -m spacy download en_core_web_sm`.

**3. `OSError: [E050] Can't find model 'en_core_web_sm'`**
*   **Cause:** The spaCy model was not downloaded.
*   **Solution:** Run `python -m spacy download en_core_web_sm`.

**4. CUDA / GPU Issues**
*   If you have a GPU but Torch is not using it, ensure you installed the correct version of PyTorch for your CUDA version. Visit [pytorch.org](https://pytorch.org/get-started/locally/) for the specific command.
*   Example for CUDA 11.8:
    ```bash
    pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
    ```
