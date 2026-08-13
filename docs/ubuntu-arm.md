# Ubuntu ARM (aarch64) Setup Guide

This document outlines the setup process, fixes, and usage instructions for running this project on an **Ubuntu ARM64 (aarch64)** server.

---

## 1. System Environment

- **OS**: Ubuntu Linux (ARM64 / `aarch64`)
- **Python**: `3.12.3`
- **Location**: `~/git/llm/transcribe`

---

## 2. Issues Encountered & Solutions

### A. Original `requirements.txt` (UTF-16LE & CUDA Wheels)
- **Problem**: The original `requirements.txt` file is saved in UTF-16LE encoding and specifies x86_64 CUDA wheels (`torch==2.4.1+cu124`, etc.). On ARM64 Linux, `pip` fails to parse UTF-16LE, and CUDA wheels are not available for ARM CPU architectures.
- **Fix**: To preserve the original `requirements.txt` for x86_64/CUDA environments, an ARM-compatible file named `requirements-arm.txt` was created:
  - Saved in standard UTF-8 format.
  - Stripped `+cu124` suffixes so `pip` installs the official `aarch64` PyTorch wheels.

---

## 3. Virtual Environment Setup & Installation

Follow these steps to set up the virtual environment using `requirements-arm.txt`:

```bash
# 1. Navigate to the project directory
cd ~/git/llm/transcribe

# 2. Create Python virtual environment
python3 -m venv venv

# 3. Activate the virtual environment
source venv/bin/activate

# 4. Upgrade pip & install ARM dependencies
pip install --upgrade pip
pip install -r requirements-arm.txt
```

---

## 4. Environment Verification

To verify that the installation succeeded and core packages load correctly:

```bash
python3 -c "import torch, transformers; print('PyTorch version:', torch.__version__); print('Transformers version:', transformers.__version__)"
```

**Expected Output:**
```text
PyTorch version: 2.4.1
Transformers version: 4.45.0
```

---

## 5. Daily Usage

### Activating the Environment
```bash
cd ~/git/llm/transcribe
source venv/bin/activate
```

### Running the Project
```bash
python3 main.py
```

### Deactivating
```bash
deactivate
```
