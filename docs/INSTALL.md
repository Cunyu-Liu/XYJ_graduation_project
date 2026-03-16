# Installation Guide

## System Requirements

### Minimum Requirements
- Python 3.9+
- 8GB RAM
- 20GB disk space
- CPU-only mode supported

### Recommended Requirements
- Python 3.10+
- CUDA 11.8+ with compatible GPU (RTX 3090/4090 or A100)
- 32GB RAM
- 50GB+ SSD storage
- Linux OS (Ubuntu 20.04+)

## Step-by-Step Installation

### 1. Clone the Repository

```bash
git clone https://github.com/your-org/construction-safety-vlm.git
cd construction-safety-vlm
```

### 2. Create Virtual Environment

Using conda (recommended):
```bash
conda create -n safety-vlm python=3.10
conda activate safety-vlm
```

Using venv:
```bash
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# or
venv\Scripts\activate  # Windows
```

### 3. Install PyTorch

For CUDA 11.8:
```bash
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu118
```

For CUDA 12.1:
```bash
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cu121
```

For CPU only:
```bash
pip install torch==2.1.0 torchvision==0.16.0 --index-url https://download.pytorch.org/whl/cpu
```

### 4. Install Project Dependencies

```bash
pip install -e .
```

Or install from requirements.txt:
```bash
pip install -r requirements.txt
```

### 5. Verify Installation

```bash
# Test imports
python -c "from src.utils.seed import set_seed; set_seed(42); print('✓ Installation successful')"

# Check CUDA availability
python -c "import torch; print(f'CUDA available: {torch.cuda.is_available()}')"
```

## Troubleshooting

### CUDA Version Mismatch

**Problem:** `RuntimeError: CUDA error: no kernel image is available`

**Solution:**
1. Check your CUDA version:
```bash
nvidia-smi
nvcc --version
```

2. Install matching PyTorch version from https://pytorch.org/get-started/locally/

### SSL Certificate Errors

**Problem:** SSL errors during data download

**Solution:**
```bash
export PYTHONHTTPSVERIFY=0
# or
export CURL_CA_BUNDLE=/path/to/ca-certificates.crt
```

### Out of Memory

**Problem:** CUDA out of memory errors

**Solution:**
1. Reduce batch size in config.yaml
2. Enable gradient accumulation
3. Use mixed precision training (AMP)
4. Clear GPU cache: `torch.cuda.empty_cache()`

### Import Errors

**Problem:** `ModuleNotFoundError: No module named 'src'`

**Solution:**
```bash
pip install -e .
# or
export PYTHONPATH="${PYTHONPATH}:$(pwd)"
```

## Docker Installation

Build Docker image:
```bash
docker build -t construction-safety-vlm .
```

Run container:
```bash
docker run --gpus all -p 8000:8000 construction-safety-vlm
```

Run with custom config:
```bash
docker run --gpus all \
  -v /path/to/data:/app/data \
  -v /path/to/config.yaml:/app/config.yaml \
  -p 8000:8000 \
  construction-safety-vlm
```

## Development Installation

For development with additional tools:
```bash
pip install -e ".[dev]"
```

Install pre-commit hooks:
```bash
pre-commit install
```

## Edge Device Installation

### NVIDIA Jetson

1. Install JetPack SDK
2. Install PyTorch for Jetson: https://forums.developer.nvidia.com/t/pytorch-for-jetson/72048
3. Install project with CPU-only dependencies

```bash
pip install -e . --no-deps
pip install numpy scipy scikit-learn
```

## Verification Checklist

- [ ] Python 3.9+ installed
- [ ] PyTorch with CUDA working (if using GPU)
- [ ] All imports successful
- [ ] Can run `set_seed(42)` without errors
- [ ] Data download script works
- [ ] Training script starts without errors

## Getting Help

If you encounter issues not covered here:
1. Check [Troubleshooting](../README.md#troubleshooting) in README
2. Search existing [GitHub Issues](https://github.com/your-org/construction-safety-vlm/issues)
3. Create a new issue with:
   - Error message
   - Python version
   - CUDA version (if applicable)
   - GPU model (if applicable)
