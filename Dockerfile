# Construction Safety VLM - Docker Image
# Multi-stage build for production deployment

# =============================================================================
# Stage 1: Builder
# =============================================================================
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime as builder

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y \
    git \
    wget \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Install package in editable mode
RUN pip install -e . --no-cache-dir

# Download data (if needed for the image)
# RUN python src/data/download_data.py --data_dir ./data/raw

# =============================================================================
# Stage 2: Runtime
# =============================================================================
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime as runtime

WORKDIR /app

# Install runtime dependencies only
RUN apt-get update && apt-get install -y \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copy installed packages from builder
COPY --from=builder /opt/conda /opt/conda

# Copy application code
COPY --from=builder /app /app

# Set environment variables
ENV PYTHONPATH=/app
ENV CUDA_VISIBLE_DEVICES=0
ENV PYTHONUNBUFFERED=1

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python -c "import requests; requests.get('http://localhost:8000/health')" || exit 1

# Expose API port
EXPOSE 8000

# Default command: run training
CMD ["bash", "scripts/03_train.sh"]

# Alternative commands:
# Run API server: CMD ["uvicorn", "src.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
# Run evaluation: CMD ["bash", "scripts/04_evaluate.sh"]
