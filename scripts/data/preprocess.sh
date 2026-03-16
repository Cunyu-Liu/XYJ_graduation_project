#!/bin/bash
# =============================================================================
# Data Preprocessing Script
# Description: Preprocesses raw data for distillation training
# Usage: bash scripts/data/preprocess.sh [--stage <stage>]
# Stages: all, clean, convert, distill_prepare
# =============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"
cd "$PROJECT_ROOT"

# 解析参数
STAGE="all"
while [[ $# -gt 0 ]]; do
    case $1 in
        --stage)
            STAGE="$2"
            shift 2
            ;;
        --help)
            echo "Usage: bash scripts/data/preprocess.sh [options]"
            echo ""
            echo "Options:"
            echo "  --stage STAGE    Processing stage (all/clean/convert/distill_prepare)"
            echo "  --help           Show this help"
            exit 0
            ;;
        *)
            echo -e "${RED}Unknown option: $1${NC}"
            exit 1
            ;;
    esac
done

echo "==============================================================================="
echo "Construction Safety VLM - Data Preprocessing"
echo "==============================================================================="
echo "Project Root: $PROJECT_ROOT"
echo "Started at: $(date)"
echo "==============================================================================="

# -----------------------------------------------------------------------------
# Environment Check
# -----------------------------------------------------------------------------

if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 is not installed"
    exit 1
fi

# Check if data directory exists
if [ ! -d "$PROJECT_ROOT/data/raw" ]; then
    echo "WARNING: Raw data directory not found. Creating it..."
    mkdir -p "$PROJECT_ROOT/data/raw"
fi

# Create processed directory
mkdir -p "$PROJECT_ROOT/data/processed"

# -----------------------------------------------------------------------------
# Check available data
# -----------------------------------------------------------------------------

echo ""
echo "Checking available raw data..."

RAW_DATA_DIR="$PROJECT_ROOT/data/raw"

# Check for synthetic data
if [ -d "$RAW_DATA_DIR/synthetic_construction_safety" ]; then
    echo "✓ Found synthetic dataset"
    HAS_SYNTHETIC=true
else
    HAS_SYNTHETIC=false
fi

# Check for real datasets
if [ -d "$RAW_DATA_DIR/hard_hat_sample" ] || [ -f "$RAW_DATA_DIR/hard_hat_sample.zip" ]; then
    echo "✓ Found hard hat dataset"
    HAS_HARD_HAT=true
else
    HAS_HARD_HAT=false
fi

if [ -f "$RAW_DATA_DIR/safety_regulations_kb.json" ]; then
    echo "✓ Found regulations KB"
    HAS_REGULATIONS=true
else
    HAS_REGULATIONS=false
fi

# If no data found, generate synthetic
if [ "$HAS_SYNTHETIC" = false ] && [ "$HAS_HARD_HAT" = false ]; then
    echo ""
    echo "WARNING: No datasets found. Generating synthetic data..."
    python3 "$PROJECT_ROOT/src/data/download_data.py" --synthetic --data_dir "$RAW_DATA_DIR"
    HAS_SYNTHETIC=true
fi

# -----------------------------------------------------------------------------
# Preprocess Data
# -----------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "Starting data preprocessing..."
echo "==============================================================================="

# Run preprocessing Python script
python3 << 'PYTHON_EOF'
import sys
import json
import logging
from pathlib import Path
import shutil

sys.path.insert(0, ".")

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

raw_dir = Path("./data/raw")
processed_dir = Path("./data/processed")
processed_dir.mkdir(parents=True, exist_ok=True)

# Process synthetic dataset
synthetic_dir = raw_dir / "synthetic_construction_safety"
if synthetic_dir.exists():
    logger.info("Processing synthetic dataset...")
    
    # Copy images to processed directory
    images_dir = processed_dir / "images"
    images_dir.mkdir(exist_ok=True)
    
    image_count = 0
    for img_file in synthetic_dir.glob("*.jpg"):
        shutil.copy(img_file, images_dir / img_file.name)
        image_count += 1
    
    logger.info(f"Copied {image_count} images")
    
    # Copy and process annotations
    ann_file = synthetic_dir / "annotations.json"
    if ann_file.exists():
        with open(ann_file, 'r') as f:
            annotations = json.load(f)
        
        # Save processed annotations
        with open(processed_dir / "annotations.json", 'w') as f:
            json.dump(annotations, f, indent=2)
        
        logger.info("Annotations processed")
        
        # Generate train/val/test splits
        import random
        random.seed(42)
        
        all_images = list(range(len(annotations.get("images", []))))
        random.shuffle(all_images)
        
        n_total = len(all_images)
        n_train = int(n_total * 0.8)
        n_val = int(n_total * 0.1)
        
        splits = {
            "train": all_images[:n_train],
            "val": all_images[n_train:n_train + n_val],
            "test": all_images[n_train + n_val:]
        }
        
        for split_name, indices in splits.items():
            with open(processed_dir / f"{split_name}_indices.json", 'w') as f:
                json.dump(indices, f)
            logger.info(f"{split_name}: {len(indices)} samples")

# Process real datasets
hard_hat_dir = raw_dir / "hard_hat_sample"
if hard_hat_dir.exists():
    logger.info("Processing hard hat dataset...")
    # Add specific preprocessing for hard hat dataset
    # This would convert annotations to COCO format

# Process regulations KB
reg_file = raw_dir / "safety_regulations_kb.json"
if reg_file.exists():
    logger.info("Processing regulations KB...")
    shutil.copy(reg_file, processed_dir / "regulations.json")

# Generate data report
report = {
    "num_images": image_count if 'image_count' in locals() else 0,
    "num_train": len(splits.get("train", [])) if 'splits' in locals() else 0,
    "num_val": len(splits.get("val", [])) if 'splits' in locals() else 0,
    "num_test": len(splits.get("test", [])) if 'splits' in locals() else 0,
    "categories": ["person", "helmet", "vest", "edge", "opening"],
    "has_synthetic": synthetic_dir.exists(),
    "processed_at": "2026-03-10T00:00:00",
}

with open(processed_dir / "data_report.json", 'w') as f:
    json.dump(report, f, indent=2)

logger.info(f"Data report saved: {processed_dir / 'data_report.json'}")
logger.info("Preprocessing complete!")

PYTHON_EOF

PREPROCESS_STATUS=$?

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "Preprocessing Summary"
echo "==============================================================================="

if [ $PREPROCESS_STATUS -eq 0 ]; then
    echo "✓ Preprocessing completed successfully"
    
    echo ""
    echo "Processed data directory:"
    ls -lh "$PROJECT_ROOT/data/processed/" 2>/dev/null || echo "  (Directory empty)"
    
    echo ""
    echo "Data report:"
    if [ -f "$PROJECT_ROOT/data/processed/data_report.json" ]; then
        cat "$PROJECT_ROOT/data/processed/data_report.json"
    else
        echo "  (No data report found)"
    fi
else
    echo "✗ Preprocessing failed with exit code: $PREPROCESS_STATUS"
    exit $PREPROCESS_STATUS
fi

echo ""
echo "Completed at: $(date)"
echo "==============================================================================="

exit 0


# =============================================================================
# Distillation Data Preparation (New Stage)
# =============================================================================

prepare_distillation_data() {
    echo ""
    echo "==============================================================================="
    echo "Stage: Distillation Data Preparation"
    echo "==============================================================================="
    
    # 检查自动标注结果
    AUTO_LABEL_DIR="$PROJECT_ROOT/data/annotations/auto_labeled"
    
    if [ ! -d "$AUTO_LABEL_DIR" ]; then
        echo -e "${YELLOW}⚠ Auto-label directory not found: $AUTO_LABEL_DIR${NC}"
        echo "Please run auto-labeling first:"
        echo "  bash scripts/data/auto_label.sh"
        return 1
    fi
    
    # 检查是否有标注结果
    if [ ! -f "$AUTO_LABEL_DIR/auto_labels_all.json" ]; then
        echo -e "${YELLOW}⚠ No auto-label results found${NC}"
        return 1
    fi
    
    echo "Found auto-label results, preparing distillation data..."
    
    # 运行Python脚本准备蒸馏数据
    python3 "$SCRIPT_DIR/prepare_distillation.py" \
        --input_dir "$AUTO_LABEL_DIR" \
        --output_path "$PROJECT_ROOT/data/processed/distillation_train.json" \
        --workers 4
    
    if [ $? -eq 0 ]; then
        echo -e "${GREEN}✓ Distillation data prepared${NC}"
        
        # 显示统计
        if [ -f "$PROJECT_ROOT/data/processed/distillation_train.json" ]; then
            SAMPLE_COUNT=$(python3 -c "import json; print(len(json.load(open('$PROJECT_ROOT/data/processed/distillation_train.json'))))" 2>/dev/null || echo "unknown")
            echo "  Samples: $SAMPLE_COUNT"
        fi
        
        return 0
    else
        echo -e "${RED}✗ Failed to prepare distillation data${NC}"
        return 1
    fi
}

# If stage is "distill_prepare", run only that stage
if [ "$STAGE" = "distill_prepare" ]; then
    prepare_distillation_data
    exit $?
fi
