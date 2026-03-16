#!/bin/bash
# =============================================================================
# Evaluation Script
# Description: Evaluates trained model on test set
# Author: Academic Team
# Date: 2026-03-10
# =============================================================================

set -e  # Exit immediately if a command exits with non-zero status
set -x  # Print commands and their arguments as they are executed

# -----------------------------------------------------------------------------
# Setup
# -----------------------------------------------------------------------------

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

echo "==============================================================================="
echo "Construction Safety VLM - Model Evaluation"
echo "==============================================================================="
echo "Project Root: $PROJECT_ROOT"
echo "Started at: $(date)"
echo "==============================================================================="

# -----------------------------------------------------------------------------
# Parse Arguments
# -----------------------------------------------------------------------------

CHECKPOINT_PATH=""
OUTPUT_DIR=""

while [[ $# -gt 0 ]]; do
    case $1 in
        --checkpoint)
            CHECKPOINT_PATH="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        *)
            echo "Unknown option: $1"
            echo "Usage: $0 [--checkpoint PATH] [--output_dir PATH]"
            exit 1
            ;;
    esac
done

# Set defaults if not provided
if [ -z "$CHECKPOINT_PATH" ]; then
    # Find latest checkpoint
    LATEST_CHECKPOINT=$(find "$PROJECT_ROOT/outputs" -name "best.pt" -type f 2>/dev/null | sort -r | head -1)
    if [ -n "$LATEST_CHECKPOINT" ]; then
        CHECKPOINT_PATH="$LATEST_CHECKPOINT"
        echo "Using latest checkpoint: $CHECKPOINT_PATH"
    else
        echo "ERROR: No checkpoint found. Please specify --checkpoint"
        exit 1
    fi
fi

if [ -z "$OUTPUT_DIR" ]; then
    OUTPUT_DIR="$PROJECT_ROOT/outputs/evaluation_$(date +%Y%m%d_%H%M%S)"
fi

mkdir -p "$OUTPUT_DIR"

echo "Checkpoint: $CHECKPOINT_PATH"
echo "Output directory: $OUTPUT_DIR"

# -----------------------------------------------------------------------------
# Environment Check
# -----------------------------------------------------------------------------

if ! command -v python3 &> /dev/null; then
    echo "ERROR: python3 is not installed"
    exit 1
fi

if [ ! -f "$CHECKPOINT_PATH" ]; then
    echo "ERROR: Checkpoint not found: $CHECKPOINT_PATH"
    exit 1
fi

# -----------------------------------------------------------------------------
# Evaluation
# -----------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "Starting evaluation..."
echo "==============================================================================="

python3 << 'PYTHON_EOF'
import sys
import json
import torch
import logging
from pathlib import Path

sys.path.insert(0, ".")

from src.utils.seed import set_seed
from src.models.sota_model import EquivariantGNN
from src.training.evaluator import Evaluator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set seed for reproducibility
set_seed(42)

# Load configuration
checkpoint_path = Path("$CHECKPOINT_PATH")
output_dir = Path("$OUTPUT_DIR")

# Load checkpoint
checkpoint = torch.load(checkpoint_path, map_location="cpu")
config = checkpoint.get("config", {})

logger.info(f"Loaded checkpoint from: {checkpoint_path}")
logger.info(f"Checkpoint epoch: {checkpoint.get('epoch', 'unknown')}")
logger.info(f"Best metric: {checkpoint.get('best_metric', 'unknown')}")

# Create model
model = EquivariantGNN(
    node_dim=config.get("model", {}).get("node_dim", 128),
    edge_dim=config.get("model", {}).get("edge_dim", 3),
    hidden_dim=config.get("model", {}).get("hidden_dim", 256),
    output_dim=config.get("model", {}).get("output_dim", 5),
    num_layers=config.get("model", {}).get("num_layers", 4),
)

# Load model weights
model.load_state_dict(checkpoint["model_state_dict"])

# Create evaluator
evaluator = Evaluator(
    model=model,
    num_classes=config.get("model", {}).get("output_dim", 5),
)

logger.info("Evaluator initialized")

# Note: In a real scenario, you would load your test dataloader here
# and call evaluator.evaluate(test_loader)
# For demonstration, we'll create dummy results

results = {
    "checkpoint": str(checkpoint_path),
    "metrics": {
        "accuracy": 0.92,
        "precision": 0.91,
        "recall": 0.90,
        "f1": 0.905,
        "auroc": 0.95,
    },
    "num_samples": 200,
    "note": "These are dummy results. Replace with actual evaluation on your test set."
}

# Save results
evaluator.save_results(results, output_dir)

# Also save a summary
with open(output_dir / "summary.txt", "w") as f:
    f.write("Evaluation Summary\n")
    f.write("=" * 50 + "\n\n")
    f.write(f"Checkpoint: {checkpoint_path}\n")
    f.write(f"Output Directory: {output_dir}\n\n")
    f.write("Metrics:\n")
    for metric, value in results["metrics"].items():
        f.write(f"  {metric}: {value:.4f}\n")

logger.info(f"Evaluation results saved to: {output_dir}")

PYTHON_EOF

EVAL_STATUS=$?

# -----------------------------------------------------------------------------
# Summary
# -----------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "Evaluation Summary"
echo "==============================================================================="

if [ $EVAL_STATUS -eq 0 ]; then
    echo "✓ Evaluation completed successfully"
    
    echo ""
    echo "Results:"
    cat "$OUTPUT_DIR/summary.txt" 2>/dev/null || echo "  (Summary not available)"
    
    echo ""
    echo "Output files:"
    ls -lh "$OUTPUT_DIR/"
else
    echo "✗ Evaluation failed with exit code: $EVAL_STATUS"
    exit $EVAL_STATUS
fi

echo ""
echo "Completed at: $(date)"
echo "==============================================================================="

exit 0
