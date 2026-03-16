#!/bin/bash
# 一键蒸馏训练脚本
#
# 功能：
# 1. 加载教师模型（API模式无需本地加载）
# 2. 加载学生模型（Qwen3-VL-8B）
# 3. 三阶段训练：预热→蒸馏→RAG对齐
# 4. 保存checkpoint

set -e

RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m'

# 默认配置
TRAIN_DATA="data/processed/distillation_train.json"
OUTPUT_DIR="models/student"
BATCH_SIZE=4
EPOCHS=3
LR=2e-5
STAGE="all"  # warmUp/distill/rag_align/all

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --train_data)
            TRAIN_DATA="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --batch_size)
            BATCH_SIZE="$2"
            shift 2
            ;;
        --epochs)
            EPOCHS="$2"
            shift 2
            ;;
        --lr)
            LR="$2"
            shift 2
            ;;
        --stage)
            STAGE="$2"
            shift 2
            ;;
        --help)
            echo "使用方法: bash scripts/02_distill_train.sh [选项]"
            echo ""
            echo "选项:"
            echo "  --train_data FILE     训练数据路径"
            echo "  --output_dir DIR      输出目录"
            echo "  --batch_size N        批次大小 (默认: 4)"
            echo "  --epochs N            训练轮数 (默认: 3)"
            echo "  --lr FLOAT            学习率 (默认: 2e-5)"
            echo "  --stage STAGE         训练阶段 (warmUp/distill/rag_align/all)"
            exit 0
            ;;
        *)
            echo -e "${RED}未知参数: $1${NC}"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "🚀 施工安全VLM - 蒸馏训练"
echo "=========================================="

# Step 1: 检查环境
echo ""
echo "[Step 1] 检查训练环境..."

if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ 未找到python3${NC}"
    exit 1
fi

# 检查关键依赖
python3 << EOF
import sys
try:
    import torch
    print(f"✓ PyTorch {torch.__version__}")
    if torch.cuda.is_available():
        print(f"  GPU: {torch.cuda.get_device_name(0)}")
    else:
        print("  ⚠️ 未检测到GPU")
except ImportError:
    print("✗ PyTorch未安装")
    sys.exit(1)

try:
    import transformers
    print(f"✓ Transformers {transformers.__version__}")
except ImportError:
    print("✗ Transformers未安装")
    sys.exit(1)
EOF

if [ $? -ne 0 ]; then
    exit 1
fi

# Step 2: 检查训练数据
echo ""
echo "[Step 2] 检查训练数据..."
if [ ! -f "$TRAIN_DATA" ]; then
    echo -e "${RED}❌ 训练数据不存在: $TRAIN_DATA${NC}"
    echo "请先运行自动标注: bash scripts/01_auto_label.sh"
    exit 1
fi

# 统计数据
python3 << EOF
import json
with open("$TRAIN_DATA") as f:
    data = json.load(f)
print(f"✓ 训练数据: {len(data)}条样本")
EOF

# Step 3: 创建输出目录
echo ""
echo "[Step 3] 创建输出目录..."
mkdir -p "$OUTPUT_DIR"
echo -e "${GREEN}✓ 输出目录: $OUTPUT_DIR${NC}"

# Step 4: 训练配置
echo ""
echo "[Step 4] 训练配置"
echo "  训练数据: $TRAIN_DATA"
echo "  输出目录: $OUTPUT_DIR"
echo "  批次大小: $BATCH_SIZE"
echo "  训练轮数: $EPOCHS"
echo "  学习率: $LR"
echo "  训练阶段: $STAGE"

read -p "确认开始训练? [Y/n]: " confirm
if [[ $confirm =~ ^[Nn]$ ]]; then
    echo "已取消"
    exit 0
fi

# Step 5: 执行训练
echo ""
echo "=========================================="
echo "[Step 5] 开始训练"
echo "=========================================="

# 阶段1: 预热（冻结Vision Encoder）
if [ "$STAGE" = "all" ] || [ "$STAGE" = "warmUp" ]; then
    echo ""
    echo "--- Stage 1/3: 预热训练 (冻结Vision Encoder) ---"
    python3 src/training/train.py \
        --train_data "$TRAIN_DATA" \
        --output_dir "$OUTPUT_DIR/stage1_warmup" \
        --batch_size "$BATCH_SIZE" \
        --epochs 1 \
        --lr "$LR" \
        --freeze_vision \
        --use_lora \
        --lora_rank 64
fi

# 阶段2: 蒸馏训练
if [ "$STAGE" = "all" ] || [ "$STAGE" = "distill" ]; then
    echo ""
    echo "--- Stage 2/3: 蒸馏训练 (全参数) ---"
    python3 src/training/train.py \
        --train_data "$TRAIN_DATA" \
        --output_dir "$OUTPUT_DIR/stage2_distill" \
        --batch_size "$BATCH_SIZE" \
        --epochs "$EPOCHS" \
        --lr "$LR" \
        --use_distillation \
        --distill_alpha 0.4 \
        --distill_beta 0.3 \
        --distill_gamma 0.3 \
        --resume_from "$OUTPUT_DIR/stage1_warmup"
fi

# 阶段3: RAG对齐
if [ "$STAGE" = "all" ] || [ "$STAGE" = "rag_align" ]; then
    echo ""
    echo "--- Stage 3/3: RAG对齐训练 ---"
    python3 src/training/train.py \
        --train_data "$TRAIN_DATA" \
        --output_dir "$OUTPUT_DIR/stage3_rag" \
        --batch_size "$BATCH_SIZE" \
        --epochs 1 \
        --lr $(echo "$LR / 10" | bc -l) \
        --rag_alignment \
        --resume_from "$OUTPUT_DIR/stage2_distill"
fi

# Step 6: 保存最终模型
if [ "$STAGE" = "all" ]; then
    echo ""
    echo "[Step 6] 保存最终模型..."
    cp -r "$OUTPUT_DIR/stage3_rag" "$OUTPUT_DIR/final"
    echo -e "${GREEN}✓ 最终模型已保存: $OUTPUT_DIR/final${NC}"
fi

# Step 7: 生成训练报告
echo ""
echo "[Step 7] 生成训练报告..."
python3 << EOF
import json
from pathlib import Path

report = {
    "model_path": "$OUTPUT_DIR/final" if "$STAGE" == "all" else "$OUTPUT_DIR",
    "train_data": "$TRAIN_DATA",
    "hyperparameters": {
        "batch_size": $BATCH_SIZE,
        "epochs": $EPOCHS,
        "learning_rate": $LR,
        "stage": "$STAGE"
    }
}

with open("$OUTPUT_DIR/training_report.json", "w") as f:
    json.dump(report, f, indent=2)

print("✓ 训练报告已生成")
EOF

echo ""
echo "=========================================="
echo -e "${GREEN}✅ Phase 3 完成！${NC}"
echo "=========================================="
echo ""
echo "下一步:"
echo "  1. 量化模型（推荐）:"
echo "     python tools/quantize_model.py --model_path $OUTPUT_DIR/final --output_path $OUTPUT_DIR/int4 --method bnb"
echo ""
echo "  2. 启动API服务:"
echo "     python src/api/main.py --model_path $OUTPUT_DIR/final"
