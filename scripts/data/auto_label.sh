#!/bin/bash
# 一键自动标注脚本
# 
# 功能：
# 1. 检查环境
# 2. 调用30B Teacher模型批量标注
# 3. 生成置信度报告
# 4. 准备人工审核数据
#
# 使用：
#   export DASHSCOPE_API_KEY="sk-xxx"
#   bash scripts/01_auto_label.sh --input_dir data/raw/unlabeled --limit 100

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
NC='\033[0m' # No Color

# 路径定义
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

# 默认配置
INPUT_DIR="/Users/liucunyu/Documents/all_code/xiaomi/Work at Height Safety Datase(DST2189)/images/train"
OUTPUT_DIR="data/annotations/train_auto_labeled"
LIMIT=""
CONF_THRESHOLD=0.85
WORKERS=5
PROVIDER="dashscope"

# 解析参数
while [[ $# -gt 0 ]]; do
    case $1 in
        --input_dir)
            INPUT_DIR="$2"
            shift 2
            ;;
        --output_dir)
            OUTPUT_DIR="$2"
            shift 2
            ;;
        --limit)
            LIMIT="$2"
            shift 2
            ;;
        --conf_threshold)
            CONF_THRESHOLD="$2"
            shift 2
            ;;
        --workers)
            WORKERS="$2"
            shift 2
            ;;
        --provider)
            PROVIDER="$2"
            shift 2
            ;;
        --help)
            echo "使用方法: bash scripts/01_auto_label.sh [选项]"
            echo ""
            echo "选项:"
            echo "  --input_dir DIR       输入图片目录 (默认: data/raw/unlabeled)"
            echo "  --output_dir DIR      输出目录 (默认: data/annotations/auto_labeled)"
            echo "  --limit N             最大处理数量"
            echo "  --conf_threshold F    置信度阈值 (默认: 0.85)"
            echo "  --workers N           并发数 (默认: 5)"
            echo "  --provider NAME       API提供商 (默认: dashscope)"
            echo "  --help                显示此帮助"
            exit 0
            ;;
        *)
            echo -e "${RED}未知参数: $1${NC}"
            exit 1
            ;;
    esac
done

echo "=========================================="
echo "🚀 施工安全VLM - 自动标注流水线"
echo "=========================================="

# Step 1: 检查API密钥
echo ""
echo "[Step 1] 检查API密钥..."
if [ -z "$DASHSCOPE_API_KEY" ] && [ -z "$OPENROUTER_API_KEY" ] && [ -z "$OPENAI_API_KEY" ]; then
    echo -e "${RED}❌ 错误: 未设置API密钥${NC}"
    echo "请设置以下环境变量之一:"
    echo "  export DASHSCOPE_API_KEY='sk-xxx'  # 推荐"
    echo "  export OPENROUTER_API_KEY='sk-xxx'"
    echo "  export OPENAI_API_KEY='sk-xxx'"
    exit 1
fi

if [ -n "$DASHSCOPE_API_KEY" ]; then
    echo -e "${GREEN}✓ 使用 DashScope API${NC}"
    PROVIDER="dashscope"
elif [ -n "$OPENROUTER_API_KEY" ]; then
    echo -e "${GREEN}✓ 使用 OpenRouter API${NC}"
    PROVIDER="openrouter"
else
    echo -e "${GREEN}✓ 使用 OpenAI API${NC}"
    PROVIDER="openai"
fi

# Step 2: 检查Python环境
echo ""
echo "[Step 2] 检查Python环境..."
if ! command -v python3 &> /dev/null; then
    echo -e "${RED}❌ 未找到python3${NC}"
    exit 1
fi
echo -e "${GREEN}✓ Python已安装${NC}"

# 检查依赖
if ! python3 -c "import dashscope" 2>/dev/null && [ "$PROVIDER" = "dashscope" ]; then
    echo -e "${YELLOW}⚠ 未安装dashscope，正在安装...${NC}"
    pip install dashscope -q
fi

if ! python3 -c "import aiohttp" 2>/dev/null; then
    echo -e "${YELLOW}⚠ 未安装aiohttp，正在安装...${NC}"
    pip install aiohttp -q
fi

# Step 3: 检查输入目录
echo ""
echo "[Step 3] 检查输入数据..."
if [ ! -d "$INPUT_DIR" ]; then
    echo -e "${RED}❌ 输入目录不存在: $INPUT_DIR${NC}"
    echo "请创建目录并放入图片: mkdir -p $INPUT_DIR"
    exit 1
fi

# 统计图片数量
IMAGE_COUNT=$(find "$INPUT_DIR" -type f \( -name "*.jpg" -o -name "*.jpeg" -o -name "*.png" -o -name "*.bmp" \) | wc -l)

if [ "$IMAGE_COUNT" -eq 0 ]; then
    echo -e "${RED}❌ 未找到图片文件${NC}"
    echo "支持的格式: .jpg, .jpeg, .png, .bmp"
    exit 1
fi

echo -e "${GREEN}✓ 找到 $IMAGE_COUNT 张图片${NC}"

if [ -n "$LIMIT" ] && [ "$LIMIT" -lt "$IMAGE_COUNT" ]; then
    echo "  将处理前 $LIMIT 张图片"
    IMAGE_COUNT=$LIMIT
fi

# Step 4: 创建输出目录
echo ""
echo "[Step 4] 创建输出目录..."
mkdir -p "$OUTPUT_DIR"
echo -e "${GREEN}✓ 输出目录: $OUTPUT_DIR${NC}"

# Step 5: 计算预估成本
echo ""
echo "[Step 5] 成本估算..."
case $PROVIDER in
    dashscope)
        COST_PER_IMAGE=0.03
        ;;
    openrouter)
        COST_PER_IMAGE=0.05
        ;;
    openai)
        COST_PER_IMAGE=0.15
        ;;
    *)
        COST_PER_IMAGE=0.05
        ;;
esac

ESTIMATED_COST=$(echo "$IMAGE_COUNT * $COST_PER_IMAGE" | bc)

echo "  提供商: $PROVIDER"
echo "  图片数: $IMAGE_COUNT"
echo "  单价: ¥$COST_PER_IMAGE/张"
echo "  预估成本: ¥$ESTIMATED_COST"
echo "  预估时间: ~$((IMAGE_COUNT * 3)) 秒"

read -p "确认继续? [Y/n]: " confirm
if [[ $confirm =~ ^[Nn]$ ]]; then
    echo "已取消"
    exit 0
fi

# Step 6: 执行自动标注
echo ""
echo "[Step 6] 执行自动标注..."
echo "=========================================="

LIMIT_ARG=""
if [ -n "$LIMIT" ]; then
    LIMIT_ARG="--limit $LIMIT"
fi

# 检查使用哪种标注方式
# 方式1: 使用 Qwen3-VL Python脚本 (推荐，更灵活)
# 方式2: 使用旧版 src/data/auto_labeling.py

QWEN3VL_SCRIPT="$PROJECT_ROOT/scripts/auto_labeling/qwen3vl_auto_label.py"
if [ -f "$QWEN3VL_SCRIPT" ]; then
    echo "使用 Qwen3-VL 进行自动标注..."
    cd "$PROJECT_ROOT"
    python3 "$QWEN3VL_SCRIPT" \
        --config "$PROJECT_ROOT/scripts/auto_labeling/config.yaml" \
        --image-dir "$INPUT_DIR" \
        --output-dir "$OUTPUT_DIR"
else
    echo "使用传统自动标注方式..."
    python3 src/data/auto_labeling.py --label \
        --input_dir "$INPUT_DIR" \
        --output_dir "$OUTPUT_DIR" \
        --provider "$PROVIDER" \
        --conf_threshold "$CONF_THRESHOLD" \
        --workers "$WORKERS" \
        $LIMIT_ARG
fi

# Step 7: 检查结果
echo ""
echo "[Step 7] 检查结果..."
if [ -f "$OUTPUT_DIR/auto_label_report.json" ]; then
    echo -e "${GREEN}✓ 标注完成！${NC}"
    echo ""
    
    # 显示统计
    python3 << EOF
import json
with open("$OUTPUT_DIR/auto_label_report.json") as f:
    report = json.load(f)
print("📊 标注统计:")
print(f"  总计: {report['total']}张")
print(f"  高置信度(≥$CONF_THRESHOLD): {report['high_confidence']}张")
print(f"  需审核: {report['need_review']}张")
print(f"  失败: {report['failed']}张")
print(f"  平均置信度: {report['avg_confidence']:.3f}")
print(f"  实际成本: ¥{report['cost_estimate_rmb']:.2f}")
EOF
    
    echo ""
    echo "输出文件:"
    echo "  📄 $OUTPUT_DIR/auto_labels_all.json          - 全部结果"
    echo "  📄 $OUTPUT_DIR/auto_labels_train.json        - 高置信度(用于训练)"
    echo "  📄 $OUTPUT_DIR/auto_labels_review.json       - 需人工审核"
    echo "  📄 $OUTPUT_DIR/auto_label_report.json        - 统计报告"
    
    echo ""
    echo -e "${YELLOW}下一步:${NC}"
    echo "  1. 运行人工审核工具:"
    echo "     python tools/human_verify.py --input_dir $OUTPUT_DIR --output_dir data/annotations/verified"
    echo ""
    echo "  2. 或直接开始训练(如果质量足够):"
    echo "     bash scripts/02_distill_train.sh"
    
else
    echo -e "${RED}❌ 标注可能失败，请检查错误信息${NC}"
    exit 1
fi

echo ""
echo "=========================================="
echo -e "${GREEN}✅ Phase 1 完成！${NC}"
echo "=========================================="
