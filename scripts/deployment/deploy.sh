#!/bin/bash
# 一键部署脚本

set -e

echo "=========================================="
echo "🚀 施工安全VLM - 部署脚本"
echo "=========================================="

MODEL_PATH="${1:-models/student/final}"
PORT="${2:-8000}"

echo ""
echo "部署配置:"
echo "  模型路径: $MODEL_PATH"
echo "  服务端口: $PORT"

# 检查模型
if [ ! -d "$MODEL_PATH" ]; then
    echo "❌ 模型不存在: $MODEL_PATH"
    echo "请先完成训练: bash scripts/02_distill_train.sh"
    exit 1
fi

# 检查依赖
echo ""
echo "[1/3] 检查依赖..."
python3 -c "import fastapi, uvicorn, transformers" 2>/dev/null || {
    echo "安装依赖..."
    pip install fastapi uvicorn python-multipart -q
}

# 启动服务
echo ""
echo "[2/3] 启动FastAPI服务..."
echo "  接口文档: http://localhost:$PORT/docs"
echo ""

# 测试接口
echo "[3/3] 测试服务..."
(sleep 5 && curl -s http://localhost:$PORT/health > /dev/null && echo "✓ 服务正常") &

# 启动
python3 src/api/main.py \
    --model_path "$MODEL_PATH" \
    --port "$PORT"
