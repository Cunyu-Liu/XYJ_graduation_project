#!/bin/bash
# =============================================================================
# 环境检查脚本
# Description: 检查项目运行所需的依赖和环境
# Usage: bash scripts/setup/check_env.sh
# =============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"

echo "==============================================================================="
echo "🔍 Construction Safety VLM - 环境检查"
echo "==============================================================================="
echo "项目路径: $PROJECT_ROOT"
echo ""

# 检查计数器
CHECKS_PASSED=0
CHECKS_FAILED=0

# 检查命令是否存在
check_command() {
    if command -v $1 &> /dev/null; then
        echo -e "${GREEN}✓${NC} $2: $(eval $3 2>/dev/null || echo '已安装')"
        ((CHECKS_PASSED++))
        return 0
    else
        echo -e "${RED}✗${NC} $2: 未安装"
        ((CHECKS_FAILED++))
        return 1
    fi
}

# 检查Python包
check_python_package() {
    if python3 -c "import $1" 2>/dev/null; then
        VERSION=$(python3 -c "import $1; print($1.__version__)" 2>/dev/null || echo "unknown")
        echo -e "${GREEN}✓${NC} $2: $VERSION"
        ((CHECKS_PASSED++))
        return 0
    else
        echo -e "${RED}✗${NC} $2: 未安装"
        ((CHECKS_FAILED++))
        return 1
    fi
}

echo "[1/5] 检查系统环境..."
echo "-------------------------------------------------------------------------------"
check_command "python3" "Python 3" "python3 --version"
check_command "pip" "pip" "pip --version"
check_command "git" "Git" "git --version"
check_command "curl" "curl" "curl --version | head -1"
echo ""

echo "[2/5] 检查Python核心依赖..."
echo "-------------------------------------------------------------------------------"
check_python_package "torch" "PyTorch"
check_python_package "transformers" "Transformers"
check_python_package "fastapi" "FastAPI"
check_python_package "uvicorn" "Uvicorn"
check_python_package "numpy" "NumPy"
check_python_package "pillow" "Pillow"
check_python_package "opencv-python" "OpenCV"
echo ""

echo "[3/5] 检查可选依赖..."
echo "-------------------------------------------------------------------------------"
check_python_package "dashscope" "DashScope (API标注)" || true
check_python_package "qwen_vl_utils" "Qwen-VL Utils" || true
check_python_package "peft" "PEFT (LoRA)" || true
check_python_package "bitsandbytes" "BitsAndBytes (量化)" || true
echo ""

echo "[4/5] 检查API密钥..."
echo "-------------------------------------------------------------------------------"
if [ -n "$DASHSCOPE_API_KEY" ]; then
    echo -e "${GREEN}✓${NC} DASHSCOPE_API_KEY: 已设置"
    ((CHECKS_PASSED++))
else
    echo -e "${YELLOW}⚠${NC} DASHSCOPE_API_KEY: 未设置 (如需API标注请配置)"
fi

echo ""
echo "[5/5] 检查项目结构..."
echo "-------------------------------------------------------------------------------"
for dir in src data configs scripts; do
    if [ -d "$PROJECT_ROOT/$dir" ]; then
        echo -e "${GREEN}✓${NC} 目录 $dir/ 存在"
        ((CHECKS_PASSED++))
    else
        echo -e "${RED}✗${NC} 目录 $dir/ 不存在"
        ((CHECKS_FAILED++))
    fi
done
echo ""

# 总结
echo "==============================================================================="
echo "📊 检查结果"
echo "==============================================================================="
echo -e "通过: ${GREEN}$CHECKS_PASSED${NC}"
echo -e "失败: ${RED}$CHECKS_FAILED${NC}"
echo ""

if [ $CHECKS_FAILED -eq 0 ]; then
    echo -e "${GREEN}✅ 环境检查通过！可以开始使用了。${NC}"
    echo ""
    echo "下一步:"
    echo "  1. 数据准备: bash scripts/data/download_datasets.sh"
    echo "  2. 或自动标注: bash scripts/data/auto_label.sh"
    exit 0
else
    echo -e "${YELLOW}⚠️  环境检查完成，但有一些依赖缺失。${NC}"
    echo ""
    echo "建议操作:"
    echo "  1. 安装核心依赖: pip install -r requirements.txt"
    echo "  2. 如需API标注: pip install dashscope"
    echo "  3. 如需训练: pip install peft bitsandbytes"
    exit 1
fi
