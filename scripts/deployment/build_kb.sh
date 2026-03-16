#!/bin/bash
# =============================================================================
# Knowledge Base Build Script
# Description: Builds Faiss index from safety regulations (Markdown files)
# Usage: bash scripts/deployment/build_kb.sh [input_dir] [output_dir]
# =============================================================================

set -e

# 颜色定义
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'

# 路径设置
SCRIPT_DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" && pwd )"
PROJECT_ROOT="$(dirname "$(dirname "$SCRIPT_DIR")")"
cd "$PROJECT_ROOT"

# 默认路径
INPUT_DIR="${1:-data/knowledge_base/regulations}"
OUTPUT_DIR="${2:-data/knowledge_base/vector_index}"

echo "==============================================================================="
echo "📚 Construction Safety VLM - 知识库构建"
echo "==============================================================================="
echo "项目路径: $PROJECT_ROOT"
echo "输入目录: $INPUT_DIR"
echo "输出目录: $OUTPUT_DIR"
echo "==============================================================================="

# -----------------------------------------------------------------------------
# 环境检查
# -----------------------------------------------------------------------------

echo ""
echo "[1/4] 检查环境..."

if ! command -v python3 &> /dev/null; then
    echo -e "${RED}✗ python3 未安装${NC}"
    exit 1
fi

echo -e "${GREEN}✓${NC} Python: $(python3 --version)"

# 检查依赖
python3 -c "import faiss" 2>/dev/null && echo -e "${GREEN}✓${NC} FAISS 已安装" || echo -e "${YELLOW}⚠${NC} FAISS 未安装 (pip install faiss-cpu)"
python3 -c "import transformers" 2>/dev/null && echo -e "${GREEN}✓${NC} Transformers 已安装" || echo -e "${YELLOW}⚠${NC} Transformers 未安装"
python3 -c "import torch" 2>/dev/null && echo -e "${GREEN}✓${NC} PyTorch 已安装" || echo -e "${YELLOW}⚠${NC} PyTorch 未安装"

# -----------------------------------------------------------------------------
# 检查输入文件
# -----------------------------------------------------------------------------

echo ""
echo "[2/4] 检查规范文档..."

if [ ! -d "$INPUT_DIR" ]; then
    echo -e "${RED}✗ 输入目录不存在: $INPUT_DIR${NC}"
    exit 1
fi

# 查找Markdown文件
MD_COUNT=$(find "$INPUT_DIR" -name "*.md" -type f | wc -l)

if [ "$MD_COUNT" -eq 0 ]; then
    echo -e "${YELLOW}⚠ 未找到Markdown规范文档${NC}"
    echo "请添加规范文档到 $INPUT_DIR"
    echo ""
    echo "支持的规范格式:"
    echo "  - JGJ 80-2016 建筑施工高处作业安全技术规范"
    echo "  - JGJ 59-2011 建筑施工安全检查标准"
    echo "  - GB 50656-2011 建筑施工企业安全生产管理规范"
    echo "  - OSHA 1926 Construction Standards"
    
    # 创建示例规范
    echo ""
    echo "是否创建示例规范文档? [Y/n]"
    read -r response
    if [[ ! "$response" =~ ^[Nn]$ ]]; then
        mkdir -p "$INPUT_DIR"
        cat > "$INPUT_DIR/JGJ_80_2016.md" << 'EOF'
# JGJ 80-2016 建筑施工高处作业安全技术规范

## 4 临边与洞口作业

### 4.1 临边作业

4.1.1 临边作业应设置防护栏杆，防护栏杆应由横杆、立杆及挡脚板组成，防护栏杆应符合下列规定：
1 防护栏杆应为两道横杆，上杆距地面高度应为1.2m，下杆应在上杆和挡脚板中间设置。

4.1.2 当防护栏杆高度大于1.2m时，应增设横杆，横杆间距不应大于600mm。

4.1.3 防护栏杆立杆间距不应大于2m。

### 4.2 洞口作业

4.2.1 洞口作业应设置防护栏杆或盖板，并应符合下列规定：
1 当洞口短边边长为25mm～500mm时，应采用承载力满足使用要求的盖板覆盖；
2 当洞口短边边长为500mm～1500mm时，应采用盖板覆盖或防护栏杆；
3 当洞口短边边长大于或等于1500mm时，应在洞口作业侧设置高度不小于1.2m的防护栏杆。

## 5 攀登与悬空作业

### 5.1 个人防护

5.1.1 高处作业人员应正确佩戴符合GB 2811要求的安全帽。

5.1.2 高处作业人员应正确系挂符合GB 6095要求的安全带。安全带应高挂低用，并应扣牢在牢固的物体上。
EOF
        echo -e "${GREEN}✓${NC} 已创建示例规范: JGJ_80_2016.md"
        MD_COUNT=1
    else
        exit 1
    fi
fi

echo -e "${GREEN}✓${NC} 找到 $MD_COUNT 个规范文档"

# 列出文档
echo ""
echo "规范文档列表:"
find "$INPUT_DIR" -name "*.md" -type f | while read -r file; do
    echo "  - $(basename "$file")"
done

# -----------------------------------------------------------------------------
# 构建知识库
# -----------------------------------------------------------------------------

echo ""
echo "[3/4] 构建知识库索引..."
echo "==============================================================================="

mkdir -p "$OUTPUT_DIR"

python3 << PYTHON_EOF
import sys
sys.path.insert(0, "$PROJECT_ROOT")

from src.data.regulation_parser import parse_all_regulations
from pathlib import Path

input_dir = Path("$INPUT_DIR")
output_dir = Path("$OUTPUT_DIR")

try:
    parse_all_regulations(input_dir, output_dir)
    print("\n✓ 知识库构建成功!")
except Exception as e:
    print(f"\n✗ 知识库构建失败: {e}")
    import traceback
    traceback.print_exc()
    sys.exit(1)

PYTHON_EOF

BUILD_STATUS=$?

# -----------------------------------------------------------------------------
# 验证结果
# -----------------------------------------------------------------------------

echo ""
echo "[4/4] 验证知识库..."
echo "==============================================================================="

if [ $BUILD_STATUS -eq 0 ]; then
    echo -e "${GREEN}✓${NC} 知识库构建成功"
    
    # 显示输出文件
    echo ""
    echo "输出文件:"
    if [ -f "$OUTPUT_DIR/regulations.json" ]; then
        CLAUSE_COUNT=$(python3 -c "import json; print(len(json.load(open('$OUTPUT_DIR/regulations.json'))))" 2>/dev/null || echo "未知")
        echo -e "  ${GREEN}✓${NC} regulations.json ($CLAUSE_COUNT 条款)"
    fi
    
    if [ -f "$OUTPUT_DIR/index.faiss" ]; then
        echo -e "  ${GREEN}✓${NC} index.faiss (FAISS向量索引)"
    fi
    
    if [ -f "$OUTPUT_DIR/metadata.json" ]; then
        echo -e "  ${GREEN}✓${NC} metadata.json (元数据)"
    fi
    
    # 测试检索
    echo ""
    echo "测试检索功能..."
    python3 << 'TEST_EOF'
import sys
sys.path.insert(0, ".")

try:
    from src.core.rag_engine import RAGEngine
    
    engine = RAGEngine(kb_path="data/knowledge_base/vector_index")
    
    test_queries = [
        "工人靠近临边作业",
        "人员未佩戴安全帽",
        "洞口没有防护措施"
    ]
    
    print("\n检索测试:")
    for query in test_queries:
        results = engine.retrieve(query, top_k=2)
        if results:
            print(f"  '{query}':")
            for i, r in enumerate(results, 1):
                print(f"    {i}. {r.clause} ({r.standard}) - 置信度: {r.confidence:.3f}")
        else:
            print(f"  '{query}': 未找到结果")
    
    print("\n✓ 检索功能正常")
    
except Exception as e:
    print(f"⚠ 检索测试失败: {e}")
    print("  这可能是正常的，如果向量索引尚未构建完成")

TEST_EOF
    
else
    echo -e "${RED}✗${NC} 知识库构建失败 (exit code: $BUILD_STATUS)"
    exit $BUILD_STATUS
fi

# -----------------------------------------------------------------------------
# 总结
# -----------------------------------------------------------------------------

echo ""
echo "==============================================================================="
echo "📊 知识库构建总结"
echo "==============================================================================="
echo ""
echo "知识库路径: $OUTPUT_DIR"
echo ""
echo "使用方式:"
echo "  1. Python API:"
echo "     from src.core.rag_engine import RAGEngine"
echo "     engine = RAGEngine(kb_path='$OUTPUT_DIR')"
echo "     results = engine.retrieve('查询文本', top_k=3)"
echo ""
echo "  2. 命令行测试:"
echo "     python -c \"from src.core.rag_engine import retrieve_regulations;"
echo "                print(retrieve_regulations('临边作业', '$OUTPUT_DIR'))\""
echo ""
echo "==============================================================================="
