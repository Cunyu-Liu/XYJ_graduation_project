# Construction-Safety-VLM

基于多模态大语言模型的施工安全智能识别系统

## 核心技术路线：协同判定 + 蒸馏落地

```
┌─────────────────────────────────────────────────────────────┐
│  三层架构                                                    │
├─────────────────────────────────────────────────────────────┤
│  前端: Next.js/React + 五元组可视化 + 协同风险热力图          │
│  推理: FastAPI + Qwen3-VL-8B-Int4 + RAG + 协同判定           │
│  数据: 30B Teacher API自动标注 → 人工审核 → 蒸馏训练          │
└─────────────────────────────────────────────────────────────┘
```

## 快速开始

### 1. 环境搭建

```bash
# 克隆仓库
git clone <repository>
cd Construction-Safety-VLM

# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 检查环境
bash scripts/setup/check_env.sh
```

**关键依赖版本：**
- Python 3.10+
- PyTorch 2.0+
- Transformers 4.35+
- FastAPI 0.104+
- DashScope (用于API标注)

### 2. 数据准备

#### 方式A：完整数据流程（推荐，无需显卡）

```bash
# 设置API密钥
export DASHSCOPE_API_KEY="sk-ec1018b808c844e4a11394235c6de2af"

# 准备图片
mkdir -p data/raw/unlabeled
cp your_images/*.jpg data/raw/unlabeled/

# 步骤1: 自动标注（Qwen3-VL-235B）
bash scripts/data/auto_label.sh \
    --input_dir data/raw/unlabeled \
    --limit 10 \
    --conf_threshold 0.85

# 步骤2: 构建知识库（RAG检索用）
bash scripts/deployment/build_kb.sh

# 步骤3: 准备蒸馏数据（调用30B教师模型+ RAG）
python scripts/data/prepare_distillation.py \
    --input_dir data/annotations/auto_labeled \
    --output_path data/processed/distillation_train.json

# 可选: 人工审核（关键质量控制）
python tools/human_verify.py \
    --input_dir data/annotations/auto_labeled \
    --output_dir data/annotations/verified
```

**成本估算：** 
- 自动标注: 1000张约￥20-30
- 蒸馏数据准备: 1000张约￥50-80（调用30B教师模型）
- **总计约￥70-110/1000张**（远低于纯人工标注￥500+）

#### 方式B：使用公开数据集

```bash
bash scripts/data/download_datasets.sh  # 下载公开数据集
bash scripts/data/preprocess.sh          # 预处理
```

### 3. 训练

```bash
# 一键蒸馏训练（三阶段：预热→蒸馏→RAG对齐）
bash scripts/training/distill_train.sh \
    --train_data data/processed/distillation_train.json \
    --output_dir models/student \
    --batch_size 4 \
    --epochs 3

# 模型量化（推荐，显存<10GB）
python tools/quantize_model.py \
    --model_path models/student/final \
    --output_path models/student-int4 \
    --method bnb
```

**训练配置：**
- 教师模型：Qwen3-VL-30B（API模式）
- 学生模型：Qwen3-VL-8B + LoRA(rank=64)
- 损失函数：α=0.4(KL) + β=0.3(CoT) + γ=0.3(CE)

### 4. 部署

```bash
# 方式A：本地部署
bash scripts/deployment/deploy.sh models/student-int4 8000

# 方式B：Docker部署
docker build -t safety-vlm .
docker run -p 8000:8000 safety-vlm

# 方式C：构建知识库（RAG）
bash scripts/deployment/build_kb.sh
```

**API测试：**
```bash
curl -X POST http://localhost:8000/detect \
  -F "image=@test.jpg" \
  -F "return_cot=true"
```

## 项目结构

```
Construction-Safety-VLM/
├── src/                           # 源代码
│   ├── data/                      # 数据处理
│   ├── models/                    # 模型定义
│   ├── core/                      # 核心功能
│   ├── training/                  # 训练脚本
│   └── api/                       # API服务
├── tools/                         # 工具脚本
├── scripts/                       # 自动化脚本 ⭐
│   ├── setup/                     # 环境设置
│   ├── data/                      # 数据准备
│   ├── training/                  # 模型训练
│   ├── evaluation/                # 模型评估
│   ├── deployment/                # 服务部署
│   └── auto_labeling/             # 自动标注工具
├── frontend/                      # React前端
└── data/                          # 数据目录
```

## 核心特性

### 1. 人机协同标注（省80%成本）
- 30B Teacher自动生成CoT标注
- 人工只需审核20%的低置信度样本
- 成本从￥25,000降至￥100（1000张图）

### 2. 五元组输出（开题报告要求）
```json
{
  "evidence_location": [...],
  "rule_chain": [...],
  "risk_level": 2,
  "rectification_suggestion": "...",
  "clause_references": [...]
}
```

### 3. 协同判定（核心创新）
- 空间关系计算（Shapely几何）
- 1.2m安全距离自动判定
- JGJ 80-2016规则自动匹配

### 4. RAG防幻觉
- BAAI/bge-large-zh向量化
- FAISS索引 + Cross-Encoder重排序
- 置信度<0.7的结果自动过滤

## 交付标准

- [x] `bash scripts/setup/check_env.sh` → 环境检查通过
- [x] `bash scripts/data/download_datasets.sh` → 数据集准备完成
- [x] `bash scripts/data/auto_label.sh` → 生成100张带CoT的标注JSON
- [x] `bash scripts/training/distill_train.sh` → 完成蒸馏训练
- [x] `bash scripts/deployment/deploy.sh` → 部署服务成功
- [x] `npm start` (frontend) → 可视化展示协同风险

## 技术文档

- [数据管理指南](docs/DATA_MANAGEMENT_GUIDE.md)
- [自动标注系统](docs/AUTO_LABELING_GUIDE.md)
- [API文档](docs/API.md)

## 许可

MIT License - 仅供学术研究使用
