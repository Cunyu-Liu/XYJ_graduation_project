# Construction Safety VLM - 脚本使用指南

本目录包含项目所有自动化脚本，按功能阶段分类组织。

## 📁 目录结构

```
scripts/
├── README.md                    # 本文件
├── setup/                       # 环境设置
│   └── check_env.sh            # 环境检查
├── data/                        # 数据准备
│   ├── download_datasets.sh    # 下载公开数据集
│   ├── auto_label.sh           # 自动标注 (API)
│   └── preprocess.sh           # 数据预处理
├── training/                    # 模型训练
│   └── distill_train.sh        # 蒸馏训练
├── evaluation/                  # 模型评估
│   ├── evaluate.sh             # 模型评估
│   └── benchmark.sh            # 基准测试
├── deployment/                  # 服务部署
│   ├── deploy.sh               # 部署服务
│   └── build_kb.sh             # 构建知识库
└── auto_labeling/              # 自动标注工具 (Python实现)
    ├── README.md
    ├── config.yaml
    ├── qwen3vl_auto_label.py
    └── visualize_dataset.py
```

## 🚀 最终工作流程

### Phase 0: 环境检查

```bash
bash scripts/setup/check_env.sh
```

检查项目依赖、API密钥、目录结构是否完整。

---

### Phase 1: 数据准备（二选一）

#### 方式A：使用公开数据集（无需显卡，推荐初期）

```bash
bash scripts/data/download_datasets.sh
```

下载 Work at Height Safety Dataset 等公开数据集。

#### 方式B：自动标注（需要API Key）

```bash
# 设置API密钥
export DASHSCOPE_API_KEY="sk-xxx"

# 准备图片
mkdir -p data/raw/unlabeled
cp your_images/*.jpg data/raw/unlabeled/

# 一键自动标注
bash scripts/data/auto_label.sh \
    --input_dir data/raw/unlabeled \
    --limit 1000 \
    --conf_threshold 0.85

# 人工审核（关键质量控制）
python tools/human_verify.py \
    --input_dir data/annotations/auto_labeled \
    --output_dir data/annotations/verified
```

**成本估算：** 1000张约￥20-30（使用DashScope API）

---

### Phase 2: 数据预处理

```bash
bash scripts/data/preprocess.sh
```

功能：
- 数据清洗和去重
- 格式转换（COCO/YOLO/VOC）
- 划分训练/验证/测试集
- 生成蒸馏训练所需格式

---

### Phase 3: 模型训练

```bash
bash scripts/training/distill_train.sh \
    --train_data data/processed/distillation_train.json \
    --output_dir models/student \
    --batch_size 4 \
    --epochs 3
```

训练流程：
1. **Stage 1**: 预热训练（冻结Vision Encoder）
2. **Stage 2**: 蒸馏训练（KL + CoT + CE 三损失）
3. **Stage 3**: RAG对齐训练

可选：模型量化（推荐，显存<10GB）
```bash
python tools/quantize_model.py \
    --model_path models/student/final \
    --output_path models/student-int4 \
    --method bnb
```

---

### Phase 4: 模型评估

```bash
# 基础评估
bash scripts/evaluation/evaluate.sh \
    --model_path models/student/final \
    --test_data data/processed/test.json

# 基准测试
bash scripts/evaluation/benchmark.sh \
    --model_path models/student/final
```

---

### Phase 5: 服务部署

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

---

## 📋 快速开始（完整流程）

```bash
# 1. 环境检查
bash scripts/setup/check_env.sh

# 2. 下载公开数据集（或进行自动标注）
bash scripts/data/download_datasets.sh

# 3. 预处理
bash scripts/data/preprocess.sh

# 4. 训练
bash scripts/training/distill_train.sh

# 5. 部署
bash scripts/deployment/deploy.sh models/student/final
```

---

## 🔧 高级用法

### 使用 Qwen3-VL 进行精细化自动标注

```bash
# 编辑配置文件
vim scripts/auto_labeling/config.yaml

# 运行标注
python scripts/auto_labeling/qwen3vl_auto_label.py \
    --config scripts/auto_labeling/config.yaml \
    --image-dir data/raw/unlabeled \
    --output-dir data/auto_annotations/results

# 可视化数据集
python scripts/auto_labeling/visualize_dataset.py
```

### 分阶段训练

```bash
# 只运行预热阶段
bash scripts/training/distill_train.sh --stage warmUp

# 只运行蒸馏阶段
bash scripts/training/distill_train.sh --stage distill

# 只运行RAG对齐
bash scripts/training/distill_train.sh --stage rag_align
```

---

## 📊 交付检查清单

- [ ] `bash scripts/setup/check_env.sh` → 环境检查通过
- [ ] `bash scripts/data/download_datasets.sh` → 数据集准备完成
- [ ] `bash scripts/data/auto_label.sh` → 生成100张带CoT的标注JSON
- [ ] `bash scripts/training/distill_train.sh` → 完成蒸馏训练
- [ ] `python src/api/main.py` → curl返回五元组格式
- [ ] `npm start` (frontend) → 可视化展示协同风险

---

## ⚠️ 注意事项

1. **API Key 安全**: 不要将 API Key 提交到Git仓库
2. **数据备份**: 定期备份 `data/` 和 `models/` 目录
3. **显存要求**: 
   - 训练需要 16GB+ 显存
   - 推理量化后模型需要 8GB+ 显存
4. **依赖版本**: 参考 `requirements.txt` 确保版本兼容
