# 蒸馏训练数据流水线指南

本文档介绍从教师模型（Qwen3-VL-Plus/Max）生成蒸馏数据，到训练学生模型（Qwen3-VL-8B）的完整流程。

## 数据流概览

```
┌─────────────────────────────────────────────────────────────────────┐
│                        数据流水线流程图                               │
└─────────────────────────────────────────────────────────────────────┘

  原始图片
     │
     ▼
┌─────────────────────────────────────────┐
│  Step 1: 自动标注 (qwen3vl_auto_label.py) │
│  - 调用教师模型 API                      │
│  - 生成目标检测标注 (bbox)               │
│  - 生成安全隐患分析 (思维链)              │
└─────────────────────────────────────────┘
     │
     ▼ auto_labels_all.json
┌─────────────────────────────────────────┐
│  Step 2: 数据转换 (prepare_distillation.py)│
│  - 加载自动标注结果                      │
│  - 可选：RAG检索相关规范                 │
│  - 转换为 DistillationSample 格式        │
└─────────────────────────────────────────┘
     │
     ▼ distillation_train.json
┌─────────────────────────────────────────┐
│  Step 3: 蒸馏训练 (train.py)             │
│  - 加载学生模型 (Qwen3-VL-8B)            │
│  - 使用教师模型的 CoT 作为软标签         │
│  - 三阶段训练：预热→蒸馏→RAG对齐         │
└─────────────────────────────────────────┘
     │
     ▼
  训练好的学生模型
```

## 数据格式说明

### 1. 自动标注输出 (auto_labels_all.json)

**文件位置**: `data/auto_annotations/qwen3vl_work_at_height/auto_labels_all.json`

**格式示例**:
```json
[
  {
    "image_path": "./data/raw/unlabeled/img_001.jpg",
    "image_id": "img_001",
    "detections": [
      {
        "category": "helmet",
        "bbox": {"x1": 245, "y1": 312, "x2": 298, "y2": 365},
        "confidence": 0.92,
        "attributes": {"color": "yellow", "worn_correctly": true}
      }
    ],
    "scene_description": "工人在脚手架上作业",
    "risk_assessment": "检测到未佩戴安全带，存在坠落风险",
    "confidence": 0.88,
    "reasoning": "## 步骤1：观察...\n## 步骤2：分析...",
    "safety_analysis": {
      "scene_type": "脚手架作业",
      "person_count": 2,
      "ppe_compliance": {
        "helmet_wearing_rate": 1.0,
        "harness_wearing_rate": 0.5
      },
      "identified_hazards": [
        {"type": "坠落风险", "description": "未佩戴安全带", "severity": "高"}
      ],
      "risk_level": "高",
      "violated_regulations": ["JGJ_80_2016_4.1.1"],
      "rectification_suggestions": ["立即佩戴安全带"]
    }
  }
]
```

**关键字段**:
- `detections`: 目标检测结果，包含类别、bbox、置信度
- `reasoning`: 教师模型的思维链/推理过程（用于蒸馏）
- `safety_analysis`: 安全隐患分析结果
- `scene_description`: 场景描述
- `risk_assessment`: 风险评估结论

### 2. 蒸馏训练数据 (distillation_train.json)

**文件位置**: `data/processed/distillation_train.json`

**格式示例**:
```json
[
  {
    "image_path": "./data/raw/unlabeled/img_001.jpg",
    "image_id": "img_001",
    "query": "分析此施工场景的安全隐患：工人在脚手架上作业",
    "conversations": [
      {
        "from": "human",
        "value": "<image>\n分析此施工场景的安全隐患：工人在脚手架上作业"
      },
      {
        "from": "gpt",
        "value": "## 步骤1：观察...\n\n结论：存在坠落风险"
      }
    ],
    "teacher_response": {
      "cot_tokens": [],
      "cot_text": "## 步骤1：观察...\n## 步骤2：分析...",
      "answer": "存在坠落风险，违反JGJ80-2016",
      "confidence": 0.92
    },
    "labels": {
      "risk_assessment": "高风险",
      "confidence": 0.88,
      "risk_level": "高",
      "identified_hazards": [...],
      "violated_regulations": ["JGJ_80_2016_4.1.1"]
    },
    "spatial_info": {
      "person_boxes": [[100, 200, 300, 500]],
      "helmet_boxes": [[120, 180, 160, 220]],
      "harness_boxes": [],
      "all_detections": [...]
    },
    "retrieved_regulations": ["JGJ80-2016-4.1.1", "JGJ80-2016-5.1.2"]
  }
]
```

**关键字段**:
- `conversations`: 对话格式，用于训练
- `teacher_response.cot_text`: 教师模型的思维链（蒸馏目标）
- `labels`: 硬标签，用于监督学习
- `spatial_info`: 空间信息，包含各类别的边界框
- `retrieved_regulations`: RAG检索到的相关规范

## 使用步骤

### Step 1: 运行自动标注

```bash
# 设置 API 密钥
export DASHSCOPE_API_KEY="your_api_key_here"

# 运行自动标注
cd scripts/auto_labeling
python qwen3vl_auto_label.py --config config.yaml

# 输出文件：
# - data/auto_annotations/qwen3vl_work_at_height/auto_labels_all.json
# - data/auto_annotations/qwen3vl_work_at_height/visualizations/
# - data/auto_annotations/qwen3vl_work_at_height/safety_reports/
```

### Step 2: 准备蒸馏数据

```bash
# 运行数据转换
python scripts/data/prepare_distillation.py \
    --input_dir data/auto_annotations/qwen3vl_work_at_height \
    --output_path data/processed/distillation_train.json \
    --teacher_api dashscope \
    --workers 4

# 参数说明：
# --input_dir: 自动标注输出目录
# --output_path: 蒸馏训练数据输出路径
# --teacher_api: 教师模型 API (默认 dashscope)
# --no_rag: 禁用 RAG 检索
# --regenerate_cot: 重新生成思维链（默认使用自动标注阶段的思维链）
```

### Step 3: 运行蒸馏训练

```bash
# 运行训练
python src/training/train.py \
    --train_data data/processed/distillation_train.json \
    --output_dir models/student \
    --student_model Qwen/Qwen3-VL-8B-Instruct \
    --batch_size 4 \
    --epochs 3 \
    --use_distillation \
    --distill_alpha 0.4 \
    --distill_beta 0.3 \
    --distill_gamma 0.3 \
    --use_lora \
    --lora_rank 64
```

## 数据验证

运行验证脚本检查数据格式：

```bash
python scripts/data/validate_distillation_pipeline.py \
    --auto_label_file data/auto_annotations/qwen3vl_work_at_height/auto_labels_all.json \
    --distillation_file data/processed/distillation_train.json \
    --show_sample
```

## 常见问题

### Q1: 自动标注的 reasoning 字段为空？

**A**: 确保在 `qwen3vl_auto_label.py` 中调用 API 时启用了 `enable_thinking=True`：

```python
response = self.client.call(
    model=self.model_config['name'],
    messages=messages,
    enable_thinking=True  # 必须启用
)
```

### Q2: 如何确保头盔标注精度？

**A**: 
1. 使用详细的类别定义提示词（已配置在 `config.yaml`）
2. 添加头盔特征描述和常见误判案例
3. 代码中添加了头盔宽高比校验
4. 建议人工审核头盔标注结果

### Q3: 蒸馏训练需要多少数据？

**A**: 
- 最少：100-200 张（用于测试）
- 推荐：500-1000 张（基本可用）
- 最佳：2000-5000 张（高质量模型）

### Q4: 是否可以使用已有的思维链？

**A**: 可以！`prepare_distillation.py` 默认使用自动标注阶段保存的 `reasoning` 字段，无需重新调用 API，节省成本。

如果需要重新生成：
```bash
python scripts/data/prepare_distillation.py --regenerate_cot ...
```

### Q5: 如何检查数据格式是否正确？

**A**: 使用 schema 中提供的验证函数：

```python
from src.data.schema import validate_distillation_dataset

# 验证最终训练数据
is_valid = validate_distillation_dataset("data/processed/distillation_train.json")
```

## 相关文件

- `src/data/schema.py` - 数据格式定义
- `scripts/auto_labeling/qwen3vl_auto_label.py` - 自动标注脚本
- `scripts/data/prepare_distillation.py` - 数据转换脚本
- `scripts/data/validate_distillation_pipeline.py` - 数据验证脚本
- `src/training/train.py` - 蒸馏训练脚本
