# 自动标注系统使用指南

## 概述

本系统通过调用云端VLM API（阿里云DashScope、OpenRouter等），无需本地30B显存，低成本快速生成高质量CoT标注数据。

**核心优势**:
- 无需本地大模型（省显卡）
- 成本低（约￥0.02-0.15/张）
- 速度快（支持并发）
- 质量高（CoT推理标签）

---

## 快速开始

### Step 1: 准备未标注图片

```bash
# 创建目录
mkdir -p data/raw/unlabeled

# 复制图片（网络爬取、公开数据集未标注部分）
cp /path/to/crawled_images/*.jpg data/raw/unlabeled/
cp /path/to/crawled_images/*.png data/raw/unlabeled/

# 查看数量
ls data/raw/unlabeled/*.jpg | wc -l
```

**图片要求**:
- 格式：JPG、PNG、BMP
- 分辨率：建议 ≥640x480
- 内容：施工场景（人员、临边、洞口等）

---

### Step 2: 运行自动标注

#### 2.1 设置API密钥

**方式1：阿里云DashScope（推荐， cheapest）**
```bash
export DASHSCOPE_API_KEY="sk-xxx"
```
获取方式：https://dashscope.aliyun.com/

**方式2：OpenRouter**
```bash
export OPENROUTER_API_KEY="sk-xxx"
```
获取方式：https://openrouter.ai/

**方式3：OpenAI GPT-4V**
```bash
export OPENAI_API_KEY="sk-xxx"
```

#### 2.2 批量标注

```bash
# 使用DashScope（推荐）
python src/data/auto_labeling.py --label \
    --input_dir data/raw/unlabeled \
    --output_dir data/auto_annotations \
    --provider dashscope \
    --limit 1000 \
    --conf_threshold 0.85 \
    --workers 4
```

**参数说明**:
| 参数 | 说明 | 默认值 |
|-----|------|-------|
| `--provider` | API提供商 | dashscope |
| `--limit` | 最大处理数量 | 全部 |
| `--conf_threshold` | 置信度阈值（只保留≥此值的） | 0.0 |
| `--workers` | 并发数（API支持时） | 4 |

**成本估算**（1000张）:
| 提供商 | 单价 | 1000张成本 | 速度 |
|-------|------|-----------|------|
| DashScope | ~￥0.02/张 | ~￥20 | ~2秒/张 |
| OpenRouter | ~￥0.05/张 | ~￥50 | ~3秒/张 |
| OpenAI | ~￥0.15/张 | ~￥150 | ~2秒/张 |

#### 2.3 查看结果

```bash
ls data/auto_annotations/

# 输出：
# auto_labels_all.json          # 全部结果
# auto_labels_auto_pass.json    # 高置信度（≥0.85）
# auto_labels_need_review.json  # 需要审核（0.6-0.85）
# auto_label_report.json        # 统计报告
```

查看报告：
```bash
cat data/auto_annotations/auto_label_report.json | python -m json.tool
```

---

### Step 3: 人工审核（关键质量控制）

```bash
python src/data/auto_labeling.py --verify \
    --output_dir data/auto_annotations
```

**审核界面说明**:
```
[1/350] 图片: site_001_20240115_001
置信度: 0.88
风险等级: 高

CoT推理:
## 步骤1: 观察
图片中有2名作业人员...（显示前500字）

违规条款: ['JGJ_80_2016_4.1.1']
整改建议: ['立即设置防护栏杆']

审核结果 [y/n/s/q]: 
```

**操作说明**:
- `y` - 正确，无需修改
- `n` - 需要修正（会提示输入修正内容）
- `s` - 跳过
- `q` - 退出保存

**审核策略**:
1. **优先审核高风险**（风险等级≥2）
2. **关注置信度0.6-0.85的样本**
3. **简单场景快速确认**（y）
4. **复杂场景仔细核对**（n+修正）

**目标**: 审核200-300张，确保训练数据质量

---

### Step 4: 转换为训练格式

```bash
python src/data/auto_labeling.py --convert \
    --output_dir data/auto_annotations \
    --output_file data/processed/distillation_train.json
```

**输出格式**:
```json
[
  {
    "image_id": "site_001_20240115_001",
    "image_path": "data/raw/unlabeled/site_001_20240115_001.jpg",
    "input_prompt": "分析施工现场图片，进行安全风险评估：",
    "soft_labels": {
      "risk_level_probs": [0.05, 0.05, 0.85, 0.05],
      "cot_reasoning": "## 步骤1: 观察..."
    },
    "hard_labels": {
      "risk_level": 2,
      "risk_level_name": "高",
      "violated_rules": ["JGJ_80_2016_4.1.1"],
      "rectification_suggestions": ["立即设置防护栏杆"]
    },
    "confidence": 0.88,
    "verified": true
  }
]
```

**说明**:
- `soft_labels`: 教师模型的软标签（概率分布），用于蒸馏
- `hard_labels`: 硬标签（人工修正后的），用于监督学习
- `verified`: 是否经过人工审核

---

## 完整工作流示例

```bash
#!/bin/bash
# auto_labeling_workflow.sh

set -e

# 配置
INPUT_DIR="data/raw/unlabeled"
OUTPUT_DIR="data/auto_annotations"
LIMIT=1000
CONF_THRESHOLD=0.85

# Step 1: 检查API密钥
if [ -z "$DASHSCOPE_API_KEY" ]; then
    echo "错误: 请设置 DASHSCOPE_API_KEY"
    exit 1
fi

# Step 2: 自动标注
echo "=== Step 2: 自动标注 ==="
python src/data/auto_labeling.py --label \
    --input_dir $INPUT_DIR \
    --output_dir $OUTPUT_DIR \
    --provider dashscope \
    --limit $LIMIT \
    --conf_threshold $CONF_THRESHOLD \
    --workers 4

# Step 3: 人工审核（交互式）
echo "=== Step 3: 人工审核 ==="
echo "请运行以下命令进行审核："
echo "python src/data/auto_labeling.py --verify --output_dir $OUTPUT_DIR"
echo "按回车继续..."
read

# Step 4: 转换为训练格式
echo "=== Step 4: 转换为训练格式 ==="
python src/data/auto_labeling.py --convert \
    --output_dir $OUTPUT_DIR \
    --output_file data/processed/distillation_train.json

echo "✓ 完成！训练数据已生成: data/processed/distillation_train.json"
```

---

## 高级用法

### 自定义提示词

编辑 `src/data/auto_labeling.py` 中的 `_build_prompt` 方法：

```python
def _build_prompt(self) -> str:
    return """你的自定义提示词..."""
```

### 批量审核（非交互式）

创建审核脚本 `scripts/batch_verify.py`:

```python
from src.data.auto_labeling import AutoLabelingPipeline

pipeline = AutoLabelingPipeline()

# 加载需要审核的数据
results = pipeline.load_for_review("data/auto_annotations")

# 批量审核逻辑
for result in results:
    # 自定义审核规则
    if result.risk_level >= 2 and result.confidence < 0.7:
        result.verified = True
        result.is_correct = True
    # ...

pipeline.save_verified(results)
```

### 多轮迭代标注

```bash
# 第一轮：高置信度阈值
python src/data/auto_labeling.py --label --conf_threshold 0.9

# 人工审核
python src/data/auto_labeling.py --verify

# 训练学生模型
python src/training/distill.py

# 第二轮：用学生模型辅助标注（主动学习）
python src/data/active_learning.py --select_uncertain

# 人工重点审核不确定样本
python src/data/auto_labeling.py --verify
```

---

## 常见问题

### Q1: API调用失败怎么办？

**A**: 
1. 检查API密钥：`echo $DASHSCOPE_API_KEY`
2. 检查网络连接
3. 降低并发数：`--workers 1`
4. 查看错误日志

### Q2: 如何降低标注成本？

**A**:
1. 使用DashScope（最便宜）
2. 提高置信度阈值，减少需要审核的样本
3. 先用小批量测试（`--limit 10`）
4. 使用本地模型标注简单场景（可选）

### Q3: 标注质量如何保证？

**A**:
1. 设置合理的置信度阈值（0.85）
2. 人工审核所有中置信度样本
3. 高风险场景必须审核
4. 定期抽样检查已标注数据

### Q4: 支持哪些图片格式？

**A**: JPG、JPEG、PNG、BMP。建议JPG（体积小，传输快）。

### Q5: 可以 resume 中断的标注吗？

**A**: 可以，系统会保存中间结果到 `_temp_results.json`，但建议每批完成后及时保存。

---

## 成本对比

假设需要标注1000张图片：

| 方案 | 成本 | 时间 | 质量 |
|-----|------|------|------|
| 纯人工标注 | ¥25,000 | 500小时 | 依赖标注员 |
| **API自动+人工审核** | **¥100-200** | **10小时** | **专家级** |
| 本地30B模型 | ¥0（自有硬件） | 10小时 | 专家级 |

**结论**: API方案在成本和效率上都是最优选择，适合大多数用户。

---

## 附录

### API密钥获取

**DashScope**:
1. 访问 https://dashscope.aliyun.com/
2. 注册阿里云账号
3. 开通DashScope服务
4. 创建API密钥
5. 充值（支持按量付费）

**OpenRouter**:
1. 访问 https://openrouter.ai/
2. 注册账号
3. 充值（支持信用卡）
4. 创建API密钥

### 相关文件

```
src/data/auto_labeling.py       # 主程序
src/data/human_in_the_loop.py   # 人机协同模块
src/data/cot_label_generator.py # CoT标签生成
```

### 联系方式

如有问题，请联系项目维护者。
