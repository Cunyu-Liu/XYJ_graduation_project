# 数据管理模块

本目录包含施工安全数据管理的全部功能模块。

## 模块清单

| 文件 | 功能 | 使用场景 |
|------|------|---------|
| `download_datasets.py` | 下载公开数据集 | 获取SHWD、COCO等 |
| `annotation_format.py` | COCO扩展格式定义 | 数据结构规范 |
| `split_dataset.py` | 时间划分策略 | 避免数据泄露 |
| `augmentation.py` | 数据增强 | 工地场景特定增强 |
| `validate_annotations.py` | 数据验证 | 质量检查 |
| `human_in_the_loop.py` | 人机协同标注 | 本地30B模型标注 |
| `cot_label_generator.py` | CoT标签生成 | 结构化推理标签 |
| `auto_labeling.py` | **API自动标注** | **云端VLM标注（推荐）** |

## 推荐使用流程

### 方案1：API自动标注（推荐，无需显卡）

```bash
# Step 1: 准备图片
mkdir -p data/raw/unlabeled
cp your_images/*.jpg data/raw/unlabeled/

# Step 2: 设置API密钥
export DASHSCOPE_API_KEY="sk-xxx"

# Step 3: 批量标注
python src/data/auto_labeling.py --label \
    --input_dir data/raw/unlabeled \
    --limit 1000 \
    --conf_threshold 0.85

# Step 4: 人工审核
python src/data/auto_labeling.py --verify

# Step 5: 转换为训练格式
python src/data/auto_labeling.py --convert
```

### 方案2：本地30B模型标注（需要A100显卡）

```bash
# 使用本地大模型（需要30GB+显存）
python scripts/human_in_the_loop_demo.py
```

## 成本对比（1000张图片）

| 方案 | 成本 | 硬件要求 | 速度 |
|------|------|---------|------|
| API自动标注 | ~￥20-150 | 无 | ~2-3小时 |
| 本地30B模型 | ￥0（自有） | A100 40GB | ~1-2小时 |
| 纯人工标注 | ~￥25,000 | 无 | ~500小时 |

**推荐**: API方案（成本低、无需硬件、质量高）

## 快速命令参考

```bash
# 下载公开数据集
python src/data/download_datasets.py --dataset all

# 验证标注质量
python src/data/validate_annotations.py data/annotations/instances_train.json

# 划分数据集（时间划分）
python src/data/split_dataset.py data/annotations/full.json --split-by-site

# 生成成本报告
python src/data/human_in_the_loop.py --cost-report --num-images 1000
```

## 详细文档

- [自动标注系统指南](../../docs/AUTO_LABELING_GUIDE.md)
- [数据管理指南](../../docs/DATA_MANAGEMENT_GUIDE.md)
- [人机协同标注](../../docs/HUMAN_IN_THE_LOOP.md)
