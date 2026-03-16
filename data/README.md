# 数据目录说明

本目录包含施工安全智能识别系统的全部数据，遵循严格的数据管理规范。

## 目录结构

```
data/
├── raw/                    # 原始数据（永不修改）
│   ├── public/            # 公开数据集（SHWD, CSS, COCO等）
│   └── crawled/           # 网络爬取数据
├── annotations/           # 标注文件（COCO扩展格式）
│   ├── instances_train.json
│   ├── instances_val.json
│   ├── instances_test.json
│   └── spatial_relations.json
├── processed/             # 预处理后数据（代码生成）
│   ├── train/
│   ├── val/
│   └── test/
├── knowledge_base/        # RAG知识库（非图像数据）
│   ├── regulations/       # 安全规范文档（Markdown）
│   └── vector_index/      # 向量索引（FAISS生成）
├── self_collected/        # 自建数据集
│   ├── DATA_AGREEMENT.md  # 数据授权书模板
│   ├── ETHICS_STATEMENT.md # 伦理合规声明
│   └── authorized_sites/  # 按工地分文件夹
└── public_datasets/       # 公开数据集下载目录
```

## 重要说明

### 1. 数据划分原则

**严禁随机划分！** 使用 `src/data/split_dataset.py` 进行时间划分：

- **训练集**: 70%（早期数据）
- **验证集**: 15%（中期数据）
- **测试集**: 15%（最新数据/未见工地）

### 2. 数据安全

- 原始图像存储于本地，不上传云端
- 人员面部已做模糊化处理
- 数据保存期限：至2026年6月

### 3. 标注格式

使用COCO扩展格式，支持空间关系标注：

```json
{
  "images": [...],
  "annotations": [...],
  "categories": [...],
  "spatial_relations": [...]  // 扩展字段
}
```

### 4. 快速开始

1. **下载公开数据集**:
   ```bash
   python src/data/download_datasets.py --dataset all
   ```

2. **验证标注**:
   ```bash
   python src/data/validate_annotations.py data/annotations/instances_train.json
   ```

3. **划分数据集**:
   ```bash
   python src/data/split_dataset.py data/annotations/full_dataset.json --split-by-site
   ```

## 伦理合规

- 所有自建数据已获得书面授权（见 `self_collected/DATA_AGREEMENT.md`）
- 公开数据集使用遵循原始许可协议
- 详细伦理声明见 `self_collected/ETHICS_STATEMENT.md`
