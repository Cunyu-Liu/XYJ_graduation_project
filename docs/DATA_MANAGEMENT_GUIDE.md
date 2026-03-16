# 数据管理快速参考指南

## 数据管理完整流程

### 1. 数据获取

#### 1.1 下载公开数据集

```bash
# 下载所有推荐数据集
python src/data/download_datasets.py --dataset all

# 仅下载SHWD
python src/data/download_datasets.py --dataset shwd

# 仅下载COCO 2017
python src/data/download_datasets.py --dataset coco

# 从Kaggle下载CSS（需配置kaggle.json）
python src/data/download_datasets.py --dataset css
```

#### 1.2 自建数据采集

**授权流程**:
1. 填写 `data/self_collected/DATA_AGREEMENT.md`
2. 获得施工单位签字盖章
3. 扫描存档

**采集要求**:
- 优先采集背影/侧面
- 避免拍摄可识别面部
- 遵守现场安全规定

### 2. 数据标注

#### 2.1 启动LabelStudio

```bash
pip install label-studio
label-studio start
```

#### 2.2 导入配置

在LabelStudio界面中导入 `configs/label_config.xml`

#### 2.3 导出标注

导出格式选择 **COCO**，保存到 `data/annotations/`

### 3. 数据划分

**⚠️ 严禁随机划分！使用以下命令进行时间划分：**

```bash
# 按时间划分
python src/data/split_dataset.py \
    data/annotations/full_dataset.json \
    --output data/annotations \
    --train-ratio 0.7 \
    --val-ratio 0.15 \
    --test-ratio 0.15

# 按工地划分（推荐：测试集使用未见过的工地）
python src/data/split_dataset.py \
    data/annotations/full_dataset.json \
    --output data/annotations \
    --split-by-site
```

### 4. 数据验证

```bash
# 验证训练集
python src/data/validate_annotations.py data/annotations/instances_train.json

# 验证验证集
python src/data/validate_annotations.py data/annotations/instances_val.json

# 验证测试集
python src/data/validate_annotations.py data/annotations/instances_test.json

# 仅输出统计信息
python src/data/validate_annotations.py data/annotations/instances_train.json --stats-only
```

### 5. 数据增强

```python
from src.data.augmentation import get_training_augmentation, SpatialRelationAugmentor
import cv2

# 获取增强管道
transform = get_training_augmentation()

# 读取图像
image = cv2.imread("image.jpg")
image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

# 应用增强
result = transform(
    image=image,
    bboxes=[[100, 100, 50, 80]],  # COCO格式 [x, y, width, height]
    category_ids=[1]
)
```

### 6. 规范知识库构建

```python
from src.core.rag_system.retriever import SafetyRegulationRetriever

# 构建索引
retriever = SafetyRegulationRetriever(
    knowledge_base_dir="data/knowledge_base/regulations"
)
retriever.build_index(
    output_path="data/knowledge_base/vector_index/regulation_index.faiss"
)

# 检索规范
results = retriever.retrieve(
    scene_description="工人未戴安全帽在临边作业",
    top_k=3
)
```

## 数据结构速查

### COCO扩展格式

```json
{
  "info": {
    "description": "Construction Safety Dataset",
    "version": "1.0",
    "year": 2024
  },
  "images": [
    {
      "id": 1,
      "file_name": "site_001_20240115.jpg",
      "height": 1080,
      "width": 1920,
      "date_captured": "2024-01-15T09:30:00",
      "site_id": "site_001"
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [100, 200, 50, 180],
      "area": 9000,
      "attributes": {
        "ppe_status": {
          "helmet": false,
          "vest": true,
          "harness": false
        },
        "activity": "standing",
        "risk_level": 2
      }
    }
  ],
  "categories": [
    {"id": 1, "name": "person", "supercategory": "human"},
    {"id": 2, "name": "helmet", "supercategory": "ppe"},
    {"id": 3, "name": "vest", "supercategory": "ppe"},
    {"id": 4, "name": "harness", "supercategory": "ppe"},
    {"id": 5, "name": "edge", "supercategory": "environment"}
  ],
  "spatial_relations": [
    {
      "id": "rel_001",
      "subject_id": 1,
      "object_id": 2,
      "relation_type": "violates",
      "distance_pixels": 30,
      "distance_meters": 0.6,
      "risk_trigger": true
    }
  ]
}
```

### 类别定义

| ID | 名称 | 标注方式 | 属性 |
|---|------|---------|------|
| 1 | person | 矩形框 | ppe_status, activity |
| 2 | helmet | 矩形框 | - |
| 3 | vest | 矩形框 | - |
| 4 | harness | 矩形框 | - |
| 5 | edge | 多边形 | edge_type, has_guardrail |
| 6 | opening | 多边形 | opening_type |
| 7 | guardrail | 多边形 | guardrail_height |
| 8 | scaffold | 多边形 | - |

### 风险等级

| 等级 | 名称 | 颜色 | 典型场景 |
|-----|------|-----|---------|
| 0 | 低 | 🟢 | 安全帽带未系紧 |
| 1 | 中 | 🟡 | 梯子角度不合适 |
| 2 | 高 | 🟠 | 未戴安全帽、临边无防护 |
| 3 | 极高 | 🔴 | 无安全带高空作业 |

## 常见问题

### Q1: 如何处理标注中的边界框越界问题？

**A**: 数据验证工具会自动检测越界问题。修复方法：
1. 手动修正标注
2. 使用脚本自动裁剪：`scripts/fix_bbox.py`

### Q2: 空间关系距离如何计算？

**A**: 使用 `SpatialRelationAugmentor` 自动计算：

```python
augmentor = SpatialRelationAugmentor(pixel_to_meter_ratio=0.01)
distance = augmentor._compute_bbox_distance(bbox1, bbox2)
```

### Q3: 数据增强后空间关系如何更新？

**A**: 增强后需要重新计算距离：

```python
augmentor = SpatialRelationAugmentor(pixel_to_meter_ratio=0.01)
updated_relations = augmentor.recalculate_distances_after_transform(
    transformed_annotations, original_relations
)
```

### Q4: 如何添加新的规范条款？

**A**: 
1. 编辑 `data/knowledge_base/regulations/` 下的Markdown文件
2. 运行索引构建脚本
3. 验证检索效果

### Q5: 测试集应该如何选择？

**A**: **必须使用时间划分或工地划分**：
- 时间划分：测试集是最新的数据
- 工地划分：测试集是未见过的工地
- 严禁随机划分！

## 伦理合规检查清单

- [ ] 公开数据集使用符合许可协议
- [ ] 自建数据采集获得书面授权
- [ ] 人员面部已做模糊化处理
- [ ] 数据本地存储，不上传云端
- [ ] 数据使用期限已明确（至2026年6月）
- [ ] 论文发表前进行隐私审查

## 联系方式

如有数据相关问题，请联系：
- 项目负责人: 夏艺嘉
- 指导教师: 刘康宁
- 院系: 重庆交通大学经济与管理学院
