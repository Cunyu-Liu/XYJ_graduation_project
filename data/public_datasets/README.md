# 公开数据集

本目录包含用于 Construction Safety VLM 项目的公开数据集。

## 数据集列表

### 1. Work at Height Safety Dataset (DST2189)

**路径**: `work_at_height_safety/`

**描述**: 专门用于高处作业安全检测的目标检测数据集，包含 12,712 张图片，66,859 个标注框。

**类别**:
- mewp (高空作业平台)
- person (人员)
- harness (安全带)
- helmet (安全帽)
- scaffolding (脚手架)
- ladder (梯子)

**格式**: COCO, YOLO, Pascal VOC

**统计信息**:
| 划分 | 图片数 | 标注框数 |
|------|--------|----------|
| Train | 8,898 | 46,986 |
| Valid | 2,543 | 13,168 |
| Test | 1,271 | 6,705 |

**详细文档**: 见 `work_at_height_safety/README.md`

## 使用方法

```python
from pathlib import Path

# 数据集根目录
dataset_dir = Path('./work_at_height_safety')

# COCO 格式标注
import json
with open(dataset_dir / 'train_coco.json') as f:
    annotations = json.load(f)

# YOLO 格式标注
label_path = dataset_dir / 'labels' / 'train' / 'xxx.txt'
```

## 添加新数据集

1. 将数据集下载到本目录
2. 创建符号链接或复制数据
3. 添加数据集说明到本 README
4. 更新项目配置文件
