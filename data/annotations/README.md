# 标注文件目录

本目录包含施工安全数据集的标注文件，采用COCO扩展格式。

## 文件说明

| 文件 | 说明 | 生成方式 |
|-----|------|---------|
| `instances_train.json` | 训练集标注 | split_dataset.py 生成 |
| `instances_val.json` | 验证集标注 | split_dataset.py 生成 |
| `instances_test.json` | 测试集标注 | split_dataset.py 生成 |
| `example_extended_coco.json` | 格式示例 | annotation_format.py 生成 |
| `spatial_relations.json` | 空间关系标注（可选） | 标注工具导出 |

## COCO扩展格式

在标准COCO格式基础上，增加了以下扩展字段：

### 1. 标注扩展字段 (annotation.attributes)

```json
{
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
```

### 2. 空间关系 (spatial_relations)

```json
{
  "spatial_relations": [
    {
      "id": "rel_001",
      "subject_id": 1,      // 人员标注ID
      "object_id": 2,       // 环境危险源标注ID
      "relation_type": "near",
      "distance_pixels": 45,
      "distance_meters": 0.8,
      "risk_trigger": true
    }
  ]
}
```

## 类别定义

| ID | 名称 | 超类 | 说明 |
|---|------|-----|------|
| 1 | person | human | 人员 |
| 2 | helmet | ppe | 安全帽 |
| 3 | vest | ppe | 反光背心 |
| 4 | harness | ppe | 安全带 |
| 5 | edge | environment | 临边 |
| 6 | opening | environment | 洞口 |
| 7 | guardrail | environment | 防护栏 |
| 8 | scaffold | environment | 脚手架 |

## 标注工具

推荐使用LabelStudio进行标注：

```bash
pip install label-studio
label-studio start
```

配置模板见 `configs/label_config.xml`

## 数据验证

标注完成后务必运行验证：

```bash
python src/data/validate_annotations.py instances_train.json
```

验证内容包括：
- 结构完整性
- 类别ID有效性
- 边界框有效性
- 空间关系完整性
- 风险分布平衡性
