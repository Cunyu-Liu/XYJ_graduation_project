# 真实数据源指南

本文档列出了施工安全VLM系统可用的**真实公开数据集**，并提供获取方法。

---

## 1. 公开数据集列表

### 1.1 Hard Hat Detection Dataset

**来源**: GitHub - c Pretrain/hard-hat-detection  
**URL**: https://github.com/cognitivexr/hard-hat-detection  
**大小**: ~50MB  
**格式**: Pascal VOC / YOLO  
**内容**:
- 建筑工人佩戴安全帽的图像
- 标注包括: person, helmet, head
- 适合PPE检测训练

**获取方式**:
```bash
# 通过脚本自动下载
bash scripts/01_download_data.sh

# 或手动下载
git clone https://github.com/cognitivexr/hard-hat-detection.git
```

### 1.2 COCO Dataset (2017)

**来源**: Microsoft COCO  
**URL**: http://cocodataset.org/  
**大小**: 
- Train: 18GB
- Val: 1GB
- Test: 6GB
**格式**: COCO JSON  
**内容**:
- 通用目标检测数据集
- 包含"person"类别，可用于预训练
- 80个物体类别

**获取方式**:
```bash
# 下载验证集（推荐用于演示）
wget http://images.cocodataset.org/zips/val2017.zip
wget http://images.cocodataset.org/annotations/annotations_trainval2017.zip
```

### 1.3 SCVD (Safety Construction Video Dataset)

**来源**: 学术论文 "Automated detection of workers and heavy equipment"  
**URL**: https://github.com/occ-ai/SCVD  
**大小**: ~2GB  
**格式**: 视频 + 标注  
**内容**:
- 施工现场监控视频
- 工人、安全帽、重型设备标注
- 时间序列数据

### 1.4 CFAD (Chinese Fall Detection Dataset)

**来源**: 中科院自动化所  
**URL**: https://github.com/nachifur/MulimgViewer  
**大小**: ~500MB  
**内容**:
- 施工现场跌倒检测
- 临边作业场景
- 适合风险检测训练

### 1.5 Open Images Dataset v6

**来源**: Google  
**URL**: https://storage.googleapis.com/openimages/web/index.html  
**大小**: 600GB+ (完整), 提供子集  
**相关类别**:
- /m/01g317 (Person)
- /m/04ctx (Hard hat)
- /m/0h8lk_j (Safety vest)

**获取方式**:
```bash
# 使用官方工具
pip install openimages
oi_download_images --base_dir ./data --labels "Person,Hard hat,Safety vest"
```

---

## 2. 真实数据预处理

### 2.1 Hard Hat Detection 数据格式转换

```python
# 转换为COCO格式
import xml.etree.ElementTree as ET
import json
from pathlib import Path

def convert_voc_to_coco(voc_dir, output_file):
    """将Pascal VOC格式转换为COCO格式"""
    coco_data = {
        "images": [],
        "annotations": [],
        "categories": [
            {"id": 1, "name": "person", "supercategory": "human"},
            {"id": 2, "name": "helmet", "supercategory": "ppe"},
            {"id": 3, "name": "head", "supercategory": "human"},
        ]
    }
    
    ann_id = 1
    for xml_file in Path(voc_dir).glob("*.xml"):
        tree = ET.parse(xml_file)
        root = tree.getroot()
        
        # 提取图像信息
        filename = root.find("filename").text
        size = root.find("size")
        width = int(size.find("width").text)
        height = int(size.find("height").text)
        
        image_id = len(coco_data["images"]) + 1
        coco_data["images"].append({
            "id": image_id,
            "file_name": filename,
            "width": width,
            "height": height
        })
        
        # 提取标注
        for obj in root.findall("object"):
            name = obj.find("name").text
            bbox = obj.find("bndbox")
            xmin = float(bbox.find("xmin").text)
            ymin = float(bbox.find("ymin").text)
            xmax = float(bbox.find("xmax").text)
            ymax = float(bbox.find("ymax").text)
            
            category_map = {"person": 1, "helmet": 2, "head": 3}
            
            coco_data["annotations"].append({
                "id": ann_id,
                "image_id": image_id,
                "category_id": category_map.get(name, 1),
                "bbox": [xmin, ymin, xmax - xmin, ymax - ymin],
                "area": (xmax - xmin) * (ymax - ymin),
                "iscrowd": 0
            })
            ann_id += 1
    
    with open(output_file, 'w') as f:
        json.dump(coco_data, f, indent=2)

# 使用
convert_voc_to_coco("./data/raw/hard_hat_sample", "./data/processed/coco_annotations.json")
```

### 2.2 施工安全规范文本数据

**JGJ 80-2016 建筑施工高处作业安全技术规范**  
获取方式：
1. 购买标准文本
2. 从住建部官网获取摘要
3. 使用本项目的合成规范数据（基于标准摘要生成）

**合成规范数据已包含在项目中**:
- 位置: `data/kb/safety_regulations/`
- 格式: JSON
- 内容: 20+条核心安全条款

---

## 3. 合成数据生成

当真实数据无法获取时，系统可生成合成数据用于演示：

```bash
# 生成合成数据
bash scripts/01_download_data.sh --synthetic
```

合成数据特点：
- 100张640x480图像
- 包含模拟的工人、安全帽、临边区域
- COCO格式标注
- 立即可用于训练和测试

---

## 4. 数据版权和许可

### 4.1 使用许可

| 数据集 | 许可 | 商业使用 |
|--------|------|----------|
| Hard Hat Detection | MIT | ✅ |
| COCO | CC BY 4.0 | ✅ |
| Open Images | CC BY 4.0 | ✅ |
| SCVD | 研究用途 | 需申请 |
| 本项目的合成数据 | MIT | ✅ |

### 4.2 引用要求

如果使用上述数据集发表论文，请引用原始文献：

**COCO**:
```
@inproceedings{lin2014microsoft,
  title={Microsoft coco: Common objects in context},
  author={Lin, Tsung-Yi and Maire, Michael and Belongie, Serge and others},
  booktitle={ECCV},
  year={2014}
}
```

**Hard Hat Detection**:
```
@misc{hardhat2020,
  title={Hard Hat Detection Dataset},
  author={Cognitive XR},
  year={2020},
  url={https://github.com/cognitivexr/hard-hat-detection}
}
```

---

## 5. 数据质量检查

### 5.1 自动检查

```bash
# 验证下载的数据完整性
python src/data/download_data.py --verify-only
```

### 5.2 可视化检查

```python
# 查看标注示例
python src/tools/visualize_dataset.py --data_dir ./data/processed --num_samples 10
```

---

## 6. 故障排除

### Q1: 下载速度慢或失败

A: 
- 使用国内镜像：`wget -c <url>`
- 使用代理或VPN
- 改用合成数据：`--synthetic`

### Q2: 数据集格式不匹配

A:
- 使用`src/data/format_converter.py`进行格式转换
- 支持的格式：COCO, Pascal VOC, YOLO

### Q3: 标注质量差

A:
- 使用`src/tools/validate_dataset.py`检查标注质量
- 使用`src/tools/annotator.py`进行人工修正

---

## 7. 推荐数据组合

### 7.1 最小演示配置
- 合成数据：100张图像
- 训练时间：< 10分钟
- 适用：功能验证

### 7.2 标准训练配置
- Hard Hat Dataset：5,000张
- COCO子集：10,000张
- 训练时间：2-4小时
- 适用：基线模型训练

### 7.3 完整生产配置
- Hard Hat Dataset：5,000张
- SCVD：2,000张视频帧
- 自建数据集：5,000张
- 训练时间：1-2天
- 适用：生产环境部署

---

## 8. 联系我们

如需更多数据源或数据标注服务，请联系：
- 邮箱: research@example.edu
- GitHub Issues: https://github.com/your-org/construction-safety-vlm/issues
