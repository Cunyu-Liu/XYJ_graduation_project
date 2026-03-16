# Data Format Specification

## Overview

This document describes the data formats used in the Construction Safety VLM project.

## Annotation Format (COCO Compatible)

### File Structure

```json
{
  "images": [...],
  "annotations": [...],
  "categories": [...],
  "spatial_relations": [...]
}
```

### Image Entry

```json
{
  "id": 1,
  "file_name": "scene_001.jpg",
  "width": 1920,
  "height": 1080,
  "path": "/data/raw/scene_001.jpg",
  "metadata": {
    "capture_time": "2024-03-10T10:00:00",
    "camera_id": "cam_01",
    "location": "Building A, Floor 3"
  }
}
```

### Annotation Entry

#### Bounding Box

```json
{
  "id": 1,
  "image_id": 1,
  "category_id": 1,
  "bbox": [100.0, 200.0, 50.0, 80.0],
  "area": 4000.0,
  "iscrowd": 0,
  "attributes": {
    "wearing_helmet": true,
    "wearing_harness": false,
    "occluded": false
  }
}
```

**BBox format:** `[x, y, width, height]` where:
- `x`: Top-left x coordinate
- `y`: Top-left y coordinate
- `width`: Box width
- `height`: Box height

#### Polygon (for edges/openings)

```json
{
  "id": 2,
  "image_id": 1,
  "category_id": 4,
  "segmentation": [[100, 100, 200, 100, 200, 200, 100, 200]],
  "area": 10000.0,
  "attributes": {
    "has_guardrail": false,
    "edge_type": "floor_opening"
  }
}
```

### Category Definitions

```json
{
  "categories": [
    {"id": 1, "name": "person", "supercategory": "human"},
    {"id": 2, "name": "helmet", "supercategory": "ppe"},
    {"id": 3, "name": "vest", "supercategory": "ppe"},
    {"id": 4, "name": "edge", "supercategory": "hazard"},
    {"id": 5, "name": "opening", "supercategory": "hazard"},
    {"id": 6, "name": "guardrail", "supercategory": "protection"}
  ]
}
```

### Spatial Relations

```json
{
  "spatial_relations": [
    {
      "subject_id": 1,
      "object_id": 2,
      "relation_type": "wearing",
      "confidence": 0.95
    },
    {
      "subject_id": 1,
      "object_id": 4,
      "relation_type": "approaching",
      "confidence": 0.88
    }
  ]
}
```

**Relation types:**
- `wearing`: Subject is wearing object (PPE)
- `approaching`: Subject is approaching object (hazard)
- `protected_by`: Subject is protected by object
- `near`: General spatial proximity

## Processed Data Format

### PyTorch Dataset

Saved as `.pt` files:

```python
{
  "features": torch.Tensor,      # [N, D] feature matrix
  "labels": torch.Tensor,        # [N] label indices
  "metadata": List[Dict],        # Metadata for each sample
  "split_indices": {
    "train": List[int],
    "val": List[int],
    "test": List[int]
  }
}
```

### Data Report

Generated during preprocessing:

```json
{
  "original_samples": 10000,
  "final_samples": 9500,
  "removed_samples": 500,
  "removal_rate": 0.05,
  "missing_value_count": {
    "feature_a": 100,
    "feature_b": 50
  },
  "outlier_count": 200,
  "duplicate_count": 150,
  "processing_steps": ["fit", "transform"],
  "timestamp": "2024-03-10T12:00:00"
}
```

## Model Output Format

### Detection Output

```json
{
  "detections": [
    {
      "type": "person",
      "bbox": [100, 200, 50, 80],
      "confidence": 0.95,
      "track_id": 1,
      "ppe_status": {
        "helmet": true,
        "vest": true,
        "harness": false
      }
    }
  ],
  "hazards": [
    {
      "type": "edge",
      "polygon": [[0, 0], [100, 0], [100, 10], [0, 10]],
      "confidence": 0.88
    }
  ]
}
```

### Risk Assessment Output

```json
{
  "risk_id": "risk_001",
  "risk_level": 3,
  "risk_level_name": "HIGH",
  "risk_score": 0.85,
  "triggered_rules": ["JGJ80-2016-4.1.1", "JGJ80-2016-5.1.1"],
  "distance_to_hazard": 0.8,
  "relative_position": "approaching_edge",
  "confidence": 0.92
}
```

## Import/Export

### From LabelImg

Convert LabelImg XML annotations:

```bash
python src/tools/convert_labelimg.py \
  --input_dir ./annotations/xml \
  --output ./annotations/coco.json
```

### To COCO

The native format is already COCO-compatible. Use standard COCO tools:

```python
from pycocotools.coco import COCO

coco = COCO('annotations.json')
```

### CSV Export

For Excel analysis:

```bash
python src/tools/export_csv.py \
  --input ./annotations/coco.json \
  --output ./annotations/data.csv
```

## Validation

Validate annotation format:

```bash
python src/tools/validate_dataset.py \
  --annotations ./annotations/coco.json \
  --image_dir ./images
```

Expected output:
```
Validation Results:
  Valid: True
  Images: 1000
  Annotations: 5000
  Issues: []
```
