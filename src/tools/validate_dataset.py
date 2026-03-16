#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Dataset validation tool for construction safety datasets.

This module validates annotation consistency and generates dataset statistics.
"""

import json
import logging
from pathlib import Path
from typing import Dict, Any, List, Optional
from collections import defaultdict

import numpy as np

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

logger = logging.getLogger(__name__)


def validate_annotations(annotations_path: Path) -> Dict[str, Any]:
    """
    Validate annotation file for consistency.

    Args:
        annotations_path (Path): Path to COCO format annotations.

    Returns:
        Dict[str, Any]: Validation report.
    """
    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    issues = []
    warnings = []
    
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])
    
    # Check required fields
    if not images:
        issues.append("No images in dataset")
    if not annotations:
        issues.append("No annotations in dataset")
    if not categories:
        issues.append("No categories defined")
    
    # Build category map
    category_ids = {c["id"] for c in categories}
    
    # Validate annotations
    image_ids = {img["id"] for img in images}
    image_dims = {img["id"]: (img["width"], img["height"]) for img in images}
    
    for ann in annotations:
        # Check image exists
        if ann["image_id"] not in image_ids:
            issues.append(f"Annotation {ann['id']} references missing image {ann['image_id']}")
        
        # Check category exists
        if ann["category_id"] not in category_ids:
            issues.append(f"Annotation {ann['id']} has invalid category {ann['category_id']}")
        
        # Validate bbox
        if "bbox" in ann:
            x, y, w, h = ann["bbox"]
            if w <= 0 or h <= 0:
                issues.append(f"Annotation {ann['id']} has invalid bbox dimensions")
            
            # Check bbox within image bounds
            if ann["image_id"] in image_dims:
                img_w, img_h = image_dims[ann["image_id"]]
                if x < 0 or y < 0 or x + w > img_w or y + h > img_h:
                    warnings.append(f"Annotation {ann['id']} bbox extends beyond image")
        
        # Validate segmentation
        if "segmentation" in ann:
            seg = ann["segmentation"]
            if isinstance(seg, list):
                for poly in seg:
                    if len(poly) < 6:  # At least 3 points
                        issues.append(f"Annotation {ann['id']} has invalid polygon")
    
    return {
        "valid": len(issues) == 0,
        "num_images": len(images),
        "num_annotations": len(annotations),
        "num_categories": len(categories),
        "issues": issues,
        "warnings": warnings,
    }


def generate_dataset_report(
    annotations_path: Path,
    image_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """
    Generate comprehensive dataset statistics report.

    Args:
        annotations_path (Path): Path to annotations file.
        image_dir (Optional[Path]): Directory containing images.

    Returns:
        Dict[str, Any]: Dataset statistics report.
    """
    with open(annotations_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    
    images = data.get("images", [])
    annotations = data.get("annotations", [])
    categories = data.get("categories", [])
    
    # Category distribution
    category_counts = defaultdict(int)
    category_areas = defaultdict(list)
    
    for ann in annotations:
        cat_id = ann["category_id"]
        category_counts[cat_id] += 1
        if "area" in ann:
            category_areas[cat_id].append(ann["area"])
    
    # Category name mapping
    cat_names = {c["id"]: c["name"] for c in categories}
    
    # Build distribution report
    category_distribution = {}
    for cat_id, count in category_counts.items():
        areas = category_areas[cat_id]
        category_distribution[cat_names.get(cat_id, f"category_{cat_id}")] = {
            "count": count,
            "percentage": count / len(annotations) * 100 if annotations else 0,
            "avg_area": np.mean(areas) if areas else 0,
            "median_area": np.median(areas) if areas else 0,
        }
    
    # Image statistics
    image_sizes = []
    if image_dir and PIL_AVAILABLE:
        for img in images:
            img_path = image_dir / img["file_name"]
            if img_path.exists():
                with Image.open(img_path) as im:
                    image_sizes.append(im.size)
    
    size_report = {}
    if image_sizes:
        widths, heights = zip(*image_sizes)
        size_report = {
            "avg_width": np.mean(widths),
            "avg_height": np.mean(heights),
            "avg_resolution": np.mean([w * h for w, h in image_sizes]),
        }
    
    # Annotations per image
    ann_per_image = defaultdict(int)
    for ann in annotations:
        ann_per_image[ann["image_id"]] += 1
    
    ann_counts = list(ann_per_image.values())
    
    report = {
        "dataset_name": annotations_path.stem,
        "num_images": len(images),
        "num_annotations": len(annotations),
        "num_categories": len(categories),
        "avg_annotations_per_image": np.mean(ann_counts) if ann_counts else 0,
        "max_annotations_per_image": max(ann_counts) if ann_counts else 0,
        "min_annotations_per_image": min(ann_counts) if ann_counts else 0,
        "category_distribution": dict(category_distribution),
        "image_statistics": size_report,
    }
    
    return report


def main():
    """Main entry point for dataset validation."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Validate construction safety dataset")
    parser.add_argument("--annotations", type=str, required=True, help="Path to annotations JSON")
    parser.add_argument("--image_dir", type=str, help="Path to images directory")
    parser.add_argument("--output", type=str, help="Path to save report")
    
    args = parser.parse_args()
    
    ann_path = Path(args.annotations)
    
    # Validate
    validation = validate_annotations(ann_path)
    print("Validation Results:")
    print(f"  Valid: {validation['valid']}")
    print(f"  Images: {validation['num_images']}")
    print(f"  Annotations: {validation['num_annotations']}")
    
    if validation['issues']:
        print("\nIssues:")
        for issue in validation['issues']:
            print(f"  - {issue}")
    
    if validation['warnings']:
        print("\nWarnings:")
        for warning in validation['warnings']:
            print(f"  - {warning}")
    
    # Generate report
    image_dir = Path(args.image_dir) if args.image_dir else None
    report = generate_dataset_report(ann_path, image_dir)
    
    print("\nDataset Report:")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    
    # Save report
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        print(f"\nReport saved to {args.output}")


if __name__ == "__main__":
    main()
