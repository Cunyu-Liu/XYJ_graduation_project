#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Annotation tool for construction safety datasets.

This module provides an improved annotation interface based on LabelImg,
supporting collaborative risk annotation with PPE status and edge marking.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

try:
    import cv2
    CV2_AVAILABLE = True
except ImportError:
    CV2_AVAILABLE = False

logger = logging.getLogger(__name__)

# Annotation categories
CATEGORIES = {
    "person": {"id": 1, "supercategory": "human"},
    "helmet": {"id": 2, "supercategory": "ppe"},
    "vest": {"id": 3, "supercategory": "ppe"},
    "edge": {"id": 4, "supercategory": "hazard"},
    "opening": {"id": 5, "supercategory": "hazard"},
    "guardrail": {"id": 6, "supercategory": "protection"},
}

# Keyboard shortcuts
SHORTCUTS = {
    "1": "person",
    "2": "helmet",
    "3": "vest",
    "4": "edge",
    "5": "opening",
    "6": "guardrail",
    "s": "save",
    "q": "quit",
    "z": "undo",
    "r": "reset",
}


@dataclass
class Annotation:
    """Single annotation entry."""
    id: int
    image_id: int
    category_id: int
    bbox: Optional[List[float]] = None
    segmentation: Optional[List[List[float]]] = None
    area: float = 0.0
    iscrowd: int = 0
    attributes: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to COCO format dictionary."""
        result = {
            "id": self.id,
            "image_id": self.image_id,
            "category_id": self.category_id,
            "iscrowd": self.iscrowd,
        }
        if self.bbox is not None:
            result["bbox"] = self.bbox
            result["area"] = self.area
        if self.segmentation is not None:
            result["segmentation"] = self.segmentation
        if self.attributes:
            result["attributes"] = self.attributes
        return result


@dataclass
class SpatialRelation:
    """Spatial relationship between entities."""
    subject_id: int
    object_id: int
    relation_type: str
    confidence: float = 1.0
    
    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class ConstructionSafetyAnnotator:
    """
    Annotation tool for construction safety datasets.
    
    This tool supports bounding box annotation, polygon annotation for
    irregular shapes, PPE status tagging, and spatial relation annotation.
    
    Example:
        >>> annotator = ConstructionSafetyAnnotator(output_dir="./annotations")
        >>> annotator.load_image("scene_001.jpg")
        >>> annotator.add_bbox([100, 200, 50, 80], category="person",
        ...                    attributes={"wearing_helmet": True})
        >>> annotator.save()
    """
    
    def __init__(self, output_dir: Union[str, Path]):
        """
        Initialize the annotator.

        Args:
            output_dir (Union[str, Path]): Directory to save annotations.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.annotations: List[Annotation] = []
        self.images: List[Dict[str, Any]] = []
        self.spatial_relations: List[SpatialRelation] = []
        
        self.current_image_id = 0
        self.current_annotation_id = 0
        self.current_image_path: Optional[Path] = None
        
        logger.info(f"Annotator initialized: output_dir={self.output_dir}")
    
    def load_image(self, image_path: Union[str, Path]) -> Dict[str, Any]:
        """
        Load an image for annotation.

        Args:
            image_path (Union[str, Path]): Path to the image.

        Returns:
            Dict[str, Any]: Image metadata.
        """
        image_path = Path(image_path)
        
        if not image_path.exists():
            raise FileNotFoundError(f"Image not found: {image_path}")
        
        if not PIL_AVAILABLE:
            raise RuntimeError("PIL required for image loading")
        
        with Image.open(image_path) as img:
            width, height = img.size
        
        self.current_image_id += 1
        self.current_image_path = image_path
        
        image_info = {
            "id": self.current_image_id,
            "file_name": image_path.name,
            "width": width,
            "height": height,
            "path": str(image_path),
        }
        
        self.images.append(image_info)
        
        logger.info(f"Loaded image: {image_path.name} ({width}x{height})")
        
        return image_info
    
    def add_bbox(
        self,
        bbox: List[float],
        category: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Annotation:
        """
        Add a bounding box annotation.

        Args:
            bbox (List[float]): Bounding box [x, y, width, height].
            category (str): Category name.
            attributes (Optional[Dict[str, Any]]): Additional attributes.

        Returns:
            Annotation: Created annotation.
        """
        if category not in CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        
        self.current_annotation_id += 1
        
        area = bbox[2] * bbox[3]
        
        annotation = Annotation(
            id=self.current_annotation_id,
            image_id=self.current_image_id,
            category_id=CATEGORIES[category]["id"],
            bbox=bbox,
            area=area,
            attributes=attributes or {},
        )
        
        self.annotations.append(annotation)
        
        logger.info(f"Added bbox: {category} at ({bbox[0]:.1f}, {bbox[1]:.1f})")
        
        return annotation
    
    def add_polygon(
        self,
        points: List[List[float]],
        category: str,
        attributes: Optional[Dict[str, Any]] = None,
    ) -> Annotation:
        """
        Add a polygon annotation for edges or openings.

        Args:
            points (List[List[float]]): Polygon vertices.
            category (str): Category name.
            attributes (Optional[Dict[str, Any]]): Additional attributes.

        Returns:
            Annotation: Created annotation.
        """
        if category not in CATEGORIES:
            raise ValueError(f"Unknown category: {category}")
        
        self.current_annotation_id += 1
        
        # Calculate area using shoelace formula
        area = 0.0
        n = len(points)
        for i in range(n):
            j = (i + 1) % n
            area += points[i][0] * points[j][1]
            area -= points[j][0] * points[i][1]
        area = abs(area) / 2.0
        
        annotation = Annotation(
            id=self.current_annotation_id,
            image_id=self.current_image_id,
            category_id=CATEGORIES[category]["id"],
            segmentation=[sum(points, [])],
            area=area,
            attributes=attributes or {},
        )
        
        self.annotations.append(annotation)
        
        logger.info(f"Added polygon: {category} with {len(points)} points")
        
        return annotation
    
    def add_spatial_relation(
        self,
        subject_id: int,
        object_id: int,
        relation_type: str,
        confidence: float = 1.0,
    ) -> SpatialRelation:
        """
        Add a spatial relationship between annotations.

        Args:
            subject_id (int): ID of the subject annotation.
            object_id (int): ID of the object annotation.
            relation_type (str): Type of relation.
            confidence (float): Confidence score.

        Returns:
            SpatialRelation: Created relation.
        """
        relation = SpatialRelation(
            subject_id=subject_id,
            object_id=object_id,
            relation_type=relation_type,
            confidence=confidence,
        )
        
        self.spatial_relations.append(relation)
        
        logger.info(f"Added relation: {subject_id} --{relation_type}--> {object_id}")
        
        return relation
    
    def save(self, filename: str = "annotations.json") -> Path:
        """
        Save annotations to COCO format JSON.

        Args:
            filename (str): Output filename.

        Returns:
            Path: Path to saved file.
        """
        output_path = self.output_dir / filename
        
        # Build COCO format
        coco_data = {
            "images": self.images,
            "annotations": [ann.to_dict() for ann in self.annotations],
            "categories": [
                {"id": v["id"], "name": k, "supercategory": v["supercategory"]}
                for k, v in CATEGORIES.items()
            ],
            "spatial_relations": [rel.to_dict() for rel in self.spatial_relations],
        }
        
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(coco_data, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Saved {len(self.annotations)} annotations to {output_path}")
        
        return output_path
    
    def validate(self) -> Dict[str, Any]:
        """
        Validate current annotations for consistency.

        Returns:
            Dict[str, Any]: Validation report.
        """
        issues = []
        
        # Check for empty annotations
        if not self.annotations:
            issues.append("No annotations")
        
        # Check for invalid bounding boxes
        for ann in self.annotations:
            if ann.bbox is not None:
                x, y, w, h = ann.bbox
                if w <= 0 or h <= 0:
                    issues.append(f"Invalid bbox: annotation {ann.id}")
        
        # Check for polygon closure
        for ann in self.annotations:
            if ann.segmentation is not None:
                points = ann.segmentation[0]
                if len(points) < 6:  # Need at least 3 points (x,y pairs)
                    issues.append(f"Polygon too small: annotation {ann.id}")
        
        return {
            "valid": len(issues) == 0,
            "num_annotations": len(self.annotations),
            "num_images": len(self.images),
            "num_relations": len(self.spatial_relations),
            "issues": issues,
        }
