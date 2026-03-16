#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Risk fusion engine for spatial risk assessment in construction scenes.

This module implements the "person-environment collaborative risk assessment"
algorithm, computing spatial relationships between workers and hazards using
geometric calculations based on JGJ 80-2016 safety standards.

References:
    [1] JGJ 80-2016: Safety Technical Code for Operation of Construction at Height
    [2] Guo et al., "Deep Learning for Construction Safety", 2024
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from dataclasses import dataclass, field, asdict
from enum import IntEnum

import numpy as np

try:
    from shapely.geometry import Polygon, Point, box
    from shapely.ops import nearest_points
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False
    logging.warning("shapely not installed. Spatial calculations will use numpy fallback.")

logger = logging.getLogger(__name__)


class RiskLevel(IntEnum):
    """
    Risk levels according to construction safety standards.
    
    Levels:
        NONE (0): No risk detected
        LOW (1): Minor violation, no immediate danger
        MEDIUM (2): Moderate risk, attention required
        HIGH (3): Significant risk, action required
        CRITICAL (4): Immediate danger, stop work
    """
    NONE = 0
    LOW = 1
    MEDIUM = 2
    HIGH = 3
    CRITICAL = 4
    
    @classmethod
    def from_distance(cls, distance: float, thresholds: Dict[str, float]) -> "RiskLevel":
        """
        Determine risk level from safety distance.
        
        Args:
            distance (float): Distance in meters.
            thresholds (Dict[str, float]): Distance thresholds for each level.
        
        Returns:
            RiskLevel: Computed risk level.
        """
        if distance >= thresholds.get("warning", 2.0):
            return cls.NONE
        elif distance >= thresholds.get("caution", 1.5):
            return cls.LOW
        elif distance >= thresholds.get("danger", 1.0):
            return cls.MEDIUM
        elif distance >= thresholds.get("critical", 0.5):
            return cls.HIGH
        else:
            return cls.CRITICAL


@dataclass
class RiskAssessment:
    """
    Risk assessment result for a detected hazard.
    
    Attributes:
        risk_level (RiskLevel): Overall risk level (0-4).
        risk_score (float): Numerical risk score [0.0, 1.0].
        triggered_rules (List[str]): IDs of triggered safety rules.
        distance_to_hazard (float): Distance to nearest hazard in meters.
        relative_position (str): Spatial relationship description.
        confidence (float): Detection confidence [0.0, 1.0].
        metadata (Dict[str, Any]): Additional assessment information.
    
    Example:
        >>> assessment = RiskAssessment(
        ...     risk_level=RiskLevel.HIGH,
        ...     risk_score=0.85,
        ...     triggered_rules=["JGJ80-2016-4.1.1"],
        ...     distance_to_hazard=0.8,
        ...     relative_position="approaching_edge"
        ... )
    """
    risk_level: RiskLevel = RiskLevel.NONE
    risk_score: float = 0.0
    triggered_rules: List[str] = field(default_factory=list)
    distance_to_hazard: float = float('inf')
    relative_position: str = ""
    confidence: float = 1.0
    metadata: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert assessment to dictionary."""
        return {
            "risk_level": int(self.risk_level),
            "risk_level_name": self.risk_level.name,
            "risk_score": float(self.risk_score),
            "triggered_rules": self.triggered_rules,
            "distance_to_hazard": float(self.distance_to_hazard),
            "relative_position": self.relative_position,
            "confidence": float(self.confidence),
            "metadata": self.metadata,
        }
    
    def to_json(self) -> str:
        """Convert assessment to JSON string."""
        return json.dumps(self.to_dict(), indent=2, ensure_ascii=False)


class SpatialRiskFusion:
    """
    Spatial risk fusion engine for construction safety assessment.
    
    This engine implements the collaborative risk assessment between workers
    and environmental hazards, calculating spatial relationships using Shapely
    geometry operations.
    
    Attributes:
        safety_buffer (float): Safety distance threshold in meters.
        config (Dict[str, Any]): Configuration dictionary.
        safety_rules (Dict[str, Any]): Loaded safety regulations.
    
    Input Format:
        - Person bounding box: [x1, y1, x2, y2] in pixel coordinates
        - Edge polygon: [[x1, y1], [x2, y2], ...] in pixel coordinates
    
    Example:
        >>> engine = SpatialRiskFusion(config={"safety_buffer": 1.2})
        >>> person_box = np.array([100, 200, 150, 300])  # [x1, y1, x2, y2]
        >>> edge_poly = np.array([[0, 0], [500, 0], [500, 10], [0, 10]])
        >>> result = engine.compute_interaction_risk(person_box, edge_poly)
        >>> print(result.risk_level)
        RiskLevel.HIGH
    """
    
    def __init__(
        self,
        config: Optional[Dict[str, Any]] = None,
        safety_rules_path: Optional[Path] = None,
    ):
        """
        Initialize the spatial risk fusion engine.

        Args:
            config (Optional[Dict[str, Any]]): Configuration dictionary containing:
                - safety_buffer: Default safety distance in meters (default: 1.2)
                - pixel_to_meter_ratio: Conversion ratio (default: 0.01)
                - risk_thresholds: Dict of distance thresholds for each risk level
            safety_rules_path (Optional[Path]): Path to safety rules JSON file.

        Raises:
            FileNotFoundError: If safety_rules_path is specified but does not exist.
        """
        self.config = config or {}
        
        # Default safety buffer: 1.2m per JGJ 80-2016
        self.safety_buffer = self.config.get("safety_buffer", 1.2)
        
        # Pixel to meter conversion (assuming calibrated camera)
        self.pixel_to_meter = self.config.get("pixel_to_meter_ratio", 0.01)
        
        # Risk level distance thresholds
        self.risk_thresholds = self.config.get("risk_thresholds", {
            "warning": 2.0,   # Green zone
            "caution": 1.5,   # Yellow zone
            "danger": 1.0,    # Orange zone
            "critical": 0.5,  # Red zone
        })
        
        # Load safety rules
        self.safety_rules = {}
        if safety_rules_path:
            self._load_safety_rules(safety_rules_path)
        else:
            # Load default rules
            self._load_default_rules()
        
        logger.info(
            f"SpatialRiskFusion initialized: "
            f"safety_buffer={self.safety_buffer}m, "
            f"pixel_to_meter={self.pixel_to_meter}"
        )
    
    def _load_safety_rules(self, path: Path) -> None:
        """
        Load safety rules from JSON file.

        Args:
            path (Path): Path to safety rules JSON file.

        Raises:
            FileNotFoundError: If file does not exist.
            json.JSONDecodeError: If file is not valid JSON.
        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Safety rules file not found: {path}")
        
        with open(path, "r", encoding="utf-8") as f:
            self.safety_rules = json.load(f)
        
        logger.info(f"Loaded {len(self.safety_rules)} safety rules from {path}")
    
    def _load_default_rules(self) -> None:
        """Load default safety rules based on JGJ 80-2016."""
        self.safety_rules = {
            "JGJ80-2016-4.1.1": {
                "description": "临边作业应设置防护栏杆",
                "category": "edge_protection",
                "min_distance": 0.0,
            },
            "JGJ80-2016-4.2.1": {
                "description": "洞口作业应设置盖板或防护栏杆",
                "category": "opening_protection",
                "min_distance": 0.0,
            },
            "JGJ80-2016-5.1.1": {
                "description": "高处作业人员应正确佩戴安全帽",
                "category": "ppe_required",
                "min_distance": 0.0,
            },
            "JGJ80-2016-5.1.2": {
                "description": "高处作业人员应正确系挂安全带",
                "category": "ppe_required",
                "min_distance": 0.0,
            },
        }
        logger.info(f"Loaded {len(self.safety_rules)} default safety rules")
    
    def compute_spatial_relation(
        self,
        person_box: np.ndarray,
        hazard_polygon: np.ndarray,
    ) -> Dict[str, Any]:
        """
        Compute spatial relationship between person and hazard.

        Args:
            person_box (np.ndarray): Person bounding box [x1, y1, x2, y2].
            hazard_polygon (np.ndarray): Hazard polygon vertices [[x1, y1], ...].

        Returns:
            Dict[str, Any]: Spatial relationship containing:
                - distance_to_hazard: Minimum distance in meters
                - overlap_ratio: IoU between person and hazard
                - relative_position: Position description
                - safety_buffer_violated: Boolean flag

        Raises:
            AssertionError: If input shapes are invalid.
        """
        # Shape assertions
        assert person_box.shape == (4,), f"Expected box (4,), got {person_box.shape}"
        assert hazard_polygon.ndim == 2 and hazard_polygon.shape[1] == 2, \
            f"Expected polygon (N, 2), got {hazard_polygon.shape}"
        
        if SHAPELY_AVAILABLE:
            return self._compute_with_shapely(person_box, hazard_polygon)
        else:
            return self._compute_with_numpy(person_box, hazard_polygon)
    
    def _compute_with_shapely(
        self,
        person_box: np.ndarray,
        hazard_polygon: np.ndarray,
    ) -> Dict[str, Any]:
        """Compute spatial relation using Shapely."""
        # Create geometries
        person_geom = box(*person_box)
        hazard_geom = Polygon(hazard_polygon)
        
        # Compute distance
        distance_pixels = person_geom.distance(hazard_geom)
        distance_meters = distance_pixels * self.pixel_to_meter
        
        # Compute overlap
        intersection = person_geom.intersection(hazard_geom).area
        union = person_geom.union(hazard_geom).area
        overlap_ratio = intersection / union if union > 0 else 0.0
        
        # Determine relative position
        person_center = person_geom.centroid
        hazard_center = hazard_geom.centroid
        
        dx = person_center.x - hazard_center.x
        dy = person_center.y - hazard_center.y
        
        # Determine cardinal direction
        if abs(dx) > abs(dy):
            relative_pos = "east_of" if dx > 0 else "west_of"
        else:
            relative_pos = "south_of" if dy > 0 else "north_of"
        
        # Check if approaching (simplified heuristic)
        if distance_meters < self.safety_buffer:
            relative_pos = "approaching_" + relative_pos
        
        return {
            "distance_to_hazard": float(distance_meters),
            "distance_pixels": float(distance_pixels),
            "overlap_ratio": float(overlap_ratio),
            "relative_position": relative_pos,
            "safety_buffer_violated": distance_meters < self.safety_buffer,
            "person_area": float(person_geom.area),
            "hazard_area": float(hazard_geom.area),
        }
    
    def _compute_with_numpy(
        self,
        person_box: np.ndarray,
        hazard_polygon: np.ndarray,
    ) -> Dict[str, Any]:
        """Fallback computation using NumPy."""
        # Compute person center
        person_center = np.array([
            (person_box[0] + person_box[2]) / 2,
            (person_box[1] + person_box[3]) / 2,
        ])
        
        # Compute distance to each edge of hazard polygon
        distances = []
        for i in range(len(hazard_polygon)):
            p1 = hazard_polygon[i]
            p2 = hazard_polygon[(i + 1) % len(hazard_polygon)]
            dist = self._point_to_line_distance(person_center, p1, p2)
            distances.append(dist)
        
        min_distance_pixels = min(distances)
        min_distance_meters = min_distance_pixels * self.pixel_to_meter
        
        # Simplified overlap check
        person_area = (person_box[2] - person_box[0]) * (person_box[3] - person_box[1])
        
        # Check if center is inside polygon (point-in-polygon)
        inside = self._point_in_polygon(person_center, hazard_polygon)
        overlap_ratio = 1.0 if inside else 0.0
        
        return {
            "distance_to_hazard": float(min_distance_meters),
            "distance_pixels": float(min_distance_pixels),
            "overlap_ratio": float(overlap_ratio),
            "relative_position": "unknown" if not SHAPELY_AVAILABLE else "inside" if inside else "outside",
            "safety_buffer_violated": min_distance_meters < self.safety_buffer,
            "person_area": float(person_area),
            "hazard_area": 0.0,  # Not computed in numpy fallback
        }
    
    @staticmethod
    def _point_to_line_distance(point: np.ndarray, line_p1: np.ndarray, line_p2: np.ndarray) -> float:
        """Compute minimum distance from point to line segment."""
        line_vec = line_p2 - line_p1
        point_vec = point - line_p1
        
        line_len_sq = np.dot(line_vec, line_vec)
        if line_len_sq == 0:
            return np.linalg.norm(point_vec)
        
        # Project point onto line
        t = max(0, min(1, np.dot(point_vec, line_vec) / line_len_sq))
        projection = line_p1 + t * line_vec
        
        return np.linalg.norm(point - projection)
    
    @staticmethod
    def _point_in_polygon(point: np.ndarray, polygon: np.ndarray) -> bool:
        """Ray casting algorithm for point-in-polygon test."""
        x, y = point
        n = len(polygon)
        inside = False
        
        j = n - 1
        for i in range(n):
            xi, yi = polygon[i]
            xj, yj = polygon[j]
            
            if ((yi > y) != (yj > y)) and (x < (xj - xi) * (y - yi) / (yj - yi) + xi):
                inside = not inside
            j = i
        
        return inside
    
    def compute_interaction_risk(
        self,
        person_track: Dict[str, Any],
        env_hazard: Dict[str, Any],
    ) -> RiskAssessment:
        """
        Compute risk assessment for person-hazard interaction.

        Args:
            person_track (Dict[str, Any]): Person tracking data containing:
                - bbox: Bounding box [x1, y1, x2, y2]
                - track_id: Unique tracking identifier
                - velocity: Optional velocity vector [vx, vy]
            env_hazard (Dict[str, Any]): Environmental hazard data containing:
                - polygon: Hazard polygon vertices
                - hazard_type: Type of hazard (edge, opening, etc.)
                - severity: Base severity level

        Returns:
            RiskAssessment: Computed risk assessment.
        """
        # Extract data
        person_box = np.array(person_track.get("bbox", [0, 0, 0, 0]))
        hazard_polygon = np.array(env_hazard.get("polygon", []))
        
        if len(hazard_polygon) == 0:
            logger.warning("Empty hazard polygon, returning no risk")
            return RiskAssessment(risk_level=RiskLevel.NONE)
        
        # Compute spatial relation
        spatial = self.compute_spatial_relation(person_box, hazard_polygon)
        
        # Determine risk level
        risk_level = RiskLevel.from_distance(
            spatial["distance_to_hazard"],
            self.risk_thresholds
        )
        
        # Adjust for overlap
        if spatial["overlap_ratio"] > 0:
            risk_level = RiskLevel.CRITICAL
        
        # Determine triggered rules
        triggered_rules = []
        hazard_type = env_hazard.get("hazard_type", "")
        
        if hazard_type == "edge":
            triggered_rules.append("JGJ80-2016-4.1.1")
        elif hazard_type == "opening":
            triggered_rules.append("JGJ80-2016-4.2.1")
        
        # Check PPE status
        ppe_status = person_track.get("ppe_status", {})
        if not ppe_status.get("helmet", False):
            triggered_rules.append("JGJ80-2016-5.1.1")
        if not ppe_status.get("harness", False):
            triggered_rules.append("JGJ80-2016-5.1.2")
        
        # Compute risk score (0.0 to 1.0)
        base_score = 1.0 - (spatial["distance_to_hazard"] / (self.safety_buffer * 3))
        risk_score = max(0.0, min(1.0, base_score))
        
        if spatial["overlap_ratio"] > 0:
            risk_score = 1.0
        
        return RiskAssessment(
            risk_level=risk_level,
            risk_score=risk_score,
            triggered_rules=triggered_rules,
            distance_to_hazard=spatial["distance_to_hazard"],
            relative_position=spatial["relative_position"],
            confidence=person_track.get("confidence", 1.0),
            metadata={
                "spatial_relation": spatial,
                "hazard_type": hazard_type,
                "ppe_status": ppe_status,
                "track_id": person_track.get("track_id"),
            }
        )
    
    def batch_assess(
        self,
        person_tracks: List[Dict[str, Any]],
        env_hazards: List[Dict[str, Any]],
    ) -> List[RiskAssessment]:
        """
        Assess risks for multiple person-hazard pairs.

        Args:
            person_tracks (List[Dict[str, Any]]): List of person tracking data.
            env_hazards (List[Dict[str, Any]]): List of environmental hazards.

        Returns:
            List[RiskAssessment]: List of risk assessments.
        """
        assessments = []
        
        for person in person_tracks:
            # Find nearest hazards
            person_box = np.array(person.get("bbox", [0, 0, 0, 0]))
            person_center = np.array([
                (person_box[0] + person_box[2]) / 2,
                (person_box[1] + person_box[3]) / 2,
            ])
            
            # Find closest hazard
            min_distance = float('inf')
            closest_hazard = None
            
            for hazard in env_hazards:
                hazard_poly = np.array(hazard.get("polygon", []))
                if len(hazard_poly) == 0:
                    continue
                
                hazard_center = np.mean(hazard_poly, axis=0)
                distance = np.linalg.norm(person_center - hazard_center)
                
                if distance < min_distance:
                    min_distance = distance
                    closest_hazard = hazard
            
            if closest_hazard:
                assessment = self.compute_interaction_risk(person, closest_hazard)
                assessments.append(assessment)
        
        return assessments
