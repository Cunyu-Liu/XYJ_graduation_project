#!/usr/bin/env python3
"""
协同判定引擎 - 空间关系计算

功能：
1. 计算人员bbox与临边多边形的距离
2. 像素距离转实际距离（默认0.02m/pixel）
3. 判定是否触发高危规则（距离<1.2m且防护缺失）

使用：
    from src.core.spatial_fusion import SpatialFusionEngine, SpatialRisk
    
    engine = SpatialFusionEngine(safety_buffer=1.2)
    risk = engine.compute_risk(person_bbox, edge_polygon, has_guardrail=False)
    print(risk.risk_level, risk.triggered_rules)
"""

import numpy as np
import logging
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import IntEnum

try:
    from shapely.geometry import Polygon, box, Point
    from shapely.ops import nearest_points
    SHAPELY_AVAILABLE = True
except ImportError:
    SHAPELY_AVAILABLE = False
    logging.warning("shapely未安装，使用numpy回退")

logger = logging.getLogger(__name__)


class RiskLevel(IntEnum):
    """风险等级"""
    LOW = 0      # 低
    MEDIUM = 1   # 中
    HIGH = 2     # 高
    CRITICAL = 3 # 极高


@dataclass
class SpatialRisk:
    """空间风险评估结果"""
    risk_level: int = 0                    # 风险等级 0-3
    risk_level_name: str = "低"            # 等级名称
    triggered_rules: List[str] = field(default_factory=list)  # 触发规则ID
    distance_pixels: float = 0.0           # 像素距离
    distance_meters: float = 0.0           # 实际距离（米）
    relative_position: str = ""            # 相对位置描述
    safety_buffer_violated: bool = False   # 是否违反安全距离
    confidence: float = 1.0                # 置信度


class SpatialFusionEngine:
    """
    空间融合引擎
    
    实现"人与环境协同风险判定"：
    - 输入：人员bbox + 环境危险源多边形
    - 处理：计算空间关系 + 规则匹配
    - 输出：风险等级 + 触发规则
    """
    
    # JGJ 80-2016 关键参数
    DEFAULT_SAFETY_BUFFER = 1.2  # 1.2米安全距离
    DEFAULT_PIXEL_TO_METER = 0.02  # 默认0.02米/像素
    
    # 风险触发规则
    SAFETY_RULES = {
        "JGJ80-2016-4.1.1": {
            "description": "临边作业应设置防护栏杆",
            "trigger_condition": "edge_distance < 1.2m AND NOT has_guardrail",
            "risk_level": 2,  # 高
        },
        "JGJ80-2016-4.2.1": {
            "description": "洞口作业应设置盖板或防护栏杆",
            "trigger_condition": "opening_distance < 1.2m AND NOT has_protection",
            "risk_level": 3,  # 极高
        },
        "JGJ80-2016-5.1.3": {
            "description": "同一梯子上不得两人同时作业",
            "trigger_condition": "ladder_shared_by > 1",
            "risk_level": 1,  # 中
        },
        "JGJ59-2011-3.1.3": {
            "description": "高处作业人员应按规定系挂安全带",
            "trigger_condition": "height > 2m AND NOT has_harness",
            "risk_level": 2,  # 高
        },
    }
    
    def __init__(
        self,
        safety_buffer: float = DEFAULT_SAFETY_BUFFER,
        pixel_to_meter: float = DEFAULT_PIXEL_TO_METER,
    ):
        """
        初始化空间融合引擎
        
        Args:
            safety_buffer: 安全缓冲区距离（米），默认1.2m
            pixel_to_meter: 像素到米转换比例，默认0.02
        """
        self.safety_buffer = safety_buffer
        self.pixel_to_meter = pixel_to_meter
        
        logger.info(f"初始化空间融合引擎: 安全距离={safety_buffer}m, "
                   f"像素比例={pixel_to_meter}m/pixel")
    
    def compute_distance(
        self,
        person_bbox: List[float],  # [x, y, width, height]
        hazard_polygon: List[List[float]],  # [[x1,y1], [x2,y2], ...]
    ) -> Tuple[float, float]:
        """
        计算人员与危险源的距离
        
        Args:
            person_bbox: 人员边界框 [x, y, w, h]
            hazard_polygon: 危险源多边形顶点
            
        Returns:
            (像素距离, 实际距离米)
        """
        if SHAPELY_AVAILABLE:
            return self._compute_with_shapely(person_bbox, hazard_polygon)
        else:
            return self._compute_with_numpy(person_bbox, hazard_polygon)
    
    def _compute_with_shapely(
        self,
        person_bbox: List[float],
        hazard_polygon: List[List[float]],
    ) -> Tuple[float, float]:
        """使用Shapely计算距离"""
        # 创建几何对象
        person_box = box(
            person_bbox[0], 
            person_bbox[1],
            person_bbox[0] + person_bbox[2],
            person_bbox[1] + person_bbox[3]
        )
        hazard_poly = Polygon(hazard_polygon)
        
        # 计算距离
        distance_pixels = person_box.distance(hazard_poly)
        distance_meters = distance_pixels * self.pixel_to_meter
        
        return distance_pixels, distance_meters
    
    def _compute_with_numpy(
        self,
        person_bbox: List[float],
        hazard_polygon: List[List[float]],
    ) -> Tuple[float, float]:
        """使用Numpy回退计算"""
        # 人员中心点
        person_center = np.array([
            person_bbox[0] + person_bbox[2] / 2,
            person_bbox[1] + person_bbox[3] / 2
        ])
        
        # 计算到多边形各边的距离
        hazard_poly = np.array(hazard_polygon)
        min_dist = float('inf')
        
        for i in range(len(hazard_poly)):
            p1 = hazard_poly[i]
            p2 = hazard_poly[(i + 1) % len(hazard_poly)]
            
            # 点到线段距离
            dist = self._point_to_segment_distance(person_center, p1, p2)
            min_dist = min(min_dist, dist)
        
        distance_pixels = min_dist
        distance_meters = distance_pixels * self.pixel_to_meter
        
        return distance_pixels, distance_meters
    
    def _point_to_segment_distance(
        self,
        point: np.ndarray,
        seg_start: np.ndarray,
        seg_end: np.ndarray,
    ) -> float:
        """计算点到线段距离"""
        segment = seg_end - seg_start
        point_vec = point - seg_start
        
        segment_len_sq = np.dot(segment, segment)
        if segment_len_sq == 0:
            return np.linalg.norm(point_vec)
        
        t = max(0, min(1, np.dot(point_vec, segment) / segment_len_sq))
        projection = seg_start + t * segment
        
        return np.linalg.norm(point - projection)
    
    def compute_risk(
        self,
        person_bbox: List[float],
        hazard_polygon: List[List[float]],
        hazard_type: str = "edge",
        has_protection: bool = False,
        height_from_ground: float = 0.0,
    ) -> SpatialRisk:
        """
        计算空间风险
        
        Args:
            person_bbox: 人员边界框
            hazard_polygon: 危险源多边形
            hazard_type: 危险类型 (edge/opening/scaffold)
            has_protection: 是否有防护措施
            height_from_ground: 离地高度（米）
            
        Returns:
            SpatialRisk对象
        """
        # 计算距离
        dist_pixels, dist_meters = self.compute_distance(person_bbox, hazard_polygon)
        
        # 判定是否违反安全距离
        buffer_violated = dist_meters < self.safety_buffer
        
        # 确定相对位置
        if dist_meters < 0.5:
            position = "very_close"
        elif dist_meters < self.safety_buffer:
            position = "approaching"
        else:
            position = "safe_distance"
        
        # 匹配规则
        triggered_rules = []
        max_risk_level = 0
        
        # 临边规则
        if hazard_type == "edge" and buffer_violated and not has_protection:
            triggered_rules.append("JGJ80-2016-4.1.1")
            max_risk_level = max(max_risk_level, 2)  # 高
        
        # 洞口规则
        if hazard_type == "opening" and buffer_violated and not has_protection:
            triggered_rules.append("JGJ80-2016-4.2.1")
            max_risk_level = max(max_risk_level, 3)  # 极高
        
        # 安全带规则（高处作业）
        if height_from_ground > 2.0:
            # 这里简化处理，实际应该检查人员属性
            pass
        
        # 风险等级名称
        risk_names = {0: "低", 1: "中", 2: "高", 3: "极高"}
        
        return SpatialRisk(
            risk_level=max_risk_level,
            risk_level_name=risk_names.get(max_risk_level, "未知"),
            triggered_rules=triggered_rules,
            distance_pixels=dist_pixels,
            distance_meters=dist_meters,
            relative_position=position,
            safety_buffer_violated=buffer_violated,
        )
    
    def batch_compute(
        self,
        persons: List[Dict],  # [{"id": "p1", "bbox": [...], ...}]
        hazards: List[Dict],  # [{"id": "e1", "polygon": [...], "type": "edge"}]
    ) -> List[Dict]:
        """
        批量计算空间关系
        
        Returns:
            关系列表 [{"subject": "p1", "object": "e1", "distance": 0.8, ...}]
        """
        relations = []
        
        for person in persons:
            for hazard in hazards:
                risk = self.compute_risk(
                    person_bbox=person["bbox"],
                    hazard_polygon=hazard["polygon"],
                    hazard_type=hazard.get("type", "edge"),
                    has_protection=hazard.get("has_protection", False),
                )
                
                if risk.safety_buffer_violated or risk.distance_meters < 2.0:
                    relations.append({
                        "subject": person.get("id"),
                        "object": hazard.get("id"),
                        "relation": "near" if risk.distance_meters < 1.5 else "close",
                        "distance_pixels": risk.distance_pixels,
                        "distance_meters": risk.distance_meters,
                        "risk_trigger": risk.safety_buffer_violated,
                        "violated_rules": risk.triggered_rules,
                        "risk_level": risk.risk_level,
                    })
        
        return relations


# 便捷函数
def compute_spatial_risk(
    person_bbox: List[float],
    hazard_polygon: List[List[float]],
    hazard_type: str = "edge",
    has_protection: bool = False,
) -> SpatialRisk:
    """便捷函数：计算空间风险"""
    engine = SpatialFusionEngine()
    return engine.compute_risk(person_bbox, hazard_polygon, hazard_type, has_protection)


# ========== 测试代码 ==========

if __name__ == "__main__":
    print("="*60)
    print("空间融合引擎测试")
    print("="*60)
    
    engine = SpatialFusionEngine(safety_buffer=1.2, pixel_to_meter=0.02)
    
    # 测试用例1: 人员靠近临边
    print("\n测试1: 人员靠近临边（0.8米）")
    person_bbox = [100, 100, 50, 100]  # x, y, w, h
    edge_polygon = [[150, 300], [400, 300], [400, 320], [150, 320]]  # 临边多边形
    
    risk = engine.compute_risk(
        person_bbox=person_bbox,
        hazard_polygon=edge_polygon,
        hazard_type="edge",
        has_protection=False,
    )
    
    print(f"  像素距离: {risk.distance_pixels:.1f}px")
    print(f"  实际距离: {risk.distance_meters:.2f}m")
    print(f"  风险等级: {risk.risk_level_name}({risk.risk_level})")
    print(f"  违反规则: {risk.triggered_rules}")
    print(f"  违反安全距离: {risk.safety_buffer_violated}")
    
    # 测试用例2: 人员远离临边
    print("\n测试2: 人员远离临边（2.0米）")
    person_bbox2 = [100, 50, 50, 100]  # 更远
    
    risk2 = engine.compute_risk(
        person_bbox=person_bbox2,
        hazard_polygon=edge_polygon,
        hazard_type="edge",
        has_protection=False,
    )
    
    print(f"  实际距离: {risk2.distance_meters:.2f}m")
    print(f"  风险等级: {risk2.risk_level_name}({risk2.risk_level})")
    
    # 测试用例3: 批量计算
    print("\n测试3: 批量计算")
    persons = [
        {"id": "p1", "bbox": [100, 100, 50, 100]},
        {"id": "p2", "bbox": [200, 150, 50, 100]},
    ]
    hazards = [
        {"id": "e1", "polygon": [[150, 300], [400, 300], [400, 320], [150, 320]], "type": "edge"},
    ]
    
    relations = engine.batch_compute(persons, hazards)
    print(f"  发现 {len(relations)} 个空间关系")
    for rel in relations:
        print(f"    {rel['subject']} - {rel['object']}: {rel['distance_meters']:.2f}m "
              f"(风险: {rel['risk_trigger']})")
    
    print("\n" + "="*60)
    print("✓ 空间融合引擎测试完成!")
    print("="*60)
