"""
COCO扩展标注格式
支持"人与环境协同风险"标注，用于施工安全场景

标准COCO格式扩展字段:
- attributes: 对象属性（PPE状态、活动类型等）
- spatial_relations: 空间关系（人与人、人与环境的距离关系）
- risk_assessment: 风险评估结果
"""

import json
from typing import List, Dict, Optional, Any, Tuple
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from enum import Enum


class RiskLevel(Enum):
    """风险等级定义"""
    LOW = 0
    MEDIUM = 1
    HIGH = 2
    CRITICAL = 3
    
    @property
    def name_cn(self) -> str:
        names = {0: "低", 1: "中", 2: "高", 3: "极高"}
        return names[self.value]


class ActivityType(Enum):
    """人员活动类型"""
    STANDING = "standing"
    WALKING = "walking"
    CLIMBING = "climbing"
    OPERATING = "operating"
    CARRYING = "carrying"


class EdgeType(Enum):
    """临边类型"""
    FLOOR_EDGE = "floor_edge"      # 楼层临边
    OPENING = "opening"             # 洞口
    SCAFFOLD = "scaffold"           # 脚手架边缘
    ROOF_EDGE = "roof_edge"         # 屋顶临边
    ELEVATOR_SHAFT = "elevator_shaft"  # 电梯井


class RelationType(Enum):
    """空间关系类型"""
    NEAR = "near"                   # 附近
    ON = "on"                       # 在...上
    UNDER = "under"                 # 在...下
    VIOLATES = "violates"           # 违反安全距离


@dataclass
class PPEStatus:
    """个人防护装备状态"""
    helmet: bool = False            # 安全帽
    vest: bool = False              # 反光背心
    harness: bool = False           # 安全带
    gloves: bool = False            # 手套
    safety_shoes: bool = False      # 安全鞋
    
    def to_dict(self) -> Dict:
        return asdict(self)
    
    @classmethod
    def from_dict(cls, d: Dict) -> "PPEStatus":
        return cls(**d)


@dataclass
class PersonAttributes:
    """人员属性"""
    ppe_status: PPEStatus = field(default_factory=PPEStatus)
    activity: str = ActivityType.STANDING.value
    posture: Optional[str] = None   # 姿势: upright/bending/squatting
    facing_direction: Optional[str] = None  # 朝向
    
    def to_dict(self) -> Dict:
        return {
            "ppe_status": self.ppe_status.to_dict(),
            "activity": self.activity,
            "posture": self.posture,
            "facing_direction": self.facing_direction
        }
    
    @classmethod
    def from_dict(cls, d: Dict) -> "PersonAttributes":
        return cls(
            ppe_status=PPEStatus.from_dict(d.get("ppe_status", {})),
            activity=d.get("activity", ActivityType.STANDING.value),
            posture=d.get("posture"),
            facing_direction=d.get("facing_direction")
        )


@dataclass
class EnvironmentAttributes:
    """环境危险源属性"""
    edge_type: Optional[str] = None
    has_guardrail: Optional[bool] = None
    guardrail_height: Optional[float] = None  # 米
    has_safety_net: Optional[bool] = None
    height_from_ground: Optional[float] = None  # 米
    
    def to_dict(self) -> Dict:
        return {k: v for k, v in asdict(self).items() if v is not None}
    
    @classmethod
    def from_dict(cls, d: Dict) -> "EnvironmentAttributes":
        return cls(**d)


@dataclass
class StandardAnnotation:
    """
    标准COCO标注格式
    """
    id: int
    image_id: int
    category_id: int
    bbox: List[float]  # [x, y, width, height]
    area: float
    iscrowd: int = 0
    segmentation: Optional[List[List[float]]] = None
    attributes: Optional[Dict[str, Any]] = None
    
    def to_dict(self) -> Dict:
        d = {
            "id": self.id,
            "image_id": self.image_id,
            "category_id": self.category_id,
            "bbox": self.bbox,
            "area": self.area,
            "iscrowd": self.iscrowd
        }
        if self.segmentation:
            d["segmentation"] = self.segmentation
        if self.attributes:
            d["attributes"] = self.attributes
        return d
    
    @classmethod
    def from_dict(cls, d: Dict) -> "StandardAnnotation":
        return cls(
            id=d["id"],
            image_id=d["image_id"],
            category_id=d["category_id"],
            bbox=d["bbox"],
            area=d["area"],
            iscrowd=d.get("iscrowd", 0),
            segmentation=d.get("segmentation"),
            attributes=d.get("attributes")
        )


@dataclass
class ExtendedAnnotation(StandardAnnotation):
    """
    扩展COCO标注（支持协同风险）
    在标准标注基础上增加扩展字段
    """
    # 风险评估
    risk_level: Optional[int] = None
    risk_rules: Optional[List[str]] = None  # 触发的规则ID列表
    
    def to_dict(self) -> Dict:
        d = super().to_dict()
        if self.risk_level is not None:
            d["risk_level"] = self.risk_level
        if self.risk_rules:
            d["risk_rules"] = self.risk_rules
        return d


@dataclass
class SpatialRelation:
    """
    空间关系（核心创新点）
    描述两个标注对象之间的空间关系
    """
    id: str                         # 关系唯一ID
    subject_id: int                 # 主体（通常是人员）
    object_id: int                  # 客体（通常是环境危险源）
    relation_type: str              # 关系类型
    distance_pixels: float          # 像素距离
    distance_meters: Optional[float] = None  # 实际距离（米）
    risk_trigger: bool = False      # 是否触发风险
    confidence: float = 1.0         # 关系置信度
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "subject_id": self.subject_id,
            "object_id": self.object_id,
            "relation_type": self.relation_type,
            "distance_pixels": self.distance_pixels,
            "distance_meters": self.distance_meters,
            "risk_trigger": self.risk_trigger,
            "confidence": self.confidence
        }
    
    @classmethod
    def from_dict(cls, d: Dict) -> "SpatialRelation":
        return cls(
            id=d["id"],
            subject_id=d["subject_id"],
            object_id=d["object_id"],
            relation_type=d["relation_type"],
            distance_pixels=d["distance_pixels"],
            distance_meters=d.get("distance_meters"),
            risk_trigger=d.get("risk_trigger", False),
            confidence=d.get("confidence", 1.0)
        )


@dataclass
class ImageInfo:
    """图像信息"""
    id: int
    file_name: str
    height: int
    width: int
    date_captured: Optional[str] = None
    site_id: Optional[str] = None      # 工地标识
    camera_id: Optional[str] = None    # 摄像头标识
    
    def to_dict(self) -> Dict:
        d = {
            "id": self.id,
            "file_name": self.file_name,
            "height": self.height,
            "width": self.width
        }
        if self.date_captured:
            d["date_captured"] = self.date_captured
        if self.site_id:
            d["site_id"] = self.site_id
        if self.camera_id:
            d["camera_id"] = self.camera_id
        return d
    
    @classmethod
    def from_dict(cls, d: Dict) -> "ImageInfo":
        return cls(
            id=d["id"],
            file_name=d["file_name"],
            height=d["height"],
            width=d["width"],
            date_captured=d.get("date_captured"),
            site_id=d.get("site_id"),
            camera_id=d.get("camera_id")
        )


@dataclass
class Category:
    """类别定义"""
    id: int
    name: str
    supercategory: str
    
    def to_dict(self) -> Dict:
        return {
            "id": self.id,
            "name": self.name,
            "supercategory": self.supercategory
        }
    
    @classmethod
    def from_dict(cls, d: Dict) -> "Category":
        return cls(**d)


class ConstructionSafetyDataset:
    """
    施工安全数据集管理类
    支持COCO扩展格式（含空间关系）
    """
    
    # 标准类别定义
    DEFAULT_CATEGORIES = [
        {"id": 1, "name": "person", "supercategory": "human"},
        {"id": 2, "name": "helmet", "supercategory": "ppe"},
        {"id": 3, "name": "vest", "supercategory": "ppe"},
        {"id": 4, "name": "harness", "supercategory": "ppe"},
        {"id": 5, "name": "edge", "supercategory": "environment"},
        {"id": 6, "name": "opening", "supercategory": "environment"},
        {"id": 7, "name": "guardrail", "supercategory": "environment"},
        {"id": 8, "name": "scaffold", "supercategory": "environment"},
    ]
    
    def __init__(self):
        self.images: List[ImageInfo] = []
        self.annotations: List[ExtendedAnnotation] = []
        self.categories: List[Category] = []
        self.spatial_relations: List[SpatialRelation] = []
        self.info: Dict = {
            "description": "Construction Safety Dataset",
            "version": "1.0",
            "year": datetime.now().year,
            "contributor": "Xia Yijia",
            "date_created": datetime.now().isoformat()
        }
        
    def initialize_categories(self):
        """初始化标准类别"""
        self.categories = [Category.from_dict(c) for c in self.DEFAULT_CATEGORIES]
    
    def add_image(self, image_info: ImageInfo) -> int:
        """
        添加图像信息
        
        Returns:
            图像ID
        """
        self.images.append(image_info)
        return image_info.id
    
    def add_annotation(self, annotation: ExtendedAnnotation) -> int:
        """
        添加标注
        
        Returns:
            标注ID
        """
        self.annotations.append(annotation)
        return annotation.id
    
    def add_spatial_relation(self, relation: SpatialRelation) -> str:
        """
        添加空间关系
        
        Returns:
            关系ID
        """
        self.spatial_relations.append(relation)
        return relation.id
    
    def to_coco_format(self) -> Dict:
        """
        转换为COCO格式字典
        
        Returns:
            COCO格式字典
        """
        data = {
            "info": self.info,
            "images": [img.to_dict() for img in self.images],
            "annotations": [ann.to_dict() for ann in self.annotations],
            "categories": [cat.to_dict() for cat in self.categories],
        }
        
        # 添加空间关系（扩展字段）
        if self.spatial_relations:
            data["spatial_relations"] = [rel.to_dict() for rel in self.spatial_relations]
        
        return data
    
    def save_to_file(self, filepath: str):
        """保存到JSON文件"""
        data = self.to_coco_format()
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        print(f"✓ 数据集已保存: {filepath}")
    
    @classmethod
    def load_from_file(cls, filepath: str) -> "ConstructionSafetyDataset":
        """从JSON文件加载"""
        with open(filepath, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        dataset = cls()
        dataset.info = data.get("info", {})
        dataset.images = [ImageInfo.from_dict(img) for img in data.get("images", [])]
        dataset.annotations = [ExtendedAnnotation.from_dict(ann) for ann in data.get("annotations", [])]
        dataset.categories = [Category.from_dict(cat) for cat in data.get("categories", [])]
        dataset.spatial_relations = [SpatialRelation.from_dict(rel) for rel in data.get("spatial_relations", [])]
        
        return dataset
    
    def get_image_annotations(self, image_id: int) -> List[ExtendedAnnotation]:
        """获取指定图像的所有标注"""
        return [ann for ann in self.annotations if ann.image_id == image_id]
    
    def get_annotation_relations(self, annotation_id: int) -> List[SpatialRelation]:
        """获取指定标注相关的所有空间关系"""
        return [rel for rel in self.spatial_relations 
                if rel.subject_id == annotation_id or rel.object_id == annotation_id]
    
    def get_risk_statistics(self) -> Dict:
        """获取风险统计信息"""
        stats = {
            "total_images": len(self.images),
            "total_annotations": len(self.annotations),
            "total_relations": len(self.spatial_relations),
            "risk_distribution": {level.name_cn: 0 for level in RiskLevel}
        }
        
        for ann in self.annotations:
            if ann.risk_level is not None:
                level_name = RiskLevel(ann.risk_level).name_cn
                stats["risk_distribution"][level_name] += 1
        
        stats["risk_trigger_relations"] = sum(1 for rel in self.spatial_relations if rel.risk_trigger)
        
        return stats


def create_empty_annotation_file(filepath: str):
    """创建空的标注文件模板"""
    dataset = ConstructionSafetyDataset()
    dataset.initialize_categories()
    dataset.save_to_file(filepath)
    print(f"✓ 创建空标注模板: {filepath}")


if __name__ == "__main__":
    # 示例：创建示例标注
    print("="*60)
    print("COCO扩展标注格式示例")
    print("="*60)
    
    dataset = ConstructionSafetyDataset()
    dataset.initialize_categories()
    
    # 添加图像
    img = ImageInfo(
        id=1,
        file_name="site_001_20240115.jpg",
        height=1080,
        width=1920,
        date_captured="2024-01-15T09:30:00",
        site_id="site_001"
    )
    dataset.add_image(img)
    
    # 添加人员标注
    person_ann = ExtendedAnnotation(
        id=1,
        image_id=1,
        category_id=1,  # person
        bbox=[100, 200, 50, 180],
        area=9000,
        attributes=PersonAttributes(
            ppe_status=PPEStatus(helmet=False, vest=True, harness=False),
            activity=ActivityType.STANDING.value
        ).to_dict(),
        risk_level=RiskLevel.HIGH.value
    )
    dataset.add_annotation(person_ann)
    
    # 添加临边标注
    edge_ann = ExtendedAnnotation(
        id=2,
        image_id=1,
        category_id=5,  # edge
        bbox=[150, 380, 250, 20],
        area=5000,
        segmentation=[[150, 380, 400, 380, 400, 400, 150, 400]],
        attributes=EnvironmentAttributes(
            edge_type=EdgeType.FLOOR_EDGE.value,
            has_guardrail=False,
            height_from_ground=12.0
        ).to_dict()
    )
    dataset.add_annotation(edge_ann)
    
    # 添加空间关系（关键创新）
    relation = SpatialRelation(
        id="rel_001",
        subject_id=1,  # person
        object_id=2,   # edge
        relation_type=RelationType.VIOLATES.value,
        distance_pixels=30,
        distance_meters=0.6,
        risk_trigger=True,
        confidence=0.95
    )
    dataset.add_spatial_relation(relation)
    
    # 保存示例
    Path("./data/annotations").mkdir(parents=True, exist_ok=True)
    dataset.save_to_file("./data/annotations/example_extended_coco.json")
    
    # 打印统计
    print("\n数据集统计:")
    stats = dataset.get_risk_statistics()
    for key, value in stats.items():
        print(f"  {key}: {value}")
