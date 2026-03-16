"""
施工安全场景数据增强
针对工地环境的特定增强策略

注意：空间关系计算时，必须对distance_pixels进行相应变换！
"""

import random
import numpy as np
from typing import Dict, List, Tuple, Optional, Callable
from dataclasses import dataclass
import albumentations as A
from albumentations.pytorch import ToTensorV2


@dataclass
class AugmentationConfig:
    """数据增强配置"""
    # 颜色变换概率
    color_jitter_prob: float = 0.3
    # 模糊概率
    blur_prob: float = 0.2
    # 天气效果概率
    weather_prob: float = 0.1
    # 几何变换概率
    geometry_prob: float = 0.5
    # 噪声概率
    noise_prob: float = 0.1
    # 遮挡概率（模拟工地遮挡）
    occlusion_prob: float = 0.15


def get_training_augmentation(config: Optional[AugmentationConfig] = None) -> A.Compose:
    """
    获取训练数据增强管道
    
    针对工地场景的特定增强：
    - 光照变化（模拟早晚/阴晴）
    - 模糊（模拟摄像头抖动/扬尘）
    - 遮挡（模拟脚手架/设备遮挡人员）
    - 天气效果（雨天、阴影）
    
    Args:
        config: 增强配置
        
    Returns:
        Albumentations变换管道
    """
    if config is None:
        config = AugmentationConfig()
    
    transforms = [
        # ========== 颜色/光照变换 ==========
        A.OneOf([
            A.RandomBrightnessContrast(
                brightness_limit=0.3,
                contrast_limit=0.3,
                p=1.0
            ),
            A.RandomGamma(
                gamma_limit=(70, 130),
                p=1.0
            ),
            A.CLAHE(
                clip_limit=4.0,
                tile_grid_size=(8, 8),
                p=1.0
            ),
            A.HueSaturationValue(
                hue_shift_limit=20,
                sat_shift_limit=30,
                val_shift_limit=20,
                p=1.0
            )
        ], p=config.color_jitter_prob),
        
        # ========== 模糊（模拟扬尘/抖动） ==========
        A.OneOf([
            A.MotionBlur(
                blur_limit=7,
                p=1.0
            ),
            A.MedianBlur(
                blur_limit=7,
                p=1.0
            ),
            A.GaussianBlur(
                blur_limit=7,
                sigma_limit=2,
                p=1.0
            ),
            A.GlassBlur(
                sigma=0.3,
                max_delta=2,
                iterations=1,
                p=1.0
            )  # 模拟扬尘颗粒感
        ], p=config.blur_prob),
        
        # ========== 天气效果 ==========
        A.OneOf([
            A.RandomRain(
                slant_lower=-10,
                slant_upper=10,
                drop_length=15,
                drop_width=1,
                drop_color=(200, 200, 200),
                blur_value=3,
                brightness_coefficient=0.9,
                rain_type='drizzle',
                p=1.0
            ),
            A.RandomShadow(
                num_shadows_lower=1,
                num_shadows_upper=2,
                shadow_dimension=5,
                p=1.0
            ),
            A.RandomSunFlare(
                flare_roi=(0, 0, 1, 0.5),
                angle_lower=0,
                angle_upper=1,
                num_flare_circles_lower=2,
                num_flare_circles_upper=4,
                src_radius=200,
                p=1.0
            )  # 模拟强光眩光
        ], p=config.weather_prob),
        
        # ========== 噪声 ==========
        A.OneOf([
            A.GaussNoise(
                var_limit=(10.0, 50.0),
                p=1.0
            ),
            A.ISONoise(
                intensity=(0.1, 0.5),
                p=1.0
            ),
            A.MultiplicativeNoise(
                multiplier=(0.9, 1.1),
                p=1.0
            )
        ], p=config.noise_prob),
        
        # ========== 遮挡（模拟脚手架/设备） ==========
        A.OneOf([
            A.CoarseDropout(
                max_holes=8,
                max_height=32,
                max_width=32,
                min_holes=2,
                min_height=8,
                min_width=8,
                fill_value=0,
                p=1.0
            ),
            A.GridDropout(
                ratio=0.2,
                unit_size_min=10,
                unit_size_max=30,
                holes_number_x=5,
                holes_number_y=5,
                shift_x=0,
                shift_y=0,
                random_offset=True,
                fill_value=0,
                p=1.0
            )
        ], p=config.occlusion_prob),
        
        # ========== 几何变换（谨慎使用） ==========
        A.HorizontalFlip(p=0.5),
        
        A.ShiftScaleRotate(
            shift_limit=0.1,
            scale_limit=0.1,
            rotate_limit=15,
            border_mode=0,  # BORDER_CONSTANT
            p=config.geometry_prob
        ),
        
        # 归一化（与ImageNet预训练模型一致）
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        
        ToTensorV2()
    ]
    
    return A.Compose(
        transforms,
        bbox_params=A.BboxParams(
            format='coco',
            label_fields=['category_ids'],
            min_visibility=0.3  # 变换后bbox可见度阈值
        )
    )


def get_validation_augmentation() -> A.Compose:
    """
    验证/测试数据增强（仅归一化）
    """
    return A.Compose([
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ], bbox_params=A.BboxParams(
        format='coco',
        label_fields=['category_ids']
    ))


def get_strong_augmentation() -> A.Compose:
    """
    强数据增强（用于半监督/自监督学习）
    """
    return A.Compose([
        # 强颜色抖动
        A.ColorJitter(
            brightness=0.4,
            contrast=0.4,
            saturation=0.4,
            hue=0.1,
            p=0.8
        ),
        
        # 强模糊
        A.OneOf([
            A.GaussianBlur(blur_limit=11, p=1.0),
            A.MotionBlur(blur_limit=15, p=1.0)
        ], p=0.5),
        
        # 强噪声
        A.OneOf([
            A.GaussNoise(var_limit=(50.0, 150.0), p=1.0),
            A.ISONoise(intensity=(0.5, 1.0), p=1.0)
        ], p=0.3),
        
        # 几何变换
        A.ShiftScaleRotate(
            shift_limit=0.2,
            scale_limit=0.2,
            rotate_limit=30,
            p=0.5
        ),
        
        A.HorizontalFlip(p=0.5),
        
        # Cutout（强遮挡）
        A.CoarseDropout(
            max_holes=16,
            max_height=64,
            max_width=64,
            min_holes=4,
            fill_value=0,
            p=0.5
        ),
        
        A.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        ),
        ToTensorV2()
    ])


class SpatialRelationAugmentor:
    """
    空间关系数据增强器
    
    注意：几何变换后需要重新计算空间关系中的距离
    """
    
    def __init__(self, pixel_to_meter_ratio: float = 0.01):
        """
        Args:
            pixel_to_meter_ratio: 像素到米的转换比例
        """
        self.pixel_to_meter_ratio = pixel_to_meter_ratio
    
    def adjust_spatial_relations(
        self,
        relations: List[Dict],
        scale_factor: float = 1.0,
        rotation_angle: float = 0.0
    ) -> List[Dict]:
        """
        根据几何变换调整空间关系
        
        Args:
            relations: 原始空间关系列表
            scale_factor: 缩放因子（来自ShiftScaleRotate）
            rotation_angle: 旋转角度（度）
            
        Returns:
            调整后的空间关系
        """
        adjusted = []
        
        for rel in relations:
            new_rel = rel.copy()
            
            # 调整像素距离
            if "distance_pixels" in rel:
                # 缩放影响距离
                new_distance = rel["distance_pixels"] * scale_factor
                new_rel["distance_pixels"] = new_distance
                
                # 更新实际距离
                new_rel["distance_meters"] = new_distance * self.pixel_to_meter_ratio
            
            # 旋转不改变欧氏距离，但可能影响方向关系
            # 这里可以添加更复杂的空间关系调整逻辑
            
            adjusted.append(new_rel)
        
        return adjusted
    
    def recalculate_distances_after_transform(
        self,
        annotations: List[Dict],
        relations: List[Dict]
    ) -> List[Dict]:
        """
        变换后重新计算空间关系距离
        
        Args:
            annotations: 变换后的标注列表（包含新bbox）
            relations: 原始空间关系
            
        Returns:
            更新距离后的空间关系
        """
        # 创建标注ID到bbox的映射
        ann_dict = {ann["id"]: ann for ann in annotations}
        
        updated_relations = []
        
        for rel in relations:
            subject_id = rel.get("subject_id")
            object_id = rel.get("object_id")
            
            if subject_id not in ann_dict or object_id not in ann_dict:
                continue
            
            subject_ann = ann_dict[subject_id]
            object_ann = ann_dict[object_id]
            
            # 计算新的像素距离
            new_distance = self._compute_bbox_distance(
                subject_ann["bbox"],
                object_ann["bbox"]
            )
            
            new_rel = rel.copy()
            new_rel["distance_pixels"] = new_distance
            new_rel["distance_meters"] = new_distance * self.pixel_to_meter_ratio
            
            updated_relations.append(new_rel)
        
        return updated_relations
    
    def _compute_bbox_distance(self, bbox1: List[float], bbox2: List[float]) -> float:
        """
        计算两个bbox中心点之间的距离
        
        Args:
            bbox1: [x, y, width, height]
            bbox2: [x, y, width, height]
            
        Returns:
            欧氏距离（像素）
        """
        # 计算中心点
        center1 = (bbox1[0] + bbox1[2]/2, bbox1[1] + bbox1[3]/2)
        center2 = (bbox2[0] + bbox2[2]/2, bbox2[1] + bbox2[3]/2)
        
        # 欧氏距离
        distance = np.sqrt(
            (center1[0] - center2[0])**2 + 
            (center1[1] - center2[1])**2
        )
        
        return float(distance)


def apply_augmentation_with_spatial_relations(
    image: np.ndarray,
    annotations: List[Dict],
    spatial_relations: List[Dict],
    transform: A.Compose,
    pixel_to_meter_ratio: float = 0.01
) -> Tuple[np.ndarray, List[Dict], List[Dict]]:
    """
    应用数据增强并更新空间关系
    
    Args:
        image: 输入图像
        annotations: 标注列表
        spatial_relations: 空间关系列表
        transform: Albumentations变换
        pixel_to_meter_ratio: 像素到米比例
        
    Returns:
        (增强后图像, 增强后标注, 更新后的空间关系)
    """
    # 准备bbox格式
    bboxes = [ann["bbox"] for ann in annotations]
    category_ids = [ann["category_id"] for ann in annotations]
    
    # 应用变换
    transformed = transform(
        image=image,
        bboxes=bboxes,
        category_ids=category_ids
    )
    
    # 更新标注
    transformed_anns = []
    for i, ann in enumerate(annotations):
        if i < len(transformed["bboxes"]):
            new_ann = ann.copy()
            new_ann["bbox"] = list(transformed["bboxes"][i])
            transformed_anns.append(new_ann)
    
    # 更新空间关系
    augmentor = SpatialRelationAugmentor(pixel_to_meter_ratio)
    updated_relations = augmentor.recalculate_distances_after_transform(
        transformed_anns, spatial_relations
    )
    
    return transformed["image"], transformed_anns, updated_relations


# ========== 增强策略预设 ==========

AUGMENTATION_PRESETS = {
    "light": A.Compose([
        A.HorizontalFlip(p=0.5),
        A.RandomBrightnessContrast(p=0.2),
        A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ToTensorV2()
    ], bbox_params=A.BboxParams(format='coco', label_fields=['category_ids'])),
    
    "medium": get_training_augmentation(AugmentationConfig(
        color_jitter_prob=0.3,
        blur_prob=0.2,
        weather_prob=0.1,
        geometry_prob=0.5,
        noise_prob=0.1,
        occlusion_prob=0.15
    )),
    
    "heavy": get_strong_augmentation(),
    
    "validation": get_validation_augmentation()
}


def get_augmentation_pipeline(preset: str = "medium") -> A.Compose:
    """
    获取预设的增强管道
    
    Args:
        preset: 预设名称 (light/medium/heavy/validation)
        
    Returns:
        Albumentations变换管道
    """
    if preset not in AUGMENTATION_PRESETS:
        raise ValueError(f"Unknown preset: {preset}. Choose from {list(AUGMENTATION_PRESETS.keys())}")
    
    return AUGMENTATION_PRESETS[preset]


if __name__ == "__main__":
    # 测试数据增强
    import cv2
    from pathlib import Path
    
    print("="*60)
    print("施工安全场景数据增强测试")
    print("="*60)
    
    # 创建测试图像
    test_image = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    
    # 测试标注
    test_annotations = [
        {"id": 1, "bbox": [100, 100, 50, 80], "category_id": 1},
        {"id": 2, "bbox": [200, 150, 100, 50], "category_id": 5}
    ]
    
    test_relations = [
        {
            "id": "rel_1",
            "subject_id": 1,
            "object_id": 2,
            "distance_pixels": 80.0,
            "distance_meters": 0.8
        }
    ]
    
    # 测试各种增强
    for preset in ["light", "medium", "heavy"]:
        print(f"\n测试 {preset} 增强:")
        transform = get_augmentation_pipeline(preset)
        
        try:
            result = transform(
                image=test_image,
                bboxes=[ann["bbox"] for ann in test_annotations],
                category_ids=[ann["category_id"] for ann in test_annotations]
            )
            print(f"  ✓ 变换成功: {result['image'].shape}")
            print(f"  输出bbox数量: {len(result['bboxes'])}")
        except Exception as e:
            print(f"  ✗ 变换失败: {e}")
    
    print("\n✓ 增强测试完成")
