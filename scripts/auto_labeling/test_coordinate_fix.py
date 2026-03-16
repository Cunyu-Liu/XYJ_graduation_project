#!/usr/bin/env python3
"""
测试坐标修复效果
对比修复前后的坐标转换结果
"""

import sys
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.auto_labeling.qwen3vl_auto_label import Qwen3VLAnnotator
import yaml


def test_coordinate_conversion():
    """测试坐标转换逻辑"""
    
    # 加载配置
    config_path = Path(__file__).parent / "config.yaml"
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 创建 annotator（不实际调用API）
    annotator = Qwen3VLAnnotator(config)
    
    print("=" * 70)
    print("坐标转换修复测试")
    print("=" * 70)
    
    # 测试用例：(bbox, img_width, img_height, description)
    test_cases = [
        # 测试用例1：坐标在范围内（应该直接使用）
        ([100, 200, 300, 400], 640, 640, "坐标在范围内"),
        
        # 测试用例2：归一化坐标
        ([0.1, 0.2, 0.5, 0.8], 640, 640, "归一化坐标"),
        
        # 测试用例3：坐标超出，模型尺寸可能是 672
        ([447, 146, 672, 583], 640, 640, "坐标超出(672)，正方形图片"),
        
        # 测试用例4：坐标超出，模型尺寸可能是 768
        ([550, 207, 940, 640], 640, 640, "坐标超出(768)，正方形图片"),
        
        # 测试用例5：坐标超出，模型尺寸可能是 1024
        ([100, 200, 900, 1000], 640, 640, "坐标超出(1024)，正方形图片"),
        
        # 测试用例6：长方形图片（1920x1080），模型尺寸可能是1024
        ([447, 146, 672, 583], 1920, 1080, "坐标超出(672)，长方形图片"),
        
        # 测试用例7：实际日志中的例子
        ([79, 322, 298, 997], 640, 640, "实际案例：max_coord=997 -> 1024"),
        
        # 测试用例8：实际日志中的例子
        ([717, 446, 881, 820], 640, 640, "实际案例：max_coord=881 -> 896"),
    ]
    
    for i, (bbox, img_w, img_h, desc) in enumerate(test_cases, 1):
        print(f"\n测试 {i}: {desc}")
        print(f"  输入: bbox={bbox}, 图片尺寸=({img_w}, {img_h})")
        
        result = annotator._convert_bbox(bbox, img_w, img_h)
        
        # 计算转换后的宽高
        w = result[2] - result[0]
        h = result[3] - result[1]
        
        print(f"  输出: bbox={result}")
        print(f"  验证: 宽={w:.1f}, 高={h:.1f}")
        
        # 检查是否在合理范围内
        if w > 0 and h > 0:
            print(f"  状态: ✓ 有效")
        else:
            print(f"  状态: ✗ 无效（宽度或高度为0）")


def test_with_mock_api_response():
    """使用模拟的API响应测试完整流程"""
    
    print("\n" + "=" * 70)
    print("模拟API响应测试")
    print("=" * 70)
    
    # 模拟模型返回的坐标（基于不同模型处理尺寸）
    mock_responses = [
        {
            "name": "模型处理尺寸 672",
            "annotations": [
                {"category": "person", "bbox": [100, 100, 300, 500], "confidence": 0.9},
                {"category": "helmet", "bbox": [600, 50, 650, 100], "confidence": 0.85},
            ],
            "img_size": (640, 640),
            "model_size": 672
        },
        {
            "name": "模型处理尺寸 768",
            "annotations": [
                {"category": "person", "bbox": [200, 150, 500, 700], "confidence": 0.9},
            ],
            "img_size": (640, 640),
            "model_size": 768
        },
        {
            "name": "模型处理尺寸 1024",
            "annotations": [
                {"category": "person", "bbox": [300, 200, 600, 900], "confidence": 0.9},
                {"category": "scaffolding", "bbox": [0, 0, 1024, 1024], "confidence": 0.8},
            ],
            "img_size": (640, 640),
            "model_size": 1024
        },
    ]
    
    for mock in mock_responses:
        print(f"\n场景: {mock['name']}")
        img_w, img_h = mock['img_size']
        model_size = mock['model_size']
        scale = max(img_w, img_h) / model_size
        
        print(f"  图片尺寸: ({img_w}, {img_h})")
        print(f"  估计模型尺寸: {model_size}")
        print(f"  计算缩放比例: {scale:.4f}")
        
        for ann in mock['annotations']:
            bbox = ann['bbox']
            category = ann['category']
            
            # 模拟转换
            max_coord = max(bbox)
            if max_coord > max(img_w, img_h):
                # 坐标超出，使用模型尺寸映射
                converted = [v * scale for v in bbox]
            else:
                converted = bbox
            
            print(f"  [{category}] {bbox} -> {converted}")


if __name__ == '__main__':
    test_coordinate_conversion()
    test_with_mock_api_response()
    print("\n" + "=" * 70)
    print("测试完成！")
    print("=" * 70)
