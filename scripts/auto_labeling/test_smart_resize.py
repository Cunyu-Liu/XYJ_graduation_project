#!/usr/bin/env python3
"""
测试 Smart Resize 场景

Qwen3-VL 可能使用 Smart Resize:
1. 将长边 resize 到目标尺寸（如 896）
2. 短边按比例 resize，然后 padding 到目标尺寸
3. 在这种方案下，有效区域的坐标需要转换
"""

import cv2
import numpy as np
from pathlib import Path


def test_smart_resize(image_path: str):
    """测试 Smart Resize 方案的坐标映射"""
    
    # 已知数据
    orig_width, orig_height = 640, 640
    model_bbox_1 = [448, 145, 670, 584]
    model_bbox_2 = [714, 446, 884, 817]
    
    model_bboxes = [
        ("person1", model_bbox_1),
        ("person2", model_bbox_2)
    ]
    
    # 加载图片
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法加载图片: {image_path}")
        return
    
    # 测试不同的目标尺寸
    target_sizes = [448, 672, 896, 1024]
    
    for target_size in target_sizes:
        print(f"\n{'='*60}")
        print(f"Smart Resize 目标尺寸: {target_size}")
        print(f"{'='*60}")
        
        # Smart Resize 逻辑
        # 1. 计算缩放比例（基于长边）
        long_edge = max(orig_width, orig_height)
        scale = target_size / long_edge
        
        # 2. 计算 resize 后的尺寸
        new_width = int(orig_width * scale)
        new_height = int(orig_height * scale)
        
        # 3. 计算 padding
        pad_left = (target_size - new_width) // 2
        pad_top = (target_size - new_height) // 2
        
        print(f"原图: {orig_width}x{orig_height}")
        print(f"缩放比例: {scale:.4f}")
        print(f"Resize后: {new_width}x{new_height}")
        print(f"Padding: left={pad_left}, top={pad_top}")
        print(f"画布: {target_size}x{target_size}")
        
        # 坐标映射: 模型坐标 -> 原图坐标
        # 模型坐标是相对于 target_size x target_size 画布的
        # 需要减去 padding，然后除以 scale
        
        img_result = img.copy()
        
        for name, bbox in model_bboxes:
            x1, y1, x2, y2 = bbox
            
            # 映射回原图坐标
            # 先减去 padding（如果在有效区域内）
            x1_orig = (x1 - pad_left) / scale
            y1_orig = (y1 - pad_top) / scale
            x2_orig = (x2 - pad_left) / scale
            y2_orig = (y2 - pad_top) / scale
            
            mapped = [x1_orig, y1_orig, x2_orig, y2_orig]
            x1_i, y1_i, x2_i, y2_i = [int(v) for v in mapped]
            
            print(f"\n{name}:")
            print(f"  模型坐标: {bbox}")
            print(f"  映射后: {[round(v, 1) for v in mapped]}")
            print(f"  整数: [{x1_i}, {y1_i}, {x2_i}, {y2_i}]")
            
            # 检查是否有效
            valid = (0 <= x1_i < x2_i <= orig_width and 0 <= y1_i < y2_i <= orig_height)
            print(f"  有效: {valid}")
            
            # 绘制
            color = (0, 255, 0) if valid else (0, 0, 255)
            cv2.rectangle(img_result, (x1_i, y1_i), (x2_i, y2_i), color, 2)
            cv2.putText(img_result, name, (x1_i, y1_i-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # 保存
        cv2.putText(img_result, f"Smart-{target_size}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        output_path = f"smart_resize_{target_size}.jpg"
        cv2.imwrite(output_path, img_result)
        print(f"\n结果: {output_path}")


def test_reverse_scaling(image_path: str):
    """
    反向测试：假设某个映射是正确的，反推模型处理尺寸
    """
    
    # 假设 person1 的正确 bbox 大约是 [320, 103, 478, 417]（基于896映射）
    # 或者 [280, 90, 418, 365]（基于1024映射）
    
    # 让我们从模型坐标反推
    model_bbox = [448, 145, 670, 584]
    
    # 不同映射方式下的目标坐标
    candidates = {
        "896_linear": [320, 103, 478, 417],
        "1024_linear": [280, 90, 418, 365],
    }
    
    print(f"\n{'='*60}")
    print("反向推导模型处理尺寸")
    print(f"{'='*60}")
    print(f"模型原始坐标: {model_bbox}")
    print()
    
    for name, target in candidates.items():
        # 计算需要的缩放比例
        scale_x = target[0] / model_bbox[0]
        scale_y = target[1] / model_bbox[1]
        
        # 反推模型处理尺寸
        model_size_x = 640 / scale_x
        model_size_y = 640 / scale_y
        
        print(f"{name}:")
        print(f"  目标坐标: {target}")
        print(f"  计算缩放: x={scale_x:.4f}, y={scale_y:.4f}")
        print(f"  反推尺寸: x={model_size_x:.1f}, y={model_size_y:.1f}")
        print()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='测试 Smart Resize')
    parser.add_argument('--image', required=True, help='图片路径')
    args = parser.parse_args()
    
    test_smart_resize(args.image)
    test_reverse_scaling(args.image)
