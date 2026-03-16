#!/usr/bin/env python3
"""
离线测试 - 使用已知的模型返回坐标来测试不同映射方案

已知数据:
- 原图尺寸: 640x640
- 模型返回坐标: [448, 145, 670, 584] 和 [714, 446, 884, 817]
"""

import cv2
import numpy as np
from pathlib import Path


def test_mappings(image_path: str):
    """测试不同的坐标映射方案"""
    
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
    
    h, w = img.shape[:2]
    print(f"图片实际尺寸: {w}x{h}")
    print(f"期望尺寸: {orig_width}x{orig_height}")
    
    # 如果图片被resize了，需要调整
    if w != orig_width or h != orig_height:
        print(f"警告: 图片尺寸与期望不符，将调整")
        img = cv2.resize(img, (orig_width, orig_height))
    
    # 测试不同的模型处理尺寸
    test_sizes = [448, 672, 768, 896, 1024]
    
    for model_size in test_sizes:
        print(f"\n{'='*60}")
        print(f"测试模型尺寸: {model_size}x{model_size}")
        print(f"{'='*60}")
        
        scale = orig_width / model_size
        print(f"缩放比例: {scale:.4f}")
        
        # 创建对比图
        img_result = img.copy()
        
        for name, bbox in model_bboxes:
            # 映射坐标
            mapped = [v * scale for v in bbox]
            x1, y1, x2, y2 = [int(v) for v in mapped]
            
            print(f"\n{name}:")
            print(f"  模型坐标: {bbox}")
            print(f"  映射后: {mapped}")
            print(f"  整数坐标: [{x1}, {y1}, {x2}, {y2}]")
            
            # 检查是否在合理范围内
            valid = (0 <= x1 < x2 <= orig_width and 0 <= y1 < y2 <= orig_height)
            print(f"  范围检查: {'通过' if valid else '越界'}")
            
            # 绘制
            color = (0, 255, 0) if valid else (0, 0, 255)
            cv2.rectangle(img_result, (x1, y1), (x2, y2), color, 2)
            cv2.putText(img_result, f"{name}", (x1, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)
        
        # 添加尺寸标注
        cv2.putText(img_result, f"Model: {model_size}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 0, 0), 2)
        
        # 保存
        output_path = f"offline_test_{model_size}.jpg"
        cv2.imwrite(output_path, img_result)
        print(f"\n结果保存: {output_path}")


def interactive_test(image_path: str):
    """交互式测试 - 手动输入坐标"""
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法加载图片: {image_path}")
        return
    
    h, w = img.shape[:2]
    print(f"\n图片尺寸: {w}x{h}")
    print("\n请输入模型返回的bbox (格式: x1 y1 x2 y2)")
    print("或输入 'q' 退出")
    
    while True:
        user_input = input("\nbbox> ").strip()
        
        if user_input.lower() == 'q':
            break
        
        try:
            bbox = [float(x) for x in user_input.split()]
            if len(bbox) != 4:
                print("需要4个数值")
                continue
            
            print(f"模型坐标: {bbox}")
            
            # 测试不同尺寸
            for model_size in [448, 672, 896, 1024]:
                scale = w / model_size
                mapped = [v * scale for v in bbox]
                x1, y1, x2, y2 = [int(v) for v in mapped]
                
                valid = (0 <= x1 < x2 <= w and 0 <= y1 < y2 <= h)
                status = "✓" if valid else "✗"
                print(f"  {status} size={model_size}: [{x1}, {y1}, {x2}, {y2}]")
                
        except Exception as e:
            print(f"错误: {e}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='离线测试坐标映射')
    parser.add_argument('--image', required=True, help='图片路径')
    parser.add_argument('--interactive', action='store_true', help='交互式模式')
    args = parser.parse_args()
    
    if args.interactive:
        interactive_test(args.image)
    else:
        test_mappings(args.image)
