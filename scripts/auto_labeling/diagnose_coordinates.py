#!/usr/bin/env python3
"""
坐标诊断工具
用于分析标注结果的坐标分布，帮助识别坐标转换问题

使用:
    python diagnose_coordinates.py --annotation_file data/auto_annotations/.../annotations.json
"""

import json
import argparse
from pathlib import Path
from collections import defaultdict
import math


def analyze_coordinates(annotation_file: str):
    """分析标注文件中的坐标分布"""
    
    with open(annotation_file, 'r') as f:
        data = json.load(f)
    
    annotations = data.get('annotations', [])
    images = {img['id']: img for img in data.get('images', [])}
    
    print(f"总共 {len(annotations)} 个标注框")
    print(f"来自 {len(images)} 张图片")
    print("=" * 60)
    
    # 按类别统计
    by_category = defaultdict(list)
    for ann in annotations:
        cat_id = ann.get('category_id', -1)
        by_category[cat_id].append(ann)
    
    # 获取类别名称映射
    categories = {cat['id']: cat['name'] for cat in data.get('categories', [])}
    
    print("\n【按类别统计】")
    for cat_id, anns in sorted(by_category.items()):
        cat_name = categories.get(cat_id, f"unknown_{cat_id}")
        print(f"\n{cat_name}: {len(anns)} 个")
        
        # 分析坐标分布
        bbox_areas = []
        bbox_widths = []
        bbox_heights = []
        
        for ann in anns:
            x, y, w, h = ann['bbox']  # COCO格式: x, y, w, h
            bbox_areas.append(w * h)
            bbox_widths.append(w)
            bbox_heights.append(h)
        
        if bbox_areas:
            print(f"  面积统计:")
            print(f"    平均: {sum(bbox_areas)/len(bbox_areas):.1f}")
            print(f"    最小: {min(bbox_areas):.1f}")
            print(f"    最大: {max(bbox_areas):.1f}")
            print(f"    中位数: {sorted(bbox_areas)[len(bbox_areas)//2]:.1f}")
            
            print(f"  宽度统计: 平均={sum(bbox_widths)/len(bbox_widths):.1f}, 范围=[{min(bbox_widths):.1f}, {max(bbox_widths):.1f}]")
            print(f"  高度统计: 平均={sum(bbox_heights)/len(bbox_heights):.1f}, 范围=[{min(bbox_heights):.1f}, {max(bbox_heights):.1f}]")
    
    # 分析每张图片的坐标分布
    print("\n" + "=" * 60)
    print("【图片级别的坐标分析】")
    
    potential_issues = []
    
    for img_id, img in images.items():
        img_anns = [ann for ann in annotations if ann['image_id'] == img_id]
        if not img_anns:
            continue
        
        img_w, img_h = img['width'], img['height']
        
        for ann in img_anns:
            x, y, w, h = ann['bbox']
            issues = []
            
            # 检查1: 坐标是否可能为归一化值
            if max(x, y, w, h) < 1.5 and max(img_w, img_h) > 100:
                issues.append("可能是归一化坐标")
            
            # 检查2: 坐标是否超出图片范围
            if x + w > img_w * 1.5 or y + h > img_h * 1.5:
                issues.append(f"坐标超出图片范围 (img:{img_w}x{img_h}, bbox:[{x:.1f},{y:.1f},{w:.1f},{h:.1f}])")
            
            # 检查3: 框是否过小
            if w < 5 or h < 5:
                issues.append(f"框太小 ({w:.1f}x{h:.1f})")
            
            # 检查4: 框是否过大
            if w > img_w * 0.95 or h > img_h * 0.95:
                issues.append(f"框太大 ({w:.1f}x{h:.1f})")
            
            if issues:
                cat_name = categories.get(ann.get('category_id', -1), 'unknown')
                potential_issues.append({
                    'image_id': img_id,
                    'category': cat_name,
                    'bbox': ann['bbox'],
                    'issues': issues
                })
    
    if potential_issues:
        print(f"\n发现 {len(potential_issues)} 个潜在问题:")
        for i, issue in enumerate(potential_issues[:10]):  # 只显示前10个
            print(f"\n  问题 {i+1}:")
            print(f"    图片: {issue['image_id']}")
            print(f"    类别: {issue['category']}")
            print(f"    坐标: {issue['bbox']}")
            print(f"    问题: {', '.join(issue['issues'])}")
        
        if len(potential_issues) > 10:
            print(f"\n  ... 还有 {len(potential_issues) - 10} 个问题未显示")
    else:
        print("\n✓ 未发现明显的坐标问题")
    
    # 给出建议
    print("\n" + "=" * 60)
    print("【建议】")
    
    # 检查是否有归一化坐标问题
    normalized_count = sum(1 for issue in potential_issues if "归一化" in str(issue['issues']))
    if normalized_count > len(annotations) * 0.1:
        print("⚠ 检测到大量可能的归一化坐标问题")
        print("  建议: 在配置文件中降低 normalize_threshold 值")
    
    # 检查是否有超出范围问题
    out_of_range_count = sum(1 for issue in potential_issues if "超出" in str(issue['issues']))
    if out_of_range_count > len(annotations) * 0.1:
        print("⚠ 检测到大量坐标超出图片范围的问题")
        print("  建议: 检查模型返回的坐标格式，可能需要调整坐标映射逻辑")
    
    print("\n✓ 诊断完成")


def compare_with_groundtruth(annotation_file: str, gt_file: str):
    """对比自动标注和真实标注"""
    
    with open(annotation_file, 'r') as f:
        pred_data = json.load(f)
    
    with open(gt_file, 'r') as f:
        gt_data = json.load(f)
    
    # 计算IoU等指标的简化版本
    print("对比功能待实现")


def main():
    parser = argparse.ArgumentParser(description="坐标诊断工具")
    parser.add_argument("--annotation_file", required=True, help="标注文件路径(COCO格式)")
    parser.add_argument("--gt_file", help="真实标注文件路径(可选)")
    
    args = parser.parse_args()
    
    analyze_coordinates(args.annotation_file)
    
    if args.gt_file:
        compare_with_groundtruth(args.annotation_file, args.gt_file)


if __name__ == "__main__":
    main()
