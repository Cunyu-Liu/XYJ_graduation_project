#!/usr/bin/env python3
"""
数据集可视化脚本
用于展示 Work at Height Safety Dataset 的统计信息和样本
"""

import json
import sys
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def plot_class_distribution(stats_path: Path, output_path: Path = None):
    """绘制类别分布图"""
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    # 获取类别分布
    categories = ['mewp', 'person', 'harness', 'helmet', 'scaffolding', 'ladder']
    colors = ['#FF5733', '#33FF57', '#3357FF', '#F333FF', '#33FFF5', '#FFF533']
    
    # 合并所有划分的统计
    total_counts = {cat: 0 for cat in categories}
    for split in stats['splits']:
        for cat_id, count in split['class_distribution'].items():
            cat_name = split['categories'].get(str(cat_id), f"类别_{cat_id}")
            if cat_name in total_counts:
                total_counts[cat_name] += count
    
    # 绘制柱状图
    fig, ax = plt.subplots(figsize=(10, 6))
    bars = ax.bar(categories, [total_counts[cat] for cat in categories], color=colors)
    
    ax.set_xlabel('类别', fontsize=12)
    ax.set_ylabel('标注框数量', fontsize=12)
    ax.set_title('Work at Height Safety Dataset - 类别分布', fontsize=14)
    
    # 添加数值标签
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}',
                ha='center', va='bottom', fontsize=10)
    
    plt.xticks(rotation=15)
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"类别分布图已保存: {output_path}")
    else:
        plt.show()
    
    plt.close()


def plot_split_distribution(stats_path: Path, output_path: Path = None):
    """绘制数据集划分分布图"""
    with open(stats_path, 'r') as f:
        stats = json.load(f)
    
    splits = stats['splits']
    split_names = [s['split'] for s in splits]
    num_images = [s['num_images'] for s in splits]
    num_annotations = [s['num_annotations'] for s in splits]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # 图片数量
    colors = ['#3498db', '#2ecc71', '#e74c3c']
    ax1.pie(num_images, labels=split_names, autopct='%1.1f%%', colors=colors)
    ax1.set_title('图片数量分布')
    
    # 标注框数量
    x = np.arange(len(split_names))
    width = 0.35
    
    bars1 = ax2.bar(x - width/2, num_images, width, label='图片数', color=colors)
    bars2 = ax2.bar(x + width/2, num_annotations, width, label='标注框数', 
                    color=[c + '80' for c in colors])  # 半透明
    
    ax2.set_xlabel('数据集划分')
    ax2.set_ylabel('数量')
    ax2.set_title('图片与标注框数量对比')
    ax2.set_xticks(x)
    ax2.set_xticklabels(split_names)
    ax2.legend()
    
    # 添加数值标签
    for bars in [bars1, bars2]:
        for bar in bars:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height,
                    f'{int(height)}',
                    ha='center', va='bottom', fontsize=8)
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"数据集划分图已保存: {output_path}")
    else:
        plt.show()
    
    plt.close()


def visualize_samples(dataset_dir: Path, num_samples: int = 9, output_path: Path = None):
    """可视化数据集中的样本"""
    image_dir = dataset_dir / 'images' / 'train'
    label_dir = dataset_dir / 'labels' / 'train'
    
    # 获取图片列表
    image_files = list(image_dir.glob('*.jpg'))[:num_samples]
    
    # 类别映射
    class_names = {0: 'mewp', 1: 'person', 2: 'harness', 
                   3: 'helmet', 4: 'scaffolding', 5: 'ladder'}
    class_colors = {
        0: (255, 87, 51),    # mewp - 橙红
        1: (51, 255, 87),    # person - 绿色
        2: (51, 87, 255),    # harness - 蓝色
        3: (243, 51, 255),   # helmet - 紫色
        4: (51, 255, 245),   # scaffolding - 青色
        5: (255, 245, 51),   # ladder - 黄色
    }
    
    # 创建子图
    n_cols = 3
    n_rows = (len(image_files) + n_cols - 1) // n_cols
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(12, 4*n_rows))
    axes = axes.flatten() if n_rows > 1 else [axes] if n_cols == 1 else axes
    
    for idx, img_path in enumerate(image_files):
        ax = axes[idx]
        
        # 读取图片
        img = cv2.imread(str(img_path))
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        height, width = img.shape[:2]
        
        # 读取标注
        label_path = label_dir / f"{img_path.stem}.txt"
        if label_path.exists():
            with open(label_path, 'r') as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) == 5:
                        cls_id = int(parts[0])
                        cx, cy, w, h = map(float, parts[1:])
                        
                        # 转换为像素坐标
                        x1 = int((cx - w/2) * width)
                        y1 = int((cy - h/2) * height)
                        x2 = int((cx + w/2) * width)
                        y2 = int((cy + h/2) * height)
                        
                        # 绘制边界框
                        color = class_colors.get(cls_id, (128, 128, 128))
                        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
                        
                        # 添加标签
                        label = class_names.get(cls_id, f"class_{cls_id}")
                        (text_w, text_h), _ = cv2.getTextSize(
                            label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
                        )
                        cv2.rectangle(img, (x1, y1-text_h-8), (x1+text_w, y1), 
                                     color, -1)
                        cv2.putText(img, label, (x1, y1-4),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        ax.imshow(img)
        ax.set_title(img_path.name[:30], fontsize=8)
        ax.axis('off')
    
    # 隐藏多余的子图
    for idx in range(len(image_files), len(axes)):
        axes[idx].axis('off')
    
    plt.tight_layout()
    
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"样本可视化图已保存: {output_path}")
    else:
        plt.show()
    
    plt.close()


def main():
    """主函数"""
    dataset_dir = PROJECT_ROOT / 'data' / 'public_datasets' / 'work_at_height_safety'
    stats_path = dataset_dir / 'dataset_statistics.json'
    output_dir = PROJECT_ROOT / 'docs' / 'figures'
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print("正在生成数据集可视化...")
    
    # 绘制类别分布
    if stats_path.exists():
        plot_class_distribution(stats_path, output_dir / 'class_distribution.png')
        plot_split_distribution(stats_path, output_dir / 'split_distribution.png')
    else:
        print(f"统计文件不存在: {stats_path}")
    
    # 可视化样本
    if dataset_dir.exists():
        visualize_samples(dataset_dir, num_samples=9, 
                         output_path=output_dir / 'dataset_samples.png')
    else:
        print(f"数据集目录不存在: {dataset_dir}")
    
    print(f"\n可视化结果已保存到: {output_dir}")


if __name__ == '__main__':
    main()
