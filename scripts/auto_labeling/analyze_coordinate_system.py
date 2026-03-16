#!/usr/bin/env python3
"""
分析坐标系统 - 通过手动标注来确定正确的坐标映射
"""

import cv2
import numpy as np
from pathlib import Path


class CoordinateAnalyzer:
    def __init__(self, image_path: str):
        self.img = cv2.imread(image_path)
        if self.img is None:
            raise ValueError(f"无法加载图片: {image_path}")
        
        self.h, self.w = self.img.shape[:2]
        self.points = []
        self.clone = self.img.copy()
        
    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.points.append((x, y))
            # 绘制点
            cv2.circle(self.img, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(self.img, f"{len(self.points)}:({x},{y})", (x+10, y),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
            cv2.imshow("Click bbox corners (top-left then bottom-right)", self.img)
            
            if len(self.points) == 2:
                # 绘制矩形
                x1, y1 = self.points[0]
                x2, y2 = self.points[1]
                cv2.rectangle(self.img, (x1, y1), (x2, y2), (255, 0, 0), 2)
                cv2.imshow("Click bbox corners (top-left then bottom-right)", self.img)
                
                print(f"\n手动标注 bbox: [{x1}, {y1}, {x2}, {y2}]")
                
                # 计算到模型坐标的映射
                self.analyze_mapping(x1, y1, x2, y2)
                
                self.points = []  # 重置
    
    def analyze_mapping(self, x1, y1, x2, y2):
        """分析如何映射模型坐标到手动标注的坐标"""
        
        # 模型返回的坐标
        model_bbox = [448, 145, 670, 584]  # person1
        
        manual_bbox = [x1, y1, x2, y2]
        
        print(f"\n{'='*60}")
        print("坐标映射分析")
        print(f"{'='*60}")
        print(f"模型坐标: {model_bbox}")
        print(f"手动坐标: {manual_bbox}")
        
        # 计算需要的缩放比例
        scales = [
            manual_bbox[0] / model_bbox[0],
            manual_bbox[1] / model_bbox[1],
            manual_bbox[2] / model_bbox[2],
            manual_bbox[3] / model_bbox[3],
        ]
        
        print(f"\n逐坐标缩放比例:")
        print(f"  x1: {scales[0]:.4f}")
        print(f"  y1: {scales[1]:.4f}")
        print(f"  x2: {scales[2]:.4f}")
        print(f"  y2: {scales[3]:.4f}")
        
        avg_scale = np.mean(scales)
        print(f"\n平均缩放比例: {avg_scale:.4f}")
        
        # 反推模型处理尺寸
        model_size = self.w / avg_scale
        print(f"反推模型处理尺寸: {model_size:.1f}")
        
        # 测试标准尺寸
        standard_sizes = [448, 512, 672, 768, 896, 1024]
        print(f"\n标准尺寸测试:")
        for size in standard_sizes:
            scale = self.w / size
            mapped = [v * scale for v in model_bbox]
            error = np.mean([abs(mapped[i] - manual_bbox[i]) for i in range(4)])
            status = "✓" if error < 50 else "✗"
            print(f"  {status} {size}: scale={scale:.4f}, error={error:.1f}, mapped={[round(v,1) for v in mapped]}")
    
    def run(self):
        cv2.namedWindow("Click bbox corners (top-left then bottom-right)")
        cv2.setMouseCallback("Click bbox corners (top-left then bottom-right)", self.mouse_callback)
        cv2.imshow("Click bbox corners (top-left then bottom-right)", self.img)
        
        print(f"\n图片尺寸: {self.w}x{self.h}")
        print("操作说明:")
        print("1. 在图片上点击 bbox 的左上角")
        print("2. 点击 bbox 的右下角")
        print("3. 查看控制台输出的坐标分析")
        print("4. 按 'q' 退出, 'r' 重置")
        
        while True:
            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('r'):
                self.img = self.clone.copy()
                self.points = []
                cv2.imshow("Click bbox corners (top-left then bottom-right)", self.img)
        
        cv2.destroyAllWindows()


def compare_all_mappings(image_path: str):
    """对比所有映射方案，生成一张大图"""
    
    img = cv2.imread(image_path)
    h, w = img.shape[:2]
    
    # 模型坐标
    model_bbox = [448, 145, 670, 584]
    
    # 测试的尺寸
    sizes = [672, 768, 896, 1024]
    
    results = []
    
    for size in sizes:
        img_copy = img.copy()
        scale = w / size
        mapped = [v * scale for v in model_bbox]
        x1, y1, x2, y2 = [int(v) for v in mapped]
        
        # 绘制
        cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img_copy, f"Size {size}", (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img_copy, f"bbox: {[round(v,1) for v in mapped]}", (10, 60),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        
        results.append(img_copy)
    
    # 拼接成2x2网格
    row1 = np.hstack([results[0], results[1]])
    row2 = np.hstack([results[2], results[3]])
    grid = np.vstack([row1, row2])
    
    output_path = "all_mappings_comparison.jpg"
    cv2.imwrite(output_path, grid)
    print(f"对比图已保存: {output_path}")
    print("请查看哪张图的绿框位置最准确")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='分析坐标系统')
    parser.add_argument('--image', required=True, help='图片路径')
    parser.add_argument('--interactive', action='store_true', help='交互式模式')
    args = parser.parse_args()
    
    if args.interactive:
        analyzer = CoordinateAnalyzer(args.image)
        analyzer.run()
    else:
        compare_all_mappings(args.image)
