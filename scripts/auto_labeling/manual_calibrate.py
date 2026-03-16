#!/usr/bin/env python3
"""
手动校准工具 - 在图上点击来确定正确的bbox，然后反推模型尺寸
"""

import cv2
import numpy as np
from pathlib import Path


def manual_calibrate(image_path: str, model_bbox_str: str):
    """
    手动校准 - 在图上点击正确的bbox位置，然后计算正确的映射
    
    Args:
        image_path: 图片路径
        model_bbox_str: 模型返回的bbox，格式 "x1,y1,x2,y2"
    """
    
    # 解析模型bbox
    model_bbox = [float(x) for x in model_bbox_str.split(',')]
    print(f"\n模型返回的bbox: {model_bbox}")
    
    # 加载图片
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法加载图片: {image_path}")
        return
    
    h, w = img.shape[:2]
    print(f"图片尺寸: {w}x{h}")
    
    # 存储点击的点
    points = []
    
    def mouse_callback(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            points.append((x, y))
            print(f"点击点 {len(points)}: ({x}, {y})")
            
            # 绘制点
            cv2.circle(img, (x, y), 5, (0, 0, 255), -1)
            cv2.putText(img, f"{len(points)}", (x+10, y), 
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            if len(points) == 2:
                # 绘制矩形
                x1, y1 = points[0]
                x2, y2 = points[1]
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
                
                # 计算映射
                calculate_mapping(model_bbox, points[0], points[1], w, h)
                
                points.clear()  # 重置
            
            cv2.imshow("Click top-left then bottom-right", img)
    
    cv2.namedWindow("Click top-left then bottom-right")
    cv2.setMouseCallback("Click top-left then bottom-right", mouse_callback)
    
    # 先显示模型bbox的位置（用红色）
    print("\n红色框 = 模型bbox直接绘制（不使用）")
    print("绿色框 = 你点击的正确位置")
    print("\n操作：在图片上点击正确的bbox左上角，然后点击右下角")
    print("按 'q' 退出, 'r' 重置\n")
    
    # 显示图片
    cv2.imshow("Click top-left then bottom-right", img)
    
    while True:
        key = cv2.waitKey(1) & 0xFF
        if key == ord('q'):
            break
        elif key == ord('r'):
            img = cv2.imread(image_path)
            points.clear()
            cv2.imshow("Click top-left then bottom-right", img)
    
    cv2.destroyAllWindows()


def calculate_mapping(model_bbox, manual_p1, manual_p2, img_w, img_h):
    """计算从模型bbox到手动标注的映射"""
    
    mx1, my1, mx2, my2 = model_bbox
    hx1, hy1 = manual_p1
    hx2, hy2 = manual_p2
    
    print(f"\n{'='*60}")
    print("映射分析")
    print(f"{'='*60}")
    
    # 计算各方向的缩放比例
    scale_x1 = hx1 / mx1 if mx1 != 0 else 0
    scale_y1 = hy1 / my1 if my1 != 0 else 0
    scale_x2 = hx2 / mx2 if mx2 != 0 else 0
    scale_y2 = hy2 / my2 if my2 != 0 else 0
    
    print(f"\n逐点缩放比例:")
    print(f"  x1: {hx1}/{mx1} = {scale_x1:.4f}")
    print(f"  y1: {hy1}/{my1} = {scale_y1:.4f}")
    print(f"  x2: {hx2}/{mx2} = {scale_x2:.4f}")
    print(f"  y2: {hy2}/{my2} = {scale_y2:.4f}")
    
    # 平均缩放比例
    avg_scale = np.mean([scale_x1, scale_y1, scale_x2, scale_y2])
    print(f"\n平均缩放比例: {avg_scale:.4f}")
    
    # 反推模型处理尺寸
    model_size = img_w / avg_scale
    print(f"反推模型处理尺寸: {model_size:.1f}")
    
    # 测试标准尺寸
    standard_sizes = [448, 512, 672, 768, 896, 1024, 1280, 1344]
    print(f"\n标准尺寸测试:")
    for size in standard_sizes:
        scale = img_w / size
        mapped = [v * scale for v in model_bbox]
        error = np.mean([abs(mapped[i] - [hx1, hy1, hx2, hy2][i]) for i in range(4)])
        match = "✓ MATCH" if error < 10 else ""
        print(f"  {size:4d}: scale={scale:.4f}, error={error:6.1f} {match}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='手动校准坐标')
    parser.add_argument('--image', required=True, help='图片路径')
    parser.add_argument('--model-bbox', default='448,145,670,584', 
                       help='模型返回的bbox，格式 "x1,y1,x2,y2"')
    args = parser.parse_args()
    
    manual_calibrate(args.image, args.model_bbox)
