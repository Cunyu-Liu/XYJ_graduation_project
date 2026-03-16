#!/usr/bin/env python3
"""
测试坐标映射 - 找出模型使用的实际尺寸
"""

import os
import sys
import json
import base64
from pathlib import Path

import dashscope
from PIL import Image
import cv2
import numpy as np


def test_coordinate_mapping(image_path: str, api_key: str = None):
    """测试不同的坐标映射方案"""
    
    if api_key is None:
        api_key = os.environ.get('DASHSCOPE_API_KEY')
    
    dashscope.api_key = api_key
    
    # 获取原始图片尺寸
    with Image.open(image_path) as img:
        orig_width, orig_height = img.size
    
    print(f"\n{'='*60}")
    print(f"原始图片尺寸: {orig_width} x {orig_height}")
    print(f"{'='*60}\n")
    
    # 读取图片
    with open(image_path, 'rb') as f:
        image_base64 = base64.b64encode(f.read()).decode('utf-8')
    
    # 简单提示词
    prompt = """检测图片中的person，用绝对坐标返回bbox [x1, y1, x2, y2]。只返回JSON格式。"""
    
    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"data:image/jpeg;base64,{image_base64}"},
                {"text": prompt}
            ]
        }
    ]
    
    print("调用API...\n")
    response = dashscope.MultiModalConversation.call(
        model="qwen3-vl-235b-a22b-thinking",
        messages=messages
    )
    
    if response.status_code == 200:
        message = response.output.choices[0].message
        content = message.content
        
        if isinstance(content, list):
            text_parts = [item.get('text', '') for item in content if isinstance(item, dict) and item.get('text')]
            result_text = '\n'.join(text_parts)
        else:
            result_text = content
        
        print("API返回:")
        print(result_text)
        print()
        
        # 解析bbox
        try:
            start = result_text.find('{')
            end = result_text.rfind('}')
            if start != -1 and end != -1:
                data = json.loads(result_text[start:end+1])
                annotations = data.get('annotations', [])
                
                if annotations:
                    bbox = annotations[0].get('bbox', [0,0,0,0])
                    print(f"原始bbox: {bbox}")
                    
                    # 计算最大坐标
                    max_coord = max(bbox)
                    print(f"最大坐标值: {max_coord}")
                    
                    # 尝试不同的标准尺寸映射
                    standard_sizes = [448, 512, 672, 768, 896, 1024, 1344, 1536]
                    
                    print(f"\n{'='*60}")
                    print("测试不同尺寸映射:")
                    print(f"{'='*60}")
                    
                    for model_size in standard_sizes:
                        scale = orig_width / model_size
                        mapped_bbox = [v * scale for v in bbox]
                        
                        # 检查映射后的坐标是否合理
                        x1, y1, x2, y2 = mapped_bbox
                        is_valid = (0 <= x1 < x2 <= orig_width and 
                                   0 <= y1 < y2 <= orig_height)
                        
                        status = "✓" if is_valid else "✗"
                        print(f"{status} model_size={model_size:4d}: "
                              f"scale={scale:.3f}, mapped={mapped_bbox}, "
                              f"valid={is_valid}")
                    
                    # 最优方案：假设模型保持了长宽比
                    print(f"\n{'='*60}")
                    print("推荐方案（保持长宽比）:")
                    print(f"{'='*60}")
                    
                    # 估算模型实际处理尺寸
                    # 假设模型使用的尺寸是 max_coord 向上取整到标准尺寸
                    estimated_model_size = None
                    for size in standard_sizes:
                        if size >= max_coord:
                            estimated_model_size = size
                            break
                    
                    if estimated_model_size:
                        scale = orig_width / estimated_model_size
                        mapped_bbox = [v * scale for v in bbox]
                        print(f"估计模型尺寸: {estimated_model_size}")
                        print(f"缩放比例: {scale:.4f}")
                        print(f"映射后bbox: {mapped_bbox}")
                        
                        # 生成对比图
                        img = cv2.imread(image_path)
                        
                        # 方案1：直接使用（错误）
                        img1 = img.copy()
                        x1, y1, x2, y2 = [int(v) for v in bbox]
                        cv2.rectangle(img1, (x1, y1), (x2, y2), (0, 0, 255), 2)
                        cv2.putText(img1, "Direct (Wrong)", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
                        
                        # 方案2：映射后（正确）
                        img2 = img.copy()
                        x1, y1, x2, y2 = [int(v) for v in mapped_bbox]
                        cv2.rectangle(img2, (x1, y1), (x2, y2), (0, 255, 0), 2)
                        cv2.putText(img2, "Scaled (Correct)", (10, 30),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                        
                        # 合并显示
                        comparison = np.hstack([img1, img2])
                        output_path = f"coordinate_comparison_{Path(image_path).name}"
                        cv2.imwrite(output_path, comparison)
                        print(f"\n对比图已保存: {output_path}")
                        print("左边红色=直接使用（错误），右边绿色=缩放后（正确）")
                        
        except Exception as e:
            print(f"解析错误: {e}")
            import traceback
            traceback.print_exc()
    else:
        print(f"API错误: {response.message}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True, help='图片路径')
    parser.add_argument('--api_key', help='API Key')
    args = parser.parse_args()
    
    test_coordinate_mapping(args.image, args.api_key)
