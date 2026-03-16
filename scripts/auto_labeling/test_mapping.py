#!/usr/bin/env python3
"""
快速测试不同的坐标映射尺寸

用法:
    python test_mapping.py --image xxx.jpg --model-size 896
    python test_mapping.py --image xxx.jpg --model-size 672
    python test_mapping.py --image xxx.jpg --model-size 1024
"""

import os
import sys
import json
import base64
import argparse
from pathlib import Path

import dashscope
from PIL import Image
import cv2


def test_with_size(image_path: str, model_size: int, api_key: str = None):
    """使用指定尺寸测试坐标映射"""
    
    if api_key is None:
        api_key = os.environ.get('DASHSCOPE_API_KEY')
    
    dashscope.api_key = api_key
    
    # 获取原始尺寸
    with Image.open(image_path) as img:
        orig_width, orig_height = img.size
    
    print(f"\n原图尺寸: {orig_width}x{orig_height}")
    print(f"假设模型处理尺寸: {model_size}x{model_size}")
    print(f"缩放比例: {orig_width/model_size:.4f}\n")
    
    # 读取图片
    with open(image_path, 'rb') as f:
        image_base64 = base64.b64encode(f.read()).decode('utf-8')
    
    prompt = """检测图片中的person，返回bbox [x1, y1, x2, y2]。请以JSON格式返回：
{"annotations": [{"category": "person", "bbox": [x1, y1, x2, y2], "confidence": 0.9}]}"""
    
    messages = [
        {
            "role": "user",
            "content": [
                {"image": f"data:image/jpeg;base64,{image_base64}"},
                {"text": prompt}
            ]
        }
    ]
    
    response = dashscope.MultiModalConversation.call(
        model="qwen3-vl-235b-a22b-thinking",
        messages=messages
    )
    
    if response.status_code != 200:
        print(f"API错误: {response.message}")
        return
    
    # 解析
    message = response.output.choices[0].message
    content = message.content
    
    if isinstance(content, list):
        text_parts = [item.get('text', '') for item in content if isinstance(item, dict) and item.get('text')]
        result_text = '\n'.join(text_parts)
    else:
        result_text = content
    
    # 提取bbox
    try:
        # 尝试提取JSON
        result_clean = result_text.strip()
        
        # 如果有多个JSON，找第一个完整的
        start = result_clean.find('{')
        end = result_clean.rfind('}')
        
        if start == -1 or end == -1 or end <= start:
            print(f"未找到有效JSON，原始返回:\n{result_text[:500]}")
            return
        
        # 尝试解析
        try:
            data = json.loads(result_clean[start:end+1])
        except json.JSONDecodeError:
            # 尝试找第一个合法JSON对象
            depth = 0
            json_start = -1
            for i, c in enumerate(result_clean):
                if c == '{':
                    if depth == 0:
                        json_start = i
                    depth += 1
                elif c == '}':
                    depth -= 1
                    if depth == 0 and json_start != -1:
                        try:
                            data = json.loads(result_clean[json_start:i+1])
                            break
                        except:
                            continue
        
        annotations = data.get('annotations', [])
        
        if not annotations:
            print("未检测到目标")
            return
        
        # 加载原图
        img = cv2.imread(image_path)
        
        for i, ann in enumerate(annotations[:2]):
            bbox = ann.get('bbox', [0,0,0,0])
            
            print(f"\n标注 {i+1}:")
            print(f"  模型原始bbox: {bbox}")
            
            # 映射
            scale = orig_width / model_size
            mapped = [v * scale for v in bbox]
            print(f"  映射后bbox: {[round(v,1) for v in mapped]}")
            
            # 绘制
            img_copy = img.copy()
            x1, y1, x2, y2 = [int(v) for v in mapped]
            cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(img_copy, f"Size {model_size}", (10, 30),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            output_path = f"test_size_{model_size}_{i+1}_{Path(image_path).name}"
            cv2.imwrite(output_path, img_copy)
            print(f"  结果保存: {output_path}")
            
    except Exception as e:
        print(f"解析错误: {e}")
        print(f"原始返回:\n{result_text[:1000]}")


def test_multiple_sizes(image_path: str, api_key: str = None):
    """测试多个可能的尺寸"""
    
    sizes = [448, 512, 672, 768, 896, 1024]
    
    print(f"\n测试多个模型处理尺寸...")
    print(f"图片: {image_path}\n")
    
    for size in sizes:
        print(f"\n{'='*60}")
        print(f"测试尺寸: {size}")
        print(f"{'='*60}")
        test_with_size(image_path, size, api_key)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='测试坐标映射尺寸')
    parser.add_argument('--image', required=True, help='图片路径')
    parser.add_argument('--model-size', type=int, help='模型处理尺寸(如896)')
    parser.add_argument('--test-all', action='store_true', help='测试所有标准尺寸')
    parser.add_argument('--api-key', help='API Key')
    
    args = parser.parse_args()
    
    if args.test_all:
        test_multiple_sizes(args.image, args.api_key)
    elif args.model_size:
        test_with_size(args.image, args.model_size, args.api_key)
    else:
        # 默认测试896
        test_with_size(args.image, 896, args.api_key)
