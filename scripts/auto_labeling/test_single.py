#!/usr/bin/env python3
"""
单图测试 - 精确定位坐标问题
"""

import os
import sys
import json
import base64
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import dashscope
from PIL import Image


def test_single_image(image_path: str, api_key: str = None):
    """测试单张图片，打印完整API响应"""
    
    if api_key is None:
        api_key = os.environ.get('DASHSCOPE_API_KEY')
    
    dashscope.api_key = api_key
    
    # 获取图片尺寸
    with Image.open(image_path) as img:
        img_width, img_height = img.size
    
    print(f"\n{'='*60}")
    print(f"图片: {image_path}")
    print(f"图片尺寸: {img_width} x {img_height}")
    print(f"{'='*60}\n")
    
    # 读取图片
    with open(image_path, 'rb') as f:
        image_base64 = base64.b64encode(f.read()).decode('utf-8')
    
    # 构建提示词 - 明确要求绝对坐标
    prompt = f"""请在图片中检测高处作业安全相关目标（如person、harness、helmet等）。

重要：请使用绝对像素坐标返回边界框，格式为[x1, y1, x2, y2]。
图片尺寸是 {img_width} x {img_height} 像素。
坐标必须是0到{img_width}（x）和0到{img_height}（y）之间的整数。

请以JSON格式返回：
{{
  "annotations": [
    {{"category": "类别名", "bbox": [x1, y1, x2, y2], "confidence": 0.95}}
  ]
}}"""
    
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
        messages=messages,
        enable_thinking=True
    )
    
    if response.status_code == 200:
        message = response.output.choices[0].message
        content = message.content
        
        # 打印思维链
        if hasattr(message, 'reasoning_content') and message.reasoning_content:
            print("="*60)
            print("思维链:")
            print("="*60)
            print(message.reasoning_content[:1000])
            print("...\n")
        
        # 提取结果
        if isinstance(content, list):
            text_parts = [item.get('text', '') for item in content if isinstance(item, dict) and item.get('text')]
            result_text = '\n'.join(text_parts)
        else:
            result_text = content
        
        print("="*60)
        print("API返回的JSON:")
        print("="*60)
        print(result_text)
        print()
        
        # 解析bbox
        try:
            start = result_text.find('{')
            end = result_text.rfind('}')
            if start != -1 and end != -1:
                data = json.loads(result_text[start:end+1])
                annotations = data.get('annotations', [])
                
                print("="*60)
                print("坐标分析:")
                print("="*60)
                
                import cv2
                img = cv2.imread(image_path)
                
                for i, ann in enumerate(annotations):
                    bbox = ann.get('bbox', [0,0,0,0])
                    cat = ann.get('category', 'unknown')
                    
                    print(f"\n[{i+1}] {cat}")
                    print(f"    原始bbox: {bbox}")
                    
                    if len(bbox) == 4:
                        x1, y1, x2, y2 = bbox
                        
                        # 检查格式
                        is_norm = all(0 <= v <= 1 for v in bbox)
                        print(f"    是否归一化(0-1): {is_norm}")
                        
                        if is_norm:
                            # 转换为绝对坐标
                            abs_bbox = [
                                int(x1 * img_width),
                                int(y1 * img_height),
                                int(x2 * img_width),
                                int(y2 * img_height)
                            ]
                            print(f"    转换为绝对: {abs_bbox}")
                            draw_bbox = abs_bbox
                        else:
                            draw_bbox = [int(v) for v in bbox]
                        
                        # 在图上绘制
                        x1_d, y1_d, x2_d, y2_d = draw_bbox
                        cv2.rectangle(img, (x1_d, y1_d), (x2_d, y2_d), (0, 255, 0), 2)
                        cv2.putText(img, f"{cat}: {draw_bbox}", (x1_d, y1_d-10),
                                   cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
                        
                        print(f"    绘制坐标: {draw_bbox}")
                
                # 保存结果
                output_path = f"test_result_{Path(image_path).name}"
                cv2.imwrite(output_path, img)
                print(f"\n结果图保存到: {output_path}")
                
        except Exception as e:
            print(f"解析错误: {e}")
    else:
        print(f"API错误: {response.message}")


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True, help='图片路径')
    parser.add_argument('--api_key', help='API Key（或设置DASHSCOPE_API_KEY）')
    args = parser.parse_args()
    
    test_single_image(args.image, args.api_key)
