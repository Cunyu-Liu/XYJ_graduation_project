#!/usr/bin/env python3
"""
坐标调试工具 - 检查模型返回的bbox格式

使用方法:
    python debug_coordinates.py --image /path/to/image.jpg --config config.yaml
"""

import os
import sys
import json
import yaml
import argparse
from pathlib import Path
from PIL import Image

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


def test_coordinate_conversion():
    """测试各种坐标格式的转换"""
    print("=" * 60)
    print("坐标格式转换测试")
    print("=" * 60)
    
    test_cases = [
        # (描述, bbox, 图片尺寸, 期望格式)
        ("归一化坐标 (xyxy)", [0.1, 0.2, 0.5, 0.8], (1000, 800), "abs_xyxy"),
        ("归一化坐标 (xywh)", [0.1, 0.2, 0.4, 0.6], (1000, 800), "abs_xyxy"),
        ("绝对坐标 (xyxy)", [100, 200, 500, 800], (1000, 800), "xyxy"),
        ("COCO格式 (xywh)", [100, 200, 400, 600], (1000, 800), "xyxy"),
        ("YOLO格式 (cxcywh归一化)", [0.3, 0.5, 0.4, 0.6], (1000, 800), "abs_xyxy"),
    ]
    
    for desc, bbox, (w, h), expected in test_cases:
        print(f"\n{desc}:")
        print(f"  输入: {bbox}")
        print(f"  图片尺寸: {w}x{h}")
        print(f"  期望输出: {expected}")
        
        # 检测格式
        x1, y1, x2, y2 = bbox
        
        # 检查是否归一化
        is_normalized = all(0 <= v <= 1 for v in bbox)
        print(f"  是否归一化: {is_normalized}")
        
        # 检查可能是xywh格式（x2 < x1 或差值太小）
        width = abs(x2 - x1) if not is_normalized else abs(x2 - x1) * w
        height = abs(y2 - y1) if not is_normalized else abs(y2 - y1) * h
        print(f"  估算宽度: {width}, 高度: {height}")


def debug_api_response(image_path: str, config_path: str):
    """调试API响应，打印原始bbox"""
    print("\n" + "=" * 60)
    print("API响应调试")
    print("=" * 60)
    
    # 加载配置
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    
    # 获取图片尺寸
    with Image.open(image_path) as img:
        img_width, img_height = img.size
    
    print(f"图片: {image_path}")
    print(f"图片尺寸: {img_width}x{img_height}")
    
    # 导入dashscope
    try:
        import dashscope
        api_key = os.environ.get('DASHSCOPE_API_KEY') or config['model'].get('api_key', '')
        dashscope.api_key = api_key
        
        # 构建提示词 - 明确要求返回绝对坐标
        classes_str = ", ".join([cls['name'] for cls in config['task']['classes']])
        prompt = f"""请分析图片并检测目标。

图片尺寸: 宽度={img_width}像素, 高度={img_height}像素
检测类别: {classes_str}

**重要**: 必须使用绝对像素坐标返回bbox，格式为 [x1, y1, x2, y2]
- x1,y1 是左上角坐标
- x2,y2 是右下角坐标  
- 坐标范围: x 在 [0, {img_width}], y 在 [0, {img_height}]
- 不要使用归一化坐标(0-1之间的小数)

请以JSON格式返回：
{{
  "annotations": [
    {{"category": "类别", "bbox": [x1, y1, x2, y2], "confidence": 0.95}}
  ]
}}"""
        
        print(f"\n提示词:\n{prompt}\n")
        
        # 读取图片
        import base64
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')
        
        # 调用API
        print("调用API...")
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
            model=config['model']['name'],
            messages=messages,
            enable_thinking=True
        )
        
        if response.status_code == 200:
            message = response.output.choices[0].message
            content = message.content
            
            # 获取思维链
            if hasattr(message, 'reasoning_content'):
                print(f"\n思维链长度: {len(message.reasoning_content) if message.reasoning_content else 0}")
            
            # 提取文本
            if isinstance(content, list):
                text_parts = [item.get('text', '') for item in content if isinstance(item, dict) and item.get('text')]
                result_text = '\n'.join(text_parts)
            else:
                result_text = content
            
            print(f"\nAPI原始返回:\n{result_text[:2000]}...")
            
            # 解析JSON
            try:
                # 提取JSON
                start = result_text.find('{')
                end = result_text.rfind('}')
                if start != -1 and end != -1:
                    data = json.loads(result_text[start:end+1])
                    annotations = data.get('annotations', [])
                    
                    print(f"\n解析到 {len(annotations)} 个标注:")
                    for i, ann in enumerate(annotations):
                        bbox = ann.get('bbox', [0,0,0,0])
                        category = ann.get('category', 'unknown')
                        conf = ann.get('confidence', 0)
                        
                        print(f"\n  [{i+1}] {category} (conf={conf:.2f})")
                        print(f"      原始bbox: {bbox}")
                        
                        # 分析坐标
                        if len(bbox) == 4:
                            x1, y1, x2, y2 = bbox
                            is_norm = all(0 <= v <= 1 for v in bbox)
                            w = abs(x2 - x1) if not is_norm else abs(x2 - x1) * img_width
                            h = abs(y2 - y1) if not is_norm else abs(y2 - y1) * img_height
                            
                            print(f"      坐标分析:")
                            print(f"        - 是否归一化: {is_norm}")
                            print(f"        - 估算宽度: {w:.1f}, 高度: {h:.1f}")
                            print(f"        - 建议: ", end="")
                            
                            if is_norm:
                                abs_bbox = [x1*img_width, y1*img_height, x2*img_width, y2*img_height]
                                print(f"归一化坐标，应转换为: {abs_bbox}")
                            else:
                                print(f"绝对坐标，直接使用")
                else:
                    print("未找到JSON内容")
            except Exception as e:
                print(f"解析失败: {e}")
        else:
            print(f"API调用失败: {response.message}")
            
    except ImportError:
        print("请先安装dashscope: pip install dashscope")
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


def visualize_bbox(image_path: str, bbox: list, output_path: str):
    """在图片上绘制单个bbox用于测试"""
    import cv2
    import numpy as np
    
    img = cv2.imread(image_path)
    if img is None:
        print(f"无法加载图片: {image_path}")
        return
    
    h, w = img.shape[:2]
    print(f"图片尺寸: {w}x{h}")
    print(f"绘制bbox: {bbox}")
    
    x1, y1, x2, y2 = map(int, bbox)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    cv2.putText(img, f"bbox: {bbox}", (x1, y1-10), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
    
    cv2.imwrite(output_path, img)
    print(f"结果保存到: {output_path}")


def main():
    parser = argparse.ArgumentParser(description='坐标调试工具')
    parser.add_argument('--test', action='store_true', help='运行坐标格式测试')
    parser.add_argument('--image', type=str, help='测试图片路径')
    parser.add_argument('--config', type=str, default='scripts/auto_labeling/config.yaml', 
                       help='配置文件路径')
    parser.add_argument('--draw', nargs=5, metavar=('IMAGE', 'X1', 'Y1', 'X2', 'Y2'),
                       help='在图片上绘制bbox: --draw image.jpg 100 200 300 400')
    
    args = parser.parse_args()
    
    if args.test:
        test_coordinate_conversion()
    
    if args.image and args.config:
        debug_api_response(args.image, args.config)
    
    if args.draw:
        image_path, x1, y1, x2, y2 = args.draw
        visualize_bbox(image_path, [int(x1), int(y1), int(x2), int(y2)], 
                      f"debug_{Path(image_path).name}")


if __name__ == '__main__':
    main()
