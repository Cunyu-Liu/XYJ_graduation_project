#!/usr/bin/env python3
"""
动态坐标映射测试 - 根据每张图片的实际情况推算模型处理尺寸
"""

import os
import sys
import json
import base64
from pathlib import Path

import dashscope
from PIL import Image
import cv2


def dynamic_mapping_test(image_path: str, api_key: str = None):
    """
    动态映射测试 - 根据最大坐标反推模型尺寸
    """
    if api_key is None:
        api_key = os.environ.get('DASHSCOPE_API_KEY')
    
    dashscope.api_key = api_key
    
    # 获取原图尺寸
    with Image.open(image_path) as img:
        orig_width, orig_height = img.size
    
    print(f"\n原图尺寸: {orig_width}x{orig_height}")
    
    # 读取图片
    with open(image_path, 'rb') as f:
        image_base64 = base64.b64encode(f.read()).decode('utf-8')
    
    # 提示词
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
    
    print("调用API...")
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
    
    print(f"\nAPI返回:\n{result_text}\n")
    
    # 解析bbox
    try:
        start = result_text.find('{')
        end = result_text.rfind('}')
        data = json.loads(result_text[start:end+1])
        annotations = data.get('annotations', [])
        
        if not annotations:
            print("未检测到目标")
            return
        
        img = cv2.imread(image_path)
        
        for i, ann in enumerate(annotations[:2]):
            bbox = ann.get('bbox', [0,0,0,0])
            category = ann.get('category', 'unknown')
            
            print(f"\n{'='*60}")
            print(f"标注 {i+1}: {category}")
            print(f"模型原始bbox: {bbox}")
            print(f"{'='*60}")
            
            # 计算最大坐标
            max_coord = max(bbox)
            print(f"最大坐标值: {max_coord}")
            
            # 推算可能的模型尺寸
            # 假设模型使用的标准尺寸，且坐标在有效范围内
            standard_sizes = [448, 512, 672, 768, 896, 1024, 1280, 1344, 1536]
            
            print(f"\n可能的模型尺寸:")
            candidates = []
            
            for size in standard_sizes:
                # 如果 max_coord 接近 size，说明可能是这个尺寸
                if max_coord <= size * 1.1:  # 允许10%误差
                    scale = orig_width / size
                    mapped = [v * scale for v in bbox]
                    
                    # 检查映射后的坐标是否合理
                    x1, y1, x2, y2 = mapped
                    valid = (0 <= x1 < x2 <= orig_width and 0 <= y1 < y2 <= orig_height)
                    
                    # 计算面积
                    area = (x2 - x1) * (y2 - y1)
                    
                    candidates.append({
                        'size': size,
                        'scale': scale,
                        'mapped': mapped,
                        'valid': valid,
                        'area': area
                    })
                    
                    status = "✓" if valid else "✗"
                    print(f"  {status} size={size:4d}: scale={scale:.4f}, "
                          f"mapped={[round(v,1) for v in mapped]}, area={area:.0f}")
            
            # 选择最佳候选（最大的有效尺寸）
            valid_candidates = [c for c in candidates if c['valid']]
            if valid_candidates:
                best = max(valid_candidates, key=lambda x: x['size'])
                print(f"\n推荐尺寸: {best['size']} (scale={best['scale']:.4f})")
                
                # 生成对比图
                img_copy = img.copy()
                x1, y1, x2, y2 = [int(v) for v in best['mapped']]
                cv2.rectangle(img_copy, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(img_copy, f"Dynamic-{best['size']}", (10, 30),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
                
                output_path = f"dynamic_test_{i+1}_{Path(image_path).name}"
                cv2.imwrite(output_path, img_copy)
                print(f"结果保存: {output_path}")
            else:
                print("\n未找到有效的映射方案")
                
    except Exception as e:
        print(f"错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description='动态坐标映射测试')
    parser.add_argument('--image', required=True, help='图片路径')
    parser.add_argument('--api-key', help='API Key')
    args = parser.parse_args()
    
    dynamic_mapping_test(args.image, args.api_key)
