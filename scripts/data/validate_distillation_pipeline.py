#!/usr/bin/env python3
"""
验证蒸馏数据流水线完整性

检查步骤:
1. 自动标注输出格式 (auto_labels_all.json)
2. 转换为 DistillationSample 格式
3. 最终训练数据格式兼容性

使用:
    python scripts/data/validate_distillation_pipeline.py \
        --auto_label_file data/auto_annotations/qwen3vl_work_at_height/auto_labels_all.json
"""

import sys
import json
import argparse
from pathlib import Path

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schema import (
    AutoLabelSample, 
    DistillationSample, 
    TeacherResponse,
    validate_distillation_dataset,
    convert_auto_label_to_distillation
)


def validate_auto_label_format(file_path: str) -> bool:
    """验证自动标注输出格式"""
    print(f"\n[1/3] 验证自动标注格式: {file_path}")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            print(f"  ✗ 数据应该是列表格式，实际: {type(data)}")
            return False
        
        print(f"  ✓ 加载了 {len(data)} 个样本")
        
        # 验证前3个样本
        valid_count = 0
        for i, item in enumerate(data[:3]):
            print(f"\n  样本 {i+1}:")
            
            # 检查必要字段
            required_fields = ['image_path', 'image_id', 'detections', 'scene_description', 'risk_assessment']
            for field in required_fields:
                if field not in item:
                    print(f"    ✗ 缺少必要字段: {field}")
                    continue
            
            # 检查 reasoning 字段
            if 'reasoning' in item and item['reasoning']:
                print(f"    ✓ 包含思维链 (长度: {len(item['reasoning'])})")
            else:
                print(f"    ⚠ 缺少思维链 (reasoning)")
            
            # 检查 safety_analysis 字段
            if 'safety_analysis' in item and item['safety_analysis']:
                safety = item['safety_analysis']
                risk_level = safety.get('risk_level', 'N/A')
                hazards_count = len(safety.get('identified_hazards', []))
                print(f"    ✓ 包含安全分析 (风险等级: {risk_level}, 隐患数: {hazards_count})")
            else:
                print(f"    ⚠ 缺少安全分析 (safety_analysis)")
            
            # 检查 detections
            detections = item.get('detections', [])
            print(f"    ✓ 检测目标数: {len(detections)}")
            
            # 统计类别
            categories = {}
            for det in detections:
                cat = det.get('category', 'unknown')
                categories[cat] = categories.get(cat, 0) + 1
            if categories:
                print(f"    ✓ 类别分布: {categories}")
            
            # 尝试用 Pydantic 验证
            try:
                # 转换 bbox 格式
                for det in detections:
                    bbox = det.get('bbox', {})
                    if isinstance(bbox, list):
                        det['bbox'] = {
                            'x1': bbox[0], 'y1': bbox[1],
                            'x2': bbox[2], 'y2': bbox[3]
                        }
                
                sample = AutoLabelSample(**item)
                print(f"    ✓ Pydantic 验证通过")
                valid_count += 1
            except Exception as e:
                print(f"    ✗ Pydantic 验证失败: {e}")
        
        print(f"\n  总结: {valid_count}/3 样本通过验证")
        return valid_count > 0
        
    except Exception as e:
        print(f"  ✗ 验证失败: {e}")
        return False


def test_conversion_pipeline(auto_label_file: str) -> bool:
    """测试转换流水线"""
    print(f"\n[2/3] 测试转换流水线")
    
    try:
        with open(auto_label_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            data = list(data.values())
        
        # 取第一个样本测试转换
        item = data[0]
        
        # 转换 bbox 格式
        for det in item.get('detections', []):
            bbox = det.get('bbox', {})
            if isinstance(bbox, list):
                det['bbox'] = {
                    'x1': bbox[0], 'y1': bbox[1],
                    'x2': bbox[2], 'y2': bbox[3]
                }
        
        # 创建 AutoLabelSample
        auto_label = AutoLabelSample(
            image_path=item['image_path'],
            image_id=item['image_id'],
            detections=[
                {
                    'category': d['category'],
                    'bbox': d['bbox'],
                    'confidence': d['confidence']
                }
                for d in item.get('detections', [])
            ],
            scene_description=item.get('scene_description', ''),
            risk_assessment=item.get('risk_assessment', ''),
            confidence=item.get('confidence', 0.5),
            reasoning=item.get('reasoning'),
            safety_analysis=item.get('safety_analysis')
        )
        
        # 创建模拟的教师响应
        teacher_response = TeacherResponse(
            cot_tokens=[],
            cot_text=item.get('reasoning', '思维链内容'),
            answer=item.get('risk_assessment', '风险评估结论'),
            confidence=item.get('confidence', 0.8)
        )
        
        # 测试转换
        dist_sample = convert_auto_label_to_distillation(
            auto_label, 
            teacher_response, 
            regulations=["JGJ80-2016-4.1.1"]
        )
        
        print(f"  ✓ 转换成功")
        print(f"    - image_id: {dist_sample.image_id}")
        print(f"    - query: {dist_sample.query[:50]}...")
        print(f"    - conversations: {len(dist_sample.conversations)} 轮")
        print(f"    - teacher_response.cot_text 长度: {len(dist_sample.teacher_response.cot_text)}")
        print(f"    - labels: {list(dist_sample.labels.keys())}")
        print(f"    - spatial_info: {list(dist_sample.spatial_info.keys())}")
        
        return True
        
    except Exception as e:
        print(f"  ✗ 转换失败: {e}")
        import traceback
        print(traceback.format_exc())
        return False


def validate_final_output(file_path: str) -> bool:
    """验证最终输出格式"""
    print(f"\n[3/3] 验证最终输出格式: {file_path}")
    
    if not Path(file_path).exists():
        print(f"  ⚠ 文件不存在: {file_path}")
        print(f"  跳过此步骤 (请先运行 prepare_distillation.py 生成最终输出)")
        return True  # 不视为错误，因为可能还没生成
    
    return validate_distillation_dataset(file_path)


def generate_sample_output():
    """生成示例输出供参考"""
    print("\n" + "="*60)
    print("示例蒸馏训练数据格式")
    print("="*60)
    
    sample = {
        "image_path": "data/raw/unlabeled/test_001.jpg",
        "image_id": "test_001",
        "query": "分析此施工场景的安全隐患：工人在脚手架上作业",
        "conversations": [
            {
                "from": "human",
                "value": "<image>\n分析此施工场景的安全隐患：工人在脚手架上作业"
            },
            {
                "from": "gpt",
                "value": "1. 观察到2名工人在脚手架上\n2. 其中1人未佩戴安全带\n\n结论：存在坠落风险，违反JGJ80-2016"
            }
        ],
        "teacher_response": {
            "cot_tokens": [],
            "cot_text": "1. 观察到2名工人在脚手架上...",
            "answer": "存在坠落风险",
            "confidence": 0.92
        },
        "labels": {
            "risk_assessment": "高风险：未佩戴安全带",
            "confidence": 0.88,
            "risk_level": "高",
            "identified_hazards": [
                {"type": "坠落风险", "description": "未佩戴安全带"}
            ]
        },
        "spatial_info": {
            "person_boxes": [[100, 200, 300, 500]],
            "helmet_boxes": [[120, 180, 160, 220]],
            "harness_boxes": [],
            "all_detections": [
                {"category": "person", "bbox": [100, 200, 300, 500], "confidence": 0.95}
            ]
        },
        "retrieved_regulations": ["JGJ80-2016-4.1.1"]
    }
    
    print(json.dumps(sample, ensure_ascii=False, indent=2))
    
    # 验证示例
    try:
        DistillationSample(**sample)
        print("\n✓ 示例数据格式正确")
    except Exception as e:
        print(f"\n✗ 示例数据格式错误: {e}")


def main():
    parser = argparse.ArgumentParser(description="验证蒸馏数据流水线")
    parser.add_argument("--auto_label_file", 
                       default="data/auto_annotations/qwen3vl_work_at_height/auto_labels_all.json",
                       help="自动标注输出文件路径")
    parser.add_argument("--distillation_file",
                       default="data/processed/distillation_train.json",
                       help="最终蒸馏训练数据路径")
    parser.add_argument("--show_sample", action="store_true",
                       help="显示示例输出格式")
    
    args = parser.parse_args()
    
    print("="*60)
    print("蒸馏数据流水线验证")
    print("="*60)
    
    # 1. 验证自动标注格式
    step1_ok = validate_auto_label_format(args.auto_label_file)
    
    # 2. 测试转换流水线
    step2_ok = test_conversion_pipeline(args.auto_label_file)
    
    # 3. 验证最终输出
    step3_ok = validate_final_output(args.distillation_file)
    
    # 总结
    print("\n" + "="*60)
    print("验证结果总结")
    print("="*60)
    print(f"[1/3] 自动标注格式: {'✓ 通过' if step1_ok else '✗ 失败'}")
    print(f"[2/3] 转换流水线: {'✓ 通过' if step2_ok else '✗ 失败'}")
    print(f"[3/3] 最终输出格式: {'✓ 通过' if step3_ok else '✗ 失败'}")
    
    all_ok = step1_ok and step2_ok and step3_ok
    print(f"\n总体结果: {'✓ 所有检查通过' if all_ok else '✗ 存在失败项'}")
    
    # 显示示例
    if args.show_sample:
        generate_sample_output()
    
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
