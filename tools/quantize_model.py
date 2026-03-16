#!/usr/bin/env python3
"""
模型量化脚本 - AWQ/GPTQ量化

功能：
1. 将8B模型量化为Int4
2. 目标：显存<10GB，推理速度>2fps

使用：
    python tools/quantize_model.py \\
        --model_path models/student \\
        --output_path models/student-int4 \\
        --method awq
"""

import os
import sys
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


def quantize_awq(model_path: str, output_path: str, bits: int = 4):
    """
    AWQ量化
    
    AWQ (Activation-aware Weight Quantization) 保护重要权重，
    量化损失更小。
    """
    try:
        from awq import AutoAWQForCausalLM
        from transformers import AutoTokenizer
        
        logger.info(f"加载模型: {model_path}")
        model = AutoAWQForCausalLM.from_pretrained(
            model_path, 
            device_map="auto"
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        logger.info(f"开始AWQ量化 (bits={bits})")
        model.quantize(
            tokenizer=tokenizer,
            quant_config={
                "zero_point": True,
                "q_group_size": 128,
                "w_bit": bits,
                "version": "GEMM"
            }
        )
        
        logger.info(f"保存量化模型: {output_path}")
        model.save_quantized(output_path)
        tokenizer.save_pretrained(output_path)
        
        logger.info("✓ AWQ量化完成")
        return True
        
    except ImportError:
        logger.error("未安装autoawq: pip install autoawq")
        return False
    except Exception as e:
        logger.error(f"AWQ量化失败: {e}")
        return False


def quantize_gptq(model_path: str, output_path: str, bits: int = 4):
    """
    GPTQ量化
    
    GPTQ (General-purpose Post-Training Quantization)
    适合大批量量化，速度快。
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from auto_gptq import AutoGPTQForCausalLM, BaseQuantizeConfig
        
        logger.info(f"加载模型: {model_path}")
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        # 量化配置
        quantize_config = BaseQuantizeConfig(
            bits=bits,
            group_size=128,
            desc_act=False,
        )
        
        logger.info(f"开始GPTQ量化 (bits={bits})")
        model = AutoGPTQForCausalLM.from_pretrained(
            model_path,
            quantize_config,
            device_map="auto"
        )
        
        # 准备校准数据（这里简化处理）
        examples = [
            tokenizer("施工安全检测：发现人员未佩戴安全帽"),
            tokenizer("临边作业风险：距离边缘0.8米，无防护栏杆"),
        ]
        
        model.quantize(examples)
        
        logger.info(f"保存量化模型: {output_path}")
        model.save_quantized(output_path)
        tokenizer.save_pretrained(output_path)
        
        logger.info("✓ GPTQ量化完成")
        return True
        
    except ImportError:
        logger.error("未安装auto-gptq: pip install auto-gptq")
        return False
    except Exception as e:
        logger.error(f"GPTQ量化失败: {e}")
        return False


def quantize_bnb(model_path: str, output_path: str, bits: int = 4):
    """
    BitsAndBytes量化（最简单，无需校准）
    
    适合快速部署，但推理速度不如AWQ/GPTQ。
    """
    try:
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        
        logger.info(f"加载模型: {model_path}")
        
        # 配置量化
        if bits == 8:
            quantization_config = BitsAndBytesConfig(load_in_8bit=True)
        else:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype="float16",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        
        logger.info(f"开始BitsAndBytes量化 (bits={bits})")
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map="auto",
            trust_remote_code=True,
        )
        tokenizer = AutoTokenizer.from_pretrained(model_path)
        
        logger.info(f"保存量化模型: {output_path}")
        model.save_pretrained(output_path)
        tokenizer.save_pretrained(output_path)
        
        logger.info("✓ BitsAndBytes量化完成")
        return True
        
    except ImportError:
        logger.error("未安装bitsandbytes: pip install bitsandbytes")
        return False
    except Exception as e:
        logger.error(f"BitsAndBytes量化失败: {e}")
        return False


def estimate_model_size(model_path: str):
    """估算模型大小"""
    model_path = Path(model_path)
    
    if not model_path.exists():
        return 0
    
    total_size = 0
    for file in model_path.rglob("*"):
        if file.is_file():
            total_size += file.stat().st_size
    
    return total_size / (1024**3)  # GB


def main():
    parser = argparse.ArgumentParser(description="模型量化工具")
    parser.add_argument("--model_path", required=True, help="原始模型路径")
    parser.add_argument("--output_path", required=True, help="输出模型路径")
    parser.add_argument("--method", choices=["awq", "gptq", "bnb"], 
                       default="bnb", help="量化方法")
    parser.add_argument("--bits", type=int, choices=[4, 8], 
                       default=4, help="量化位数")
    parser.add_argument("--estimate-only", action="store_true", 
                       help="仅估算大小，不量化")
    
    args = parser.parse_args()
    
    print("="*60)
    print("模型量化工具")
    print("="*60)
    
    # 估算原始模型大小
    original_size = estimate_model_size(args.model_path)
    print(f"\n原始模型大小: {original_size:.2f} GB")
    
    if args.estimate_only:
        # 估算量化后大小
        if args.bits == 4:
            quantized_size = original_size * 0.25  # 约25%
        else:
            quantized_size = original_size * 0.5   # 约50%
        
        print(f"预估量化后大小: {quantized_size:.2f} GB ({args.bits}bit)")
        print(f"预估显存需求: {quantized_size * 1.2:.2f} GB (含激活)")
        return
    
    # 执行量化
    print(f"\n量化方法: {args.method.upper()}")
    print(f"量化位数: {args.bits}")
    print(f"输出路径: {args.output_path}")
    print()
    
    os.makedirs(args.output_path, exist_ok=True)
    
    if args.method == "awq":
        success = quantize_awq(args.model_path, args.output_path, args.bits)
    elif args.method == "gptq":
        success = quantize_gptq(args.model_path, args.output_path, args.bits)
    else:  # bnb
        success = quantize_bnb(args.model_path, args.output_path, args.bits)
    
    if success:
        # 验证结果
        quantized_size = estimate_model_size(args.output_path)
        print(f"\n✓ 量化完成!")
        print(f"  原始大小: {original_size:.2f} GB")
        print(f"  量化后大小: {quantized_size:.2f} GB")
        print(f"  压缩率: {quantized_size/original_size*100:.1f}%")
        print(f"  预估显存: {quantized_size * 1.2:.2f} GB")
    else:
        print("\n✗ 量化失败")
        sys.exit(1)


if __name__ == "__main__":
    main()
