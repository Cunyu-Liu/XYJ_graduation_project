#!/usr/bin/env python3
"""
数据预处理 - 将自动标注结果转换为蒸馏训练格式

功能:
1. 加载自动标注结果
2. 调用教师模型(30B)生成CoT标注
3. RAG检索相关规范
4. 输出distillation_train.json

使用:
    python scripts/data/prepare_distillation.py \
        --input_dir data/annotations/auto_labeled \
        --output_path data/processed/distillation_train.json \
        --teacher_api dashscope
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import List, Dict, Optional
from concurrent.futures import ThreadPoolExecutor, as_completed

# 添加项目路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.schema import (
    AutoLabelSample, 
    DistillationSample,
    TeacherResponse,
    convert_auto_label_to_distillation
)

logger = logging.getLogger(__name__)


class TeacherAPIGenerator:
    """教师模型API封装 (30B模型)"""
    
    def __init__(self, provider: str = "dashscope"):
        self.provider = provider
        
        if provider == "dashscope":
            self._init_dashscope()
        else:
            raise ValueError(f"Unknown provider: {provider}")
    
    def _init_dashscope(self):
        """初始化DashScope"""
        try:
            import dashscope
            self.api_key = os.environ.get("DASHSCOPE_API_KEY")
            if not self.api_key:
                raise ValueError("DASHSCOPE_API_KEY not set")
            dashscope.api_key = self.api_key
            self.model_name = "qwen3-vl-235b-a22b-thinking"  # 使用 thinking 模型
            logger.info(f"Initialized DashScope with model: {self.model_name}")
        except ImportError:
            raise ImportError("Please install dashscope: pip install dashscope")
    
    def generate_cot(self, image_path: str, scene_description: str) -> TeacherResponse:
        """
        生成CoT标注
        
        Args:
            image_path: 图片路径
            scene_description: 场景描述
        
        Returns:
            TeacherResponse包含CoT和答案
        """
        # 构建提示词
        prompt = self._build_prompt(scene_description)
        
        try:
            if self.provider == "dashscope":
                return self._call_dashscope(image_path, prompt)
        except Exception as e:
            logger.error(f"Failed to generate CoT: {e}")
            # 返回占位响应
            return TeacherResponse(
                cot_tokens=[],
                cot_text="生成失败",
                answer="无法分析",
                confidence=0.0
            )
    
    def _build_prompt(self, scene_description: str) -> str:
        """构建提示词"""
        return f"""你是一个施工安全专家。请分析以下场景，逐步思考并给出专业判断。

场景描述: {scene_description}

请按以下格式输出你的思考过程:
1. 观察: 描述你看到的具体内容
2. 分析: 分析存在的安全隐患
3. 规则匹配: 引用相关的安全规范
4. 结论: 给出明确的安全判断

要求:
- 思考过程要详细、专业
- 必须引用具体的规范条款
- 结论要明确是否存在违规"""
    
    def _call_dashscope(self, image_path: str, prompt: str) -> TeacherResponse:
        """调用DashScope API"""
        import dashscope
        import base64
        
        # 读取图片
        with open(image_path, 'rb') as f:
            image_base64 = base64.b64encode(f.read()).decode('utf-8')
        
        # 构建消息
        messages = [
            {
                "role": "user",
                "content": [
                    {"image": f"data:image/jpeg;base64,{image_base64}"},
                    {"text": prompt}
                ]
            }
        ]
        
        # 调用API
        response = dashscope.MultiModalConversation.call(
            model=self.model_name,
            messages=messages
        )
        
        if response.status_code == 200:
            content = response.output.choices[0].message.content
            
            # 解析CoT和答案（简化处理）
            cot_text = content
            answer = self._extract_conclusion(content)
            
            return TeacherResponse(
                cot_tokens=[],  # Tokenize if needed
                cot_text=cot_text,
                answer=answer,
                confidence=0.85  # 可以基于响应质量调整
            )
        else:
            raise RuntimeError(f"API call failed: {response.message}")
    
    def _extract_conclusion(self, text: str) -> str:
        """从CoT文本中提取结论"""
        # 查找"结论"或"总结"部分
        lines = text.split('\n')
        for i, line in enumerate(lines):
            if '结论' in line or '总结' in line:
                return '\n'.join(lines[i:i+3])
        # 如果没有明确结论，返回最后几句
        return '\n'.join(lines[-5:])


def load_auto_labels(input_dir: Path) -> List[AutoLabelSample]:
    """加载自动标注结果
    
    支持的格式:
    1. auto_labels_all.json - 标准格式 (由 qwen3vl_auto_label.py 生成)
    2. reasoning_data.json - 包含思维链的原始格式
    """
    samples = []
    
    # 优先尝试标准格式
    json_file = input_dir / "auto_labels_all.json"
    
    if not json_file.exists():
        # 尝试其他位置
        json_file = input_dir / "distillation_data" / "auto_labels_all.json"
    
    if json_file.exists():
        logger.info(f"加载自动标注: {json_file}")
        with open(json_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
            
            # 支持单个对象或列表
            if isinstance(data, dict):
                # 转换为列表格式
                data = list(data.values())
            
            for item in data:
                # 转换格式
                detections = []
                for det in item.get('detections', []):
                    from src.data.schema import BoundingBox, DetectionResult
                    
                    # 支持两种bbox格式:
                    # 1. dict: {"x1":, "y1":, "x2":, "y2":}
                    # 2. list: [x1, y1, x2, y2]
                    bbox_data = det['bbox']
                    if isinstance(bbox_data, dict):
                        bbox = BoundingBox(
                            x1=bbox_data['x1'],
                            y1=bbox_data['y1'],
                            x2=bbox_data['x2'],
                            y2=bbox_data['y2']
                        )
                    else:
                        bbox = BoundingBox(
                            x1=bbox_data[0],
                            y1=bbox_data[1],
                            x2=bbox_data[2],
                            y2=bbox_data[3]
                        )
                    
                    detections.append(DetectionResult(
                        category=det['category'],
                        bbox=bbox,
                        confidence=det['confidence']
                    ))
                
                samples.append(AutoLabelSample(
                    image_path=item['image_path'],
                    image_id=item['image_id'],
                    detections=detections,
                    scene_description=item.get('scene_description', ''),
                    risk_assessment=item.get('risk_assessment', ''),
                    confidence=item.get('confidence', 0.5),
                    reasoning=item.get('reasoning'),
                    safety_analysis=item.get('safety_analysis')
                ))
    else:
        logger.warning(f"未找到自动标注文件: {json_file}")
    
    logger.info(f"成功加载 {len(samples)} 个自动标注样本")
    return samples


def process_sample(
    sample: AutoLabelSample,
    teacher: TeacherAPIGenerator,
    rag_engine,
    use_existing_reasoning: bool = True
) -> Optional[DistillationSample]:
    """
    处理单个样本
    
    Args:
        sample: 自动标注样本
        teacher: 教师模型API
        rag_engine: RAG引擎
        use_existing_reasoning: 是否使用已有的思维链（如果有）
    """
    try:
        # 1. RAG检索相关规范
        regulations = []
        if rag_engine:
            results = rag_engine.retrieve(sample.scene_description, top_k=3)
            regulations = [r.clause for r in results]
        
        # 2. 获取教师模型响应
        # 检查是否已有思维链（从自动标注阶段保留）
        existing_reasoning = getattr(sample, 'reasoning', None)
        
        if use_existing_reasoning and existing_reasoning:
            logger.debug(f"使用已有的思维链: {sample.image_id}")
            teacher_response = TeacherResponse(
                cot_tokens=[],  # 如需token化需要额外处理
                cot_text=existing_reasoning,
                answer=sample.risk_assessment or "分析完成",
                confidence=sample.confidence
            )
        else:
            # 调用教师模型生成CoT
            logger.debug(f"调用教师模型生成CoT: {sample.image_id}")
            teacher_response = teacher.generate_cot(
                sample.image_path,
                sample.scene_description
            )
        
        # 3. 转换为蒸馏格式
        dist_sample = convert_auto_label_to_distillation(
            sample, teacher_response, regulations
        )
        
        return dist_sample
        
    except Exception as e:
        logger.error(f"Failed to process {sample.image_id}: {e}")
        import traceback
        logger.debug(traceback.format_exc())
        return None


def prepare_distillation_data(
    input_dir: Path,
    output_path: Path,
    teacher_provider: str = "dashscope",
    use_rag: bool = True,
    use_existing_reasoning: bool = True,
    max_samples: Optional[int] = None,
    workers: int = 4
):
    """
    准备蒸馏训练数据
    
    Args:
        input_dir: 自动标注结果目录
        output_path: 输出文件路径
        teacher_provider: 教师模型提供商
        use_rag: 是否使用RAG检索
        use_existing_reasoning: 优先使用自动标注阶段的思维链（节省API调用）
        max_samples: 最大样本数（用于测试）
        workers: 并发数
    """
    logger.info("=" * 60)
    logger.info("Preparing distillation training data")
    logger.info("=" * 60)
    
    # 1. 加载自动标注结果
    auto_labels = load_auto_labels(input_dir)
    
    if max_samples:
        auto_labels = auto_labels[:max_samples]
    
    logger.info(f"Total samples to process: {len(auto_labels)}")
    
    # 2. 初始化组件
    teacher = TeacherAPIGenerator(teacher_provider)
    
    rag_engine = None
    if use_rag:
        try:
            from src.core.rag_engine import RAGEngine
            kb_path = PROJECT_ROOT / "data" / "knowledge_base" / "vector_index"
            if kb_path.exists():
                rag_engine = RAGEngine(kb_path=str(kb_path))
                logger.info("RAG engine initialized")
            else:
                logger.warning(f"Knowledge base not found at {kb_path}")
        except Exception as e:
            logger.warning(f"Failed to initialize RAG: {e}")
    
    # 3. 处理样本
    distillation_samples = []
    
    # 使用线程池并发处理（API调用是I/O密集型）
    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {
            executor.submit(process_sample, sample, teacher, rag_engine, use_existing_reasoning): sample
            for sample in auto_labels
        }
        
        for i, future in enumerate(as_completed(futures)):
            sample = futures[future]
            result = future.result()
            
            if result:
                distillation_samples.append(result)
            
            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(auto_labels)} samples")
    
    # 4. 保存结果
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # 转换为字典列表
    data = []
    for sample in distillation_samples:
        data.append({
            "image_path": sample.image_path,
            "image_id": sample.image_id,
            "query": sample.query,
            "conversations": sample.conversations,
            "teacher_response": {
                "cot_tokens": sample.teacher_response.cot_tokens,
                "cot_text": sample.teacher_response.cot_text,
                "answer": sample.teacher_response.answer,
                "confidence": sample.teacher_response.confidence
            },
            "labels": sample.labels,
            "spatial_info": sample.spatial_info,
            "retrieved_regulations": sample.retrieved_regulations
        })
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
    
    logger.info("=" * 60)
    logger.info(f"Completed!")
    logger.info(f"  Input samples: {len(auto_labels)}")
    logger.info(f"  Output samples: {len(distillation_samples)}")
    logger.info(f"  Output file: {output_path}")
    logger.info("=" * 60)
    
    return len(distillation_samples)


def main():
    parser = argparse.ArgumentParser(description="Prepare distillation training data")
    parser.add_argument("--input_dir", required=True, help="Auto-label output directory")
    parser.add_argument("--output_path", required=True, help="Output JSON path")
    parser.add_argument("--teacher_api", default="dashscope", help="Teacher API provider")
    parser.add_argument("--no_rag", action="store_true", help="Disable RAG retrieval")
    parser.add_argument("--regenerate_cot", action="store_true", 
                       help="重新生成CoT（默认使用自动标注阶段的思维链）")
    parser.add_argument("--max_samples", type=int, help="Max samples to process")
    parser.add_argument("--workers", type=int, default=4, help="Number of workers")
    
    args = parser.parse_args()
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s'
    )
    
    prepare_distillation_data(
        input_dir=Path(args.input_dir),
        output_path=Path(args.output_path),
        teacher_provider=args.teacher_api,
        use_rag=not args.no_rag,
        use_existing_reasoning=not args.regenerate_cot,
        max_samples=args.max_samples,
        workers=args.workers
    )


if __name__ == "__main__":
    main()
