#!/usr/bin/env python3
"""
数据Schema定义
定义项目各阶段使用的数据格式
"""

from typing import List, Dict, Optional, Any
from dataclasses import dataclass, field
from pydantic import BaseModel, Field


# ========== 自动标注阶段 ==========

class BoundingBox(BaseModel):
    """边界框"""
    x1: float
    y1: float
    x2: float
    y2: float


class DetectionResult(BaseModel):
    """检测结果"""
    category: str
    bbox: BoundingBox
    confidence: float


class AutoLabelSample(BaseModel):
    """自动标注输出格式"""
    image_path: str
    image_id: str
    detections: List[DetectionResult]
    scene_description: str
    risk_assessment: str
    confidence: float
    reasoning: Optional[str] = Field(None, description="教师模型的思维链/推理过程")
    safety_analysis: Optional[Dict[str, Any]] = Field(None, description="安全隐患分析结果")
    
    class Config:
        schema_extra = {
            "example": {
                "image_path": "data/raw/unlabeled/img_001.jpg",
                "image_id": "img_001",
                "detections": [
                    {
                        "category": "person",
                        "bbox": {"x1": 100, "y1": 200, "x2": 300, "y2": 500},
                        "confidence": 0.95
                    }
                ],
                "scene_description": "工人正在临边作业",
                "risk_assessment": "检测到未佩戴安全带的高风险行为",
                "confidence": 0.88,
                "reasoning": "1. 观察到工人位于临边位置\n2. 未检测到安全带佩戴",
                "safety_analysis": {
                    "risk_level": "高",
                    "identified_hazards": [{"type": "坠落风险", "description": "未佩戴安全带"}]
                }
            }
        }


# ========== 蒸馏训练阶段 ==========

class CoTStep(BaseModel):
    """思维链步骤"""
    step_number: int
    observation: str  # 观察
    reasoning: str    # 推理
    conclusion: str   # 结论


class TeacherResponse(BaseModel):
    """教师模型(30B)响应"""
    cot_tokens: List[int]           # 思维链token序列
    cot_text: str                   # 思维链文本
    answer: str                     # 最终答案
    confidence: float
    

class DistillationSample(BaseModel):
    """
    蒸馏训练样本格式
    
    这是从自动标注结果转换后的训练格式，
    包含教师模型的完整CoT标注
    """
    # 基础信息
    image_path: str
    image_id: str
    
    # 查询/提示
    query: str = Field(..., description="输入查询，如描述场景")
    
    # 对话格式（兼容多轮）
    conversations: List[Dict[str, str]] = Field(
        default_factory=list,
        description="对话历史"
    )
    
    # 教师模型输出（蒸馏目标）
    teacher_response: TeacherResponse = Field(
        ...,
        description="教师模型生成的CoT和答案"
    )
    
    # 硬标签（用于监督）
    labels: Dict[str, Any] = Field(
        default_factory=dict,
        description="人工标注或解析的硬标签"
    )
    
    # 空间信息（用于协同判定）
    spatial_info: Optional[Dict[str, Any]] = Field(
        None,
        description="检测框的空间关系信息"
    )
    
    # RAG检索结果
    retrieved_regulations: List[str] = Field(
        default_factory=list,
        description="检索到的相关规范ID列表"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "image_path": "data/processed/train/img_001.jpg",
                "image_id": "img_001",
                "query": "分析此施工场景的安全隐患",
                "conversations": [
                    {"from": "human", "value": "<image>\n分析此施工场景的安全隐患"},
                    {"from": "gpt", "value": "观察到工人在临边作业..."}
                ],
                "teacher_response": {
                    "cot_tokens": [101, 234, 567, ...],
                    "cot_text": "1. 检测工人位置... 2. 检查防护措施...",
                    "answer": "检测到临边作业未设置防护栏杆，违反JGJ80-2016-4.1.1",
                    "confidence": 0.92
                },
                "labels": {
                    "violations": ["JGJ80-2016-4.1.1"],
                    "risk_level": 2,
                    "required_ppe": ["安全带", "安全帽"]
                },
                "spatial_info": {
                    "person_boxes": [[100, 200, 300, 500]],
                    "edge_distance": 0.8
                },
                "retrieved_regulations": ["JGJ80-2016-4.1.1", "JGJ80-2016-5.1.2"]
            }
        }


# ========== 推理阶段 ==========

class FiveTupleOutput(BaseModel):
    """
    五元组输出格式（开题报告要求）
    """
    # 1. 证据位置
    evidence_location: List[BoundingBox] = Field(
        ...,
        description="违规证据的边界框位置"
    )
    
    # 2. 规则链
    rule_chain: List[str] = Field(
        ...,
        description="推理规则链"
    )
    
    # 3. 风险等级
    risk_level: int = Field(
        ...,
        ge=1, le=5,
        description="风险等级 1-5"
    )
    
    # 4. 整改建议
    rectification_suggestion: str = Field(
        ...,
        description="具体的整改措施"
    )
    
    # 5. 规范引用
    clause_references: List[str] = Field(
        ...,
        description="引用的规范条款"
    )
    
    class Config:
        schema_extra = {
            "example": {
                "evidence_location": [
                    {"x1": 100, "y1": 200, "x2": 300, "y2": 500}
                ],
                "rule_chain": [
                    "检测到人形目标",
                    "目标位于临边区域(<1.2m)",
                    "未检测到防护栏杆",
                    "判定为临边作业违规"
                ],
                "risk_level": 2,
                "rectification_suggestion": "立即设置防护栏杆，高度不小于1.2m，并确保稳固可靠",
                "clause_references": ["JGJ 80-2016 第4.1.1条", "JGJ 80-2016 第4.1.2条"]
            }
        }


class InferenceResult(BaseModel):
    """推理结果"""
    image_id: str
    scene_description: str
    detections: List[DetectionResult]
    five_tuple: FiveTupleOutput
    cot_reasoning: str
    retrieved_regulations: List[str]
    confidence: float
    processing_time: float


# ========== 工具函数 ==========

def convert_auto_label_to_distillation(
    auto_label: AutoLabelSample,
    teacher_response: TeacherResponse,
    regulations: List[str]
) -> DistillationSample:
    """
    将自动标注结果转换为蒸馏训练格式
    
    Args:
        auto_label: 自动标注结果
        teacher_response: 教师模型响应
        regulations: 检索到的规范
    
    Returns:
        DistillationSample
    """
    # 构建对话
    query = f"分析此施工场景的安全隐患：{auto_label.scene_description}"
    
    # 构建GPT回复，结合思维链和安全分析
    gpt_value = teacher_response.cot_text + "\n\n结论：" + teacher_response.answer
    
    conversations = [
        {"from": "human", "value": f"<image>\n{query}"},
        {"from": "gpt", "value": gpt_value}
    ]
    
    # 提取空间信息
    person_boxes = []
    helmet_boxes = []
    harness_boxes = []
    
    for det in auto_label.detections:
        bbox = [det.bbox.x1, det.bbox.y1, det.bbox.x2, det.bbox.y2]
        if det.category == "person":
            person_boxes.append(bbox)
        elif det.category == "helmet":
            helmet_boxes.append(bbox)
        elif det.category == "harness":
            harness_boxes.append(bbox)
    
    spatial_info = {
        "person_boxes": person_boxes,
        "helmet_boxes": helmet_boxes,
        "harness_boxes": harness_boxes,
        "all_detections": [
            {
                "category": d.category,
                "bbox": [d.bbox.x1, d.bbox.y1, d.bbox.x2, d.bbox.y2],
                "confidence": d.confidence
            }
            for d in auto_label.detections
        ]
    }
    
    # 构建labels，包含安全分析信息
    labels = {
        "risk_assessment": auto_label.risk_assessment,
        "confidence": auto_label.confidence
    }
    
    # 如果存在安全分析，提取关键信息
    if auto_label.safety_analysis:
        safety = auto_label.safety_analysis
        labels.update({
            "risk_level": safety.get("risk_level", "未知"),
            "person_count": safety.get("person_count", 0),
            "identified_hazards": safety.get("identified_hazards", []),
            "violated_regulations": safety.get("violated_regulations", []),
            "rectification_suggestions": safety.get("rectification_suggestions", [])
        })
    
    return DistillationSample(
        image_path=auto_label.image_path,
        image_id=auto_label.image_id,
        query=query,
        conversations=conversations,
        teacher_response=teacher_response,
        labels=labels,
        spatial_info=spatial_info,
        retrieved_regulations=regulations
    )


def validate_distillation_dataset(file_path: str) -> bool:
    """
    验证蒸馏训练数据集格式
    
    Args:
        file_path: JSON文件路径
    
    Returns:
        是否有效
    """
    import json
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        if not isinstance(data, list):
            print("Error: Data should be a list of samples")
            return False
        
        for i, sample in enumerate(data):
            try:
                DistillationSample(**sample)
            except Exception as e:
                print(f"Error in sample {i}: {e}")
                return False
        
        print(f"✓ Dataset validated: {len(data)} samples")
        return True
        
    except Exception as e:
        print(f"Error loading file: {e}")
        return False


if __name__ == "__main__":
    # 测试Schema
    print("Testing data schemas...")
    
    # 测试DistillationSample
    sample = DistillationSample(
        image_path="test.jpg",
        image_id="test_001",
        query="分析场景",
        teacher_response=TeacherResponse(
            cot_tokens=[1, 2, 3],
            cot_text="思考过程",
            answer="结论",
            confidence=0.9
        )
    )
    print(f"✓ DistillationSample: {sample.image_id}")
    
    # 测试五元组
    five_tuple = FiveTupleOutput(
        evidence_location=[BoundingBox(x1=0, y1=0, x2=100, y2=100)],
        rule_chain=["步骤1", "步骤2"],
        risk_level=3,
        rectification_suggestion="整改建议",
        clause_references=["JGJ80-2016-4.1.1"]
    )
    print(f"✓ FiveTupleOutput: risk_level={five_tuple.risk_level}")
    
    print("\nAll schemas validated!")
