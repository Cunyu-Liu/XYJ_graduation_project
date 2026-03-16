#!/usr/bin/env python3
"""
RAG引擎 - 规范检索主入口

功能：
1. 封装BAAI/bge-large-zh向量化
2. FAISS索引检索
3. Cross-Encoder重排序
4. 防幻觉过滤（置信度<0.7的过滤）

使用：
    from src.core.rag_engine import RAGEngine
    
    engine = RAGEngine(kb_path="data/knowledge_base")
    results = engine.retrieve("工人靠近临边作业", top_k=3)
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Any
from dataclasses import dataclass

# 从rag_system导入
from src.core.rag_system.retriever import (
    SafetyRegulationRetriever, 
    RetrievedRegulation
)

logger = logging.getLogger(__name__)


@dataclass
class Regulation:
    """规范条款（简化版）"""
    standard: str
    clause: str
    content: str
    confidence: float


class RAGEngine:
    """
    RAG检索引擎
    
    封装完整的检索流程：
    1. 向量化查询（BGE）
    2. FAISS检索候选
    3. Cross-Encoder重排序
    4. 置信度过滤（防幻觉）
    """
    
    def __init__(
        self,
        kb_path: str = "data/knowledge_base",
        device: str = "auto",
        confidence_threshold: float = 0.7,
    ):
        """
        初始化RAG引擎
        
        Args:
            kb_path: 知识库路径
            device: 计算设备
            confidence_threshold: 置信度阈值（低于此值过滤）
        """
        self.kb_path = Path(kb_path)
        self.confidence_threshold = confidence_threshold
        
        # 初始化检索器
        try:
            self.retriever = SafetyRegulationRetriever(
                kb_path=kb_path,
                device=device,
                use_cross_encoder=True,
            )
            logger.info("✓ RAG引擎初始化成功")
        except Exception as e:
            logger.warning(f"RAG引擎初始化失败: {e}")
            self.retriever = None
    
    def retrieve(
        self,
        query_scene: str,
        top_k: int = 3,
        risk_type: Optional[str] = None,
    ) -> List[Regulation]:
        """
        检索相关规范条款
        
        Args:
            query_scene: 场景描述（如"工人靠近临边作业"）
            top_k: 返回数量
            risk_type: 风险类型过滤（可选）
            
        Returns:
            规范条款列表（已过滤低置信度）
        """
        if self.retriever is None:
            logger.error("检索器未初始化")
            return []
        
        try:
            # 调用底层检索器
            results = self.retriever.retrieve(
                scene_description=query_scene,
                risk_type=risk_type,
                top_k=top_k * 2,  # 多检索一些用于过滤
            )
            
            # 转换为简化格式并过滤
            regulations = []
            for r in results:
                # 防幻觉：过滤低置信度
                if r.confidence_score < self.confidence_threshold:
                    logger.debug(f"过滤低置信度结果: {r.id} ({r.confidence_score:.3f})")
                    continue
                
                # 标记不确定引用
                if r.reference_uncertain:
                    logger.warning(f"不确定的规范引用: {r.id}")
                
                regulations.append(Regulation(
                    standard=r.source,
                    clause=r.id,
                    content=r.text,
                    confidence=r.confidence_score,
                ))
            
            # 返回top_k
            return regulations[:top_k]
            
        except Exception as e:
            logger.error(f"检索失败: {e}")
            return []
    
    def retrieve_with_fallback(
        self,
        query_scene: str,
        top_k: int = 3,
    ) -> List[Regulation]:
        """
        带降级策略的检索
        
        如果检索结果为空，返回通用安全提示
        """
        results = self.retrieve(query_scene, top_k)
        
        if not results:
            logger.warning("未检索到明确匹配的规范条款")
            # 返回通用提示
            return [Regulation(
                standard="通用安全提示",
                clause="",
                content="未检索到明确匹配的规范条款，建议人工复核。高风险作业应遵循：1.佩戴PPE 2.保持安全距离 3.设置防护措施",
                confidence=0.0,
            )]
        
        return results
    
    def get_regulation_by_id(self, reg_id: str) -> Optional[Regulation]:
        """通过ID查询规范原文"""
        if self.retriever is None:
            return None
        
        # 在metadata中查找
        for reg in self.retriever.regulations:
            if reg.get("id") == reg_id:
                return Regulation(
                    standard=reg.get("source", ""),
                    clause=reg_id,
                    content=reg.get("text", ""),
                    confidence=1.0,
                )
        
        return None
    
    def build_index(self, regulations_dir: str, output_dir: Optional[str] = None):
        """
        构建知识库索引
        
        Args:
            regulations_dir: 规范Markdown文件目录
            output_dir: 索引输出目录
        """
        if output_dir is None:
            output_dir = self.kb_path
        
        logger.info(f"构建知识库索引: {regulations_dir} -> {output_dir}")
        
        # 调用底层构建索引
        try:
            self.retriever.build_index(
                input_dir=regulations_dir,
                output_dir=output_dir,
            )
            logger.info("✓ 索引构建完成")
        except Exception as e:
            logger.error(f"索引构建失败: {e}")
            raise


# 便捷函数
def retrieve_regulations(
    query: str,
    kb_path: str = "data/knowledge_base",
    top_k: int = 3,
) -> List[Regulation]:
    """
    便捷检索函数
    
    Args:
        query: 查询描述
        kb_path: 知识库路径
        top_k: 返回数量
        
    Returns:
        规范条款列表
    """
    engine = RAGEngine(kb_path=kb_path)
    return engine.retrieve(query, top_k=top_k)


# ========== 测试代码 ==========

if __name__ == "__main__":
    import sys
    
    print("="*60)
    print("RAG引擎测试")
    print("="*60)
    
    # 检查知识库
    kb_path = "data/knowledge_base"
    if not Path(kb_path).exists():
        print(f"⚠️ 知识库不存在: {kb_path}")
        print("请先运行: bash scripts/06_build_knowledge_base.sh")
        sys.exit(1)
    
    # 初始化引擎
    engine = RAGEngine(kb_path=kb_path)
    
    # 测试查询
    test_queries = [
        "工人未佩戴安全帽在临边作业",
        "人员距离洞口0.8米无防护",
        "脚手架上作业未系安全带",
    ]
    
    for query in test_queries:
        print(f"\n查询: {query}")
        results = engine.retrieve(query, top_k=2)
        
        for i, reg in enumerate(results, 1):
            print(f"  [{i}] {reg.standard}-{reg.clause}")
            print(f"      置信度: {reg.confidence:.3f}")
            print(f"      内容: {reg.content[:80]}...")
    
    print("\n" + "="*60)
    print("✓ RAG引擎测试完成!")
    print("="*60)
