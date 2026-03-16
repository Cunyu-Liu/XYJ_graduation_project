#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Core module for construction safety business logic.

This module provides risk fusion, RAG retrieval, and VLM components.
"""

# Optional imports
try:
    from .risk_fusion import SpatialRiskFusion, RiskAssessment, RiskLevel
    RISK_FUSION_AVAILABLE = True
except ImportError:
    SpatialRiskFusion = None
    RiskAssessment = None
    RiskLevel = None
    RISK_FUSION_AVAILABLE = False

try:
    from .rag_system.retriever import SafetyRegulationRetriever, RetrievedRegulation
    RAG_AVAILABLE = True
except ImportError:
    SafetyRegulationRetriever = None
    RetrievedRegulation = None
    RAG_AVAILABLE = False

try:
    from .vlm.distillation_engine import DistillationEngine
    VLM_AVAILABLE = True
except ImportError:
    DistillationEngine = None
    VLM_AVAILABLE = False

__all__ = [
    "SpatialRiskFusion",
    "RiskAssessment",
    "RiskLevel",
    "SafetyRegulationRetriever",
    "RetrievedRegulation",
    "DistillationEngine",
]
