#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation module for construction safety VLM experiments.

This module provides benchmark systems, metrics computation, and visualization.
"""

# Optional imports
try:
    from .benchmark import SafetyBenchmark
    from .metrics import (
        calculate_map,
        accuracy,
        precision_recall_f1,
        inference_latency,
    )
    from .statistical_test import paired_t_test, bootstrap_test
    EVALUATION_AVAILABLE = True
except ImportError:
    SafetyBenchmark = None
    calculate_map = None
    accuracy = None
    precision_recall_f1 = None
    inference_latency = None
    paired_t_test = None
    bootstrap_test = None
    EVALUATION_AVAILABLE = False

__all__ = [
    "SafetyBenchmark",
    "calculate_map",
    "accuracy",
    "precision_recall_f1",
    "inference_latency",
    "paired_t_test",
    "bootstrap_test",
]
