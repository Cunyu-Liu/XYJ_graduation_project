#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training module for Construction Safety VLM.

This module provides training and evaluation utilities.
"""

# Optional imports
try:
    from .trainer import Trainer
    from .evaluator import Evaluator
    TRAINING_AVAILABLE = True
except ImportError:
    Trainer = None
    Evaluator = None
    TRAINING_AVAILABLE = False

__all__ = [
    "Trainer",
    "Evaluator",
]
