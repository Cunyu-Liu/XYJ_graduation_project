#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Models module for Construction Safety VLM.

This module provides base model classes and specific implementations.
"""

# Optional imports
try:
    from .base_model import BaseModel, count_parameters
    from .sota_model import EquivariantGNN
    MODELS_AVAILABLE = True
except ImportError:
    BaseModel = None
    count_parameters = None
    EquivariantGNN = None
    MODELS_AVAILABLE = False

__all__ = [
    "BaseModel",
    "count_parameters",
    "EquivariantGNN",
]
