#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Construction Safety VLM - Main Package.

A production-grade Vision-Language Model system for construction
safety risk assessment using Graph Neural Networks.

Version: 1.0.0
Author: Academic Research Team
"""

__version__ = "1.0.0"
__author__ = "Academic Research Team"
__email__ = "research@example.edu"

# Only import core utilities that don't have heavy dependencies
from .utils.seed import set_seed, get_seed_from_env

# Optional imports - these may fail if dependencies are not installed
try:
    from .utils.config import load_config, save_config
except ImportError:
    load_config = None
    save_config = None

try:
    from .utils.logger import get_logger
except ImportError:
    get_logger = None

try:
    from .models import BaseModel, EquivariantGNN
except ImportError:
    BaseModel = None
    EquivariantGNN = None

__all__ = [
    "set_seed",
    "get_seed_from_env",
    "load_config",
    "save_config",
    "get_logger",
    "BaseModel",
    "EquivariantGNN",
]
