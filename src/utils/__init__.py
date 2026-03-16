#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Construction Safety VLM - Utilities Module.

This module provides utility functions for seed setting, configuration management,
and logging across the project.
"""

# Core utility - always available
from .seed import set_seed, get_seed_from_env, seed_worker

# Optional utilities - require additional dependencies
try:
    from .config import load_config, save_config, create_output_dir, merge_configs
    CONFIG_AVAILABLE = True
except ImportError as _e:
    load_config = None
    save_config = None
    create_output_dir = None
    merge_configs = None
    CONFIG_AVAILABLE = False

try:
    from .logger import get_logger, ExperimentLogger, setup_wandb
    LOGGER_AVAILABLE = True
except ImportError as _e:
    get_logger = None
    ExperimentLogger = None
    setup_wandb = None
    LOGGER_AVAILABLE = False

__all__ = [
    # Core
    "set_seed",
    "get_seed_from_env",
    "seed_worker",
    # Config (optional)
    "load_config",
    "save_config",
    "create_output_dir",
    "merge_configs",
    # Logger (optional)
    "get_logger",
    "ExperimentLogger",
    "setup_wandb",
]
