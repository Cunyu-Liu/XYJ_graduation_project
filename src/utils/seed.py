#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Random seed management for reproducibility.

This module provides comprehensive seed setting functionality to ensure
experiment reproducibility across random, numpy, torch, and CUDA operations.

References:
    [1] PyTorch Reproducibility Guide: https://pytorch.org/docs/stable/notes/randomness.html
"""

import os
import random
import logging
from typing import Optional

import numpy as np
import torch

logger = logging.getLogger(__name__)


def set_seed(
    seed: int = 42,
    deterministic: bool = True,
    benchmark: bool = False
) -> None:
    """
    Set random seeds for all libraries to ensure reproducibility.

    This function sets seeds for Python's random module, NumPy, PyTorch (CPU and CUDA),
    and configures CuDNN behavior for deterministic operations.

    Args:
        seed (int): The seed value to use. Defaults to 42.
        deterministic (bool): Whether to enable CuDNN deterministic mode.
            This may impact performance but ensures reproducibility. Defaults to True.
        benchmark (bool): Whether to enable CuDNN benchmark mode.
            Set to False for reproducibility, True for performance. Defaults to False.

    Raises:
        ValueError: If seed is not a non-negative integer.

    Example:
        >>> from src.utils.seed import set_seed
        >>> set_seed(42)
        >>> # All subsequent random operations will be reproducible
    """
    if not isinstance(seed, int) or seed < 0:
        raise ValueError(f"Seed must be a non-negative integer, got {seed}")

    # Python built-in random
    random.seed(seed)
    
    # NumPy
    np.random.seed(seed)
    
    # PyTorch
    torch.manual_seed(seed)
    
    # PyTorch CUDA
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)  # For multi-GPU
        
        # CuDNN settings for reproducibility
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = benchmark
        
        logger.info(
            f"CUDA available. Set CuDNN deterministic={deterministic}, "
            f"benchmark={benchmark}"
        )
    else:
        logger.warning("CUDA not available. Using CPU only.")

    # Set environment variable for additional reproducibility
    os.environ["PYTHONHASHSEED"] = str(seed)
    
    logger.info(f"Random seed set to {seed} for all libraries")


def get_seed_from_env(default: int = 42) -> int:
    """
    Retrieve seed from environment variable or return default.

    Args:
        default (int): Default seed if environment variable not set.

    Returns:
        int: The seed value.
    """
    seed_str = os.environ.get("SEED", str(default))
    try:
        return int(seed_str)
    except ValueError:
        logger.warning(f"Invalid SEED env variable: {seed_str}, using default {default}")
        return default


def seed_worker(worker_id: int) -> None:
    """
    Worker initialization function for DataLoader.

    This function should be passed to DataLoader's worker_init_fn to ensure
    each worker has a different but reproducible seed.

    Args:
        worker_id (int): The ID of the worker process.

    Example:
        >>> from torch.utils.data import DataLoader
        >>> loader = DataLoader(
        ...     dataset,
        ...     num_workers=4,
        ...     worker_init_fn=seed_worker
        ... )
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)
