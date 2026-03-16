#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data module for Construction Safety VLM.

This module provides data download, preprocessing, and dataset utilities.
"""

# Optional imports
try:
    from .dataset import ConstructionSafetyDataset, get_dataloader
    DATASET_AVAILABLE = True
except ImportError:
    ConstructionSafetyDataset = None
    get_dataloader = None
    DATASET_AVAILABLE = False

try:
    from .preprocess import DataCleaner
    PREPROCESS_AVAILABLE = True
except ImportError:
    DataCleaner = None
    PREPROCESS_AVAILABLE = False

__all__ = [
    "ConstructionSafetyDataset",
    "get_dataloader",
    "DataCleaner",
]
