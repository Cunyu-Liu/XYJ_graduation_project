#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Configuration management using OmegaConf (optional).

This module provides centralized configuration handling with support for
YAML loading, merging, validation, and automatic output directory creation.
"""

import os
import logging
from pathlib import Path
from typing import Optional, Union, Dict, Any
from datetime import datetime

try:
    from omegaconf import OmegaConf, DictConfig
    OMEGACONF_AVAILABLE = True
except ImportError:
    OMEGACONF_AVAILABLE = False
    OmegaConf = None
    DictConfig = dict

logger = logging.getLogger(__name__)


def load_config(
    config_path: Union[str, Path],
    overrides: Optional[Dict[str, Any]] = None
) -> dict:
    """
    Load and merge configuration from YAML file with optional overrides.

    Args:
        config_path (Union[str, Path]): Path to the base configuration file.
        overrides (Optional[Dict[str, Any]]): Dictionary of configuration overrides.
            Nested keys can use dot notation, e.g., {"model.hidden_dim": 256}.

    Returns:
        dict: Merged configuration object.

    Raises:
        FileNotFoundError: If the configuration file does not exist.
        ValueError: If configuration validation fails.
        ImportError: If omegaconf is not installed.

    Example:
        >>> config = load_config("configs/config.yaml", {"training.lr": 0.001})
        >>> print(config.training.lr)
        0.001
    """
    if not OMEGACONF_AVAILABLE:
        raise ImportError(
            "omegaconf is required for config loading. "
            "Install with: pip install omegaconf"
        )
    
    config_path = Path(config_path)
    
    # Defensive check: verify config file exists
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")
    
    # Load base configuration
    config = OmegaConf.load(config_path)
    logger.info(f"Loaded base configuration from {config_path}")
    
    # Apply overrides if provided
    if overrides:
        override_conf = OmegaConf.create(overrides)
        config = OmegaConf.merge(config, override_conf)
        logger.info(f"Applied {len(overrides)} configuration overrides")
    
    # Validate required fields
    _validate_config(config)
    
    # Create output directory if specified
    if "output_dir" in config:
        create_output_dir(config.output_dir)
        # Save the used configuration
        save_path = Path(config.output_dir) / "used_config.yaml"
        save_config(config, save_path)
    
    return config


def save_config(config: dict, save_path: Union[str, Path]) -> None:
    """
    Save configuration to YAML file.

    Args:
        config (dict): Configuration object to save.
        save_path (Union[str, Path]): Destination path for the YAML file.

    Raises:
        IOError: If unable to write to the specified path.
        ImportError: If omegaconf is not installed.

    Example:
        >>> save_config(config, "outputs/experiment_1/config.yaml")
    """
    if not OMEGACONF_AVAILABLE:
        # Fallback to simple YAML dump using PyYAML if available
        try:
            import yaml
            save_path = Path(save_path)
            save_path.parent.mkdir(parents=True, exist_ok=True)
            with open(save_path, "w", encoding="utf-8") as f:
                yaml.dump(config, f, default_flow_style=False)
            logger.info(f"Configuration saved to {save_path}")
            return
        except ImportError:
            raise ImportError(
                "omegaconf or pyyaml is required for config saving. "
                "Install with: pip install omegaconf"
            )
    
    save_path = Path(save_path)
    
    # Create parent directories if they don't exist
    save_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Add metadata
    config_with_meta = OmegaConf.create({
        "_meta": {
            "created_at": datetime.now().isoformat(),
            "working_dir": str(Path.cwd()),
        }
    })
    
    # Convert config to OmegaConf if needed
    if isinstance(config, dict):
        config = OmegaConf.create(config)
    
    config_with_meta = OmegaConf.merge(config_with_meta, config)
    
    # Save to file
    with open(save_path, "w", encoding="utf-8") as f:
        OmegaConf.save(config=config_with_meta, f=f)
    
    logger.info(f"Configuration saved to {save_path}")


def create_output_dir(output_dir: Union[str, Path]) -> Path:
    """
    Create output directory with timestamp subdirectory.

    Args:
        output_dir (Union[str, Path]): Base output directory path.

    Returns:
        Path: The created directory path (with timestamp).

    Example:
        >>> output_path = create_output_dir("./outputs")
        >>> print(output_path)
        outputs/20260310_172623
    """
    output_dir = Path(output_dir)
    
    # Add timestamp subdirectory for unique runs
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_path = output_dir / timestamp
    
    # Create directories
    output_path.mkdir(parents=True, exist_ok=True)
    
    # Create subdirectories for common outputs
    (output_path / "checkpoints").mkdir(exist_ok=True)
    (output_path / "logs").mkdir(exist_ok=True)
    (output_path / "figures").mkdir(exist_ok=True)
    
    logger.info(f"Created output directory: {output_path}")
    return output_path


def _validate_config(config: dict) -> None:
    """
    Validate configuration for required fields and consistency.

    Args:
        config (dict): Configuration to validate.

    Raises:
        ValueError: If validation fails.
    """
    # Convert to dict if OmegaConf
    if OMEGACONF_AVAILABLE and hasattr(config, 'keys'):
        try:
            config_dict = OmegaConf.to_container(config, resolve=True)
        except:
            config_dict = dict(config)
    else:
        config_dict = dict(config)
    
    # Check for required top-level sections
    required_sections = ["data", "model", "training"]
    for section in required_sections:
        if section not in config_dict:
            logger.warning(f"Missing recommended config section: {section}")
    
    # Validate data configuration
    if "data" in config_dict:
        data = config_dict["data"]
        if isinstance(data, dict) and "batch_size" not in data:
            logger.warning("data.batch_size not specified, will use defaults")
    
    # Validate training configuration
    if "training" in config_dict:
        training = config_dict["training"]
        if isinstance(training, dict):
            if "lr" in training and training["lr"] <= 0:
                raise ValueError(f"Learning rate must be positive, got {training['lr']}")
            if "max_epochs" in training and training["max_epochs"] <= 0:
                raise ValueError(f"max_epochs must be positive, got {training['max_epochs']}")


def get_config_diff(config1: dict, config2: dict) -> Dict[str, Any]:
    """
    Get the difference between two configurations.

    Args:
        config1 (dict): First configuration.
        config2 (dict): Second configuration.

    Returns:
        Dict[str, Any]: Dictionary of differing keys with their values in both configs.
    """
    # Convert to containers
    if OMEGACONF_AVAILABLE:
        try:
            flat1 = OmegaConf.to_container(config1, resolve=True) if hasattr(config1, 'keys') else config1
            flat2 = OmegaConf.to_container(config2, resolve=True) if hasattr(config2, 'keys') else config2
        except:
            flat1 = dict(config1)
            flat2 = dict(config2)
    else:
        flat1 = dict(config1)
        flat2 = dict(config2)
    
    def flatten(d, parent_key="", sep="."):
        items = []
        for k, v in d.items():
            new_key = f"{parent_key}{sep}{k}" if parent_key else k
            if isinstance(v, dict):
                items.extend(flatten(v, new_key, sep=sep).items())
            else:
                items.append((new_key, v))
        return dict(items)
    
    flat1 = flatten(flat1)
    flat2 = flatten(flat2)
    
    diff = {}
    all_keys = set(flat1.keys()) | set(flat2.keys())
    for key in all_keys:
        if flat1.get(key) != flat2.get(key):
            diff[key] = {"config1": flat1.get(key), "config2": flat2.get(key)}
    
    return diff


def merge_configs(*configs: dict) -> dict:
    """
    Merge multiple configurations from left to right.

    Args:
        *configs (dict): Variable number of configurations to merge.

    Returns:
        dict: Merged configuration.
    """
    if not configs:
        return {} if not OMEGACONF_AVAILABLE else OmegaConf.create()
    
    if OMEGACONF_AVAILABLE:
        result = configs[0]
        for config in configs[1:]:
            result = OmegaConf.merge(result, config)
        return result
    else:
        # Simple dict merge
        result = dict(configs[0])
        for config in configs[1:]:
            result.update(config)
        return result
