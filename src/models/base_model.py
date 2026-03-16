#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Base model class with abstract interface for all models.

This module defines the abstract base class that all models must inherit from,
providing common functionality like checkpointing and parameter counting.
"""

import os
import shutil
import logging
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Dict, Any, List, Optional, Union

import torch
import torch.nn as nn
from torch.optim import Optimizer

logger = logging.getLogger(__name__)


def count_parameters(model: nn.Module, trainable_only: bool = True) -> Dict[str, Any]:
    """
    Count the number of parameters in a model.

    Args:
        model (nn.Module): The model to count parameters for.
        trainable_only (bool): If True, only count trainable parameters.

    Returns:
        Dict[str, Any]: Dictionary containing parameter counts and memory estimates.

    Example:
        >>> model = MyModel()
        >>> stats = count_parameters(model)
        >>> print(f"Trainable params: {stats['trainable']:,}")
    """
    if trainable_only:
        params = [p for p in model.parameters() if p.requires_grad]
    else:
        params = list(model.parameters())
    
    total_params = sum(p.numel() for p in params)
    
    # Calculate memory usage
    param_size = sum(p.numel() * p.element_size() for p in params)
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    total_size = param_size + buffer_size
    
    return {
        "total": total_params,
        "trainable": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "non_trainable": sum(p.numel() for p in model.parameters() if not p.requires_grad),
        "size_mb": total_size / (1024 ** 2),
        "param_size_mb": param_size / (1024 ** 2),
        "buffer_size_mb": buffer_size / (1024 ** 2),
    }


class BaseModel(nn.Module, ABC):
    """
    Abstract base class for all models in the project.

    This class defines the interface that all models must implement, including
    forward pass, loss computation, and checkpoint management. It provides
    atomic checkpoint saving to prevent corruption during interruptions.

    Attributes:
        config (Dict[str, Any]): Model configuration.
        _checkpoint_dir (Optional[Path]): Directory for saving checkpoints.

    Example:
        >>> class MyModel(BaseModel):
        ...     def forward(self, x):
        ...         return self.layers(x)
        ...     
        ...     def get_loss(self, predictions, targets):
        ...         return F.cross_entropy(predictions, targets)
        >>> 
        >>> model = MyModel(config)
        >>> model.save_checkpoint("checkpoint.pt", optimizer, epoch=10)
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        """
        Initialize the base model.

        Args:
            config (Optional[Dict[str, Any]]): Model configuration dictionary.
        """
        super().__init__()
        self.config = config or {}
        self._checkpoint_dir: Optional[Path] = None
        
        logger.info(f"Initialized {self.__class__.__name__}")
    
    @abstractmethod
    def forward(self, x: torch.Tensor, **kwargs) -> torch.Tensor:
        """
        Forward pass of the model.

        Args:
            x (torch.Tensor): Input tensor.
            **kwargs: Additional keyword arguments.

        Returns:
            torch.Tensor: Model output.

        Raises:
            AssertionError: If input shape validation fails.
        """
        pass
    
    @abstractmethod
    def get_loss(
        self,
        predictions: torch.Tensor,
        targets: torch.Tensor,
        **kwargs
    ) -> torch.Tensor:
        """
        Compute the loss for training.

        Args:
            predictions (torch.Tensor): Model predictions.
            targets (torch.Tensor): Ground truth targets.
            **kwargs: Additional arguments for loss computation.

        Returns:
            torch.Tensor: Scalar loss value.
        """
        pass
    
    def count_parameters(self, trainable_only: bool = True) -> Dict[str, Any]:
        """
        Count model parameters.

        Args:
            trainable_only (bool): Count only trainable parameters.

        Returns:
            Dict[str, Any]: Parameter statistics.
        """
        stats = count_parameters(self, trainable_only)
        
        # Log summary
        logger.info(f"{self.__class__.__name__} Parameter Summary:")
        logger.info(f"  Total: {stats['total']:,}")
        logger.info(f"  Trainable: {stats['trainable']:,}")
        logger.info(f"  Model size: {stats['size_mb']:.2f} MB")
        
        return stats
    
    def save_checkpoint(
        self,
        save_path: Union[str, Path],
        optimizer: Optional[Optimizer] = None,
        epoch: Optional[int] = None,
        best_metric: Optional[float] = None,
        additional_info: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Save model checkpoint atomically to prevent corruption.

        This method saves to a temporary file first, then renames to the target
        filename. This ensures that interruptions during save don't leave
        corrupted checkpoint files.

        Args:
            save_path (Union[str, Path]): Path to save the checkpoint.
            optimizer (Optional[Optimizer]): Optimizer state to save.
            epoch (Optional[int]): Current training epoch.
            best_metric (Optional[float]): Best metric achieved so far.
            additional_info (Optional[Dict[str, Any]]): Additional info to save.

        Raises:
            IOError: If unable to write to the specified path.
            RuntimeError: If checkpoint saving fails.

        Example:
            >>> model.save_checkpoint(
            ...     "checkpoints/model_best.pt",
            ...     optimizer=optimizer,
            ...     epoch=50,
            ...     best_metric=0.95
            ... )
        """
        save_path = Path(save_path)
        
        # Defensive check: ensure parent directory exists
        save_path.parent.mkdir(parents=True, exist_ok=True)
        
        # Defensive check: ensure sufficient disk space (> 1GB)
        try:
            stat = os.statvfs(save_path.parent)
            available_gb = (stat.f_bavail * stat.f_frsize) / (1024 ** 3)
            if available_gb < 1.0:
                logger.warning(f"Low disk space: {available_gb:.2f} GB remaining")
        except AttributeError:
            # statvfs not available on Windows
            pass
        
        # Prepare checkpoint dictionary
        checkpoint = {
            "model_state_dict": self.state_dict(),
            "config": self.config,
            "model_class": self.__class__.__name__,
        }
        
        if optimizer is not None:
            checkpoint["optimizer_state_dict"] = optimizer.state_dict()
        
        if epoch is not None:
            checkpoint["epoch"] = epoch
        
        if best_metric is not None:
            checkpoint["best_metric"] = best_metric
        
        if additional_info is not None:
            checkpoint.update(additional_info)
        
        # Atomic save: write to temp file then rename
        temp_path = save_path.with_suffix(".tmp")
        
        try:
            # Save to temporary file
            torch.save(checkpoint, temp_path)
            
            # Atomic rename
            shutil.move(str(temp_path), str(save_path))
            
            logger.info(f"Checkpoint saved: {save_path}")
            
        except Exception as e:
            # Clean up temp file if it exists
            if temp_path.exists():
                temp_path.unlink()
            raise RuntimeError(f"Failed to save checkpoint: {e}")
    
    def load_checkpoint(
        self,
        checkpoint_path: Union[str, Path],
        optimizer: Optional[Optimizer] = None,
        strict: bool = True,
        map_location: Optional[Union[str, torch.device]] = None,
    ) -> Dict[str, Any]:
        """
        Load model and optimizer state from checkpoint.

        Args:
            checkpoint_path (Union[str, Path]): Path to the checkpoint file.
            optimizer (Optional[Optimizer]): Optimizer to load state into.
            strict (bool): Whether to strictly enforce state dict matching.
            map_location (Optional[Union[str, torch.device]]): Device mapping.

        Returns:
            Dict[str, Any]: Dictionary containing checkpoint metadata.

        Raises:
            FileNotFoundError: If checkpoint file does not exist.
            RuntimeError: If checkpoint loading fails.

        Example:
            >>> info = model.load_checkpoint("checkpoints/model_best.pt", optimizer)
            >>> print(f"Resumed from epoch {info['epoch']}")
        """
        checkpoint_path = Path(checkpoint_path)
        
        # Defensive check: verify file exists
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        try:
            # Load checkpoint
            if map_location is None:
                if torch.cuda.is_available():
                    map_location = "cuda"
                else:
                    map_location = "cpu"
            
            checkpoint = torch.load(checkpoint_path, map_location=map_location)
            
            # Load model state
            self.load_state_dict(checkpoint["model_state_dict"], strict=strict)
            
            # Load optimizer state if provided
            if optimizer is not None and "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
                logger.info("Optimizer state loaded")
            
            # Log checkpoint info
            epoch = checkpoint.get("epoch", "unknown")
            best_metric = checkpoint.get("best_metric", "unknown")
            logger.info(f"Checkpoint loaded: {checkpoint_path}")
            logger.info(f"  Epoch: {epoch}, Best metric: {best_metric}")
            
            return checkpoint
            
        except Exception as e:
            raise RuntimeError(f"Failed to load checkpoint: {e}")
    
    def freeze_layers(self, layer_names: Optional[List] = None) -> None:
        """
        Freeze specific layers or all layers.

        Args:
            layer_names (Optional[List]): List of layer name patterns to freeze.
                If None, freezes all layers.
        """
        for name, param in self.named_parameters():
            if layer_names is None or any(pattern in name for pattern in layer_names):
                param.requires_grad = False
                logger.debug(f"Frozen parameter: {name}")
        
        frozen_count = sum(1 for p in self.parameters() if not p.requires_grad)
        logger.info(f"Frozen {frozen_count} parameters")
    
    def unfreeze_layers(self, layer_names: Optional[List] = None) -> None:
        """
        Unfreeze specific layers or all layers.

        Args:
            layer_names (Optional[List]): List of layer name patterns to unfreeze.
                If None, unfreezes all layers.
        """
        for name, param in self.named_parameters():
            if layer_names is None or any(pattern in name for pattern in layer_names):
                param.requires_grad = True
                logger.debug(f"Unfrozen parameter: {name}")
        
        trainable_count = sum(1 for p in self.parameters() if p.requires_grad)
        logger.info(f"Trainable parameters: {trainable_count}")


class BaseEncoder(BaseModel):
    """
    Base class for encoder models that provide feature extraction.

    This is useful for models that serve as feature extractors in larger
    architectures or for transfer learning scenarios.
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        super().__init__(config)
        self._output_dim: Optional[int] = None
    
    @property
    def output_dim(self) -> int:
        """Return the output dimension of the encoder."""
        if self._output_dim is None:
            raise NotImplementedError("Encoder must define output_dim")
        return self._output_dim
    
    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract features from input without final classification layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Feature tensor.
        """
        # Default implementation calls forward
        # Override in subclasses for more control
        return self.forward(x)
