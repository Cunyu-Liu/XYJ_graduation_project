#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Training engine with AMP, gradient accumulation, EMA, and early stopping.

This module provides a comprehensive training loop with modern optimizations
including automatic mixed precision, exponential moving average, and robust
checkpointing with interruption handling.
"""

import os
import sys
import signal
import logging
from pathlib import Path
from typing import Optional, Dict, Any, Callable, Union
from collections import defaultdict

import torch
import torch.nn as nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import _LRScheduler, ReduceLROnPlateau
from torch.cuda.amp import autocast, GradScaler
from torch.utils.data import DataLoader

try:
    from omegaconf import OmegaConf, DictConfig
    OMEGACONF_AVAILABLE = True
except ImportError:
    OMEGACONF_AVAILABLE = False
    DictConfig = dict

logger = logging.getLogger(__name__)


class ExponentialMovingAverage:
    """
    Exponential Moving Average for model parameters.
    
    Maintains a moving average of model parameters for improved evaluation stability.
    
    Args:
        model (nn.Module): Model to track.
        decay (float): EMA decay rate (typically 0.9999).
    """
    
    def __init__(self, model: nn.Module, decay: float = 0.9999):
        self.decay = decay
        self.shadow_params = [p.clone().detach() for p in model.parameters() if p.requires_grad]
        self.backup_params = []
    
    def update(self, model: nn.Module) -> None:
        """Update EMA parameters."""
        for shadow, param in zip(self.shadow_params, [p for p in model.parameters() if p.requires_grad]):
            shadow.mul_(self.decay).add_(param.data, alpha=1 - self.decay)
    
    def apply_shadow(self, model: nn.Module) -> None:
        """Apply EMA parameters to model."""
        self.backup_params = [p.data.clone() for p in model.parameters() if p.requires_grad]
        for shadow, param in zip(self.shadow_params, [p for p in model.parameters() if p.requires_grad]):
            param.data.copy_(shadow)
    
    def restore(self, model: nn.Module) -> None:
        """Restore original parameters."""
        for backup, param in zip(self.backup_params, [p for p in model.parameters() if p.requires_grad]):
            param.data.copy_(backup)
        self.backup_params = []


class Trainer:
    """
    Training engine with modern optimizations and robust checkpointing.
    
    This trainer implements:
    - Automatic Mixed Precision (AMP) for faster training
    - Gradient accumulation for effective larger batch sizes
    - Exponential Moving Average (EMA) of model weights
    - Early stopping with configurable patience
    - Learning rate scheduling (ReduceLROnPlateau)
    - Graceful interruption handling
    
    Attributes:
        model (nn.Module): Model being trained.
        optimizer (Optimizer): Optimizer instance.
        scheduler (Optional[_LRScheduler]): Learning rate scheduler.
        config (DictConfig): Training configuration.
        device (torch.device): Device for training.
        scaler (Optional[GradScaler]): Gradient scaler for AMP.
        ema (Optional[ExponentialMovingAverage]): EMA tracker.
    
    Example:
        >>> trainer = Trainer(model, optimizer, config)
        >>> trainer.fit(train_loader, val_loader)
    """
    
    def __init__(
        self,
        model: nn.Module,
        optimizer: Optimizer,
        config: Union[DictConfig, Dict[str, Any]],
        scheduler: Optional[_LRScheduler] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the trainer.

        Args:
            model (nn.Module): Model to train.
            optimizer (Optimizer): Optimizer instance.
            config (Union[DictConfig, Dict[str, Any]]): Training configuration.
                Must contain: max_epochs, batch_size, lr, accumulation_steps,
                early_stop_patience, output_dir.
            scheduler (Optional[_LRScheduler]): Learning rate scheduler.
            device (Optional[torch.device]): Device for training.
        """
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        
        # Setup device
        if device is None:
            if torch.cuda.is_available():
                self.device = torch.device("cuda")
                logger.info(f"Using CUDA device: {torch.cuda.get_device_name(0)}")
            else:
                self.device = torch.device("cpu")
                logger.warning("CUDA not available, using CPU")
        else:
            self.device = device
        
        self.model.to(self.device)
        
        # Extract config values
        self.max_epochs = config.get("max_epochs", 100)
        self.accumulation_steps = config.get("accumulation_steps", 1)
        self.early_stop_patience = config.get("early_stop_patience", 10)
        self.output_dir = Path(config.get("output_dir", "./outputs"))
        self.use_amp = config.get("use_amp", True) and torch.cuda.is_available()
        self.use_ema = config.get("use_ema", True)
        self.ema_decay = config.get("ema_decay", 0.9999)
        
        # Initialize AMP
        self.scaler = GradScaler() if self.use_amp else None
        if self.use_amp:
            logger.info("Automatic Mixed Precision enabled")
        
        # Initialize EMA
        self.ema = ExponentialMovingAverage(model, self.ema_decay) if self.use_ema else None
        if self.use_ema:
            logger.info(f"EMA enabled with decay={self.ema_decay}")
        
        # Training state
        self.current_epoch = 0
        self.global_step = 0
        self.best_metric = float('inf')
        self.best_epoch = 0
        self.early_stop_counter = 0
        self.interrupted = False
        self.history = defaultdict(list)
        
        # Setup checkpoint directory
        self.checkpoint_dir = self.output_dir / "checkpoints"
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup signal handlers for graceful interruption
        self._setup_signal_handlers()
        
        logger.info(f"Trainer initialized: epochs={self.max_epochs}, "
                   f"accumulation_steps={self.accumulation_steps}")
    
    def _setup_signal_handlers(self) -> None:
        """Setup handlers for graceful interruption."""
        def signal_handler(signum, frame):
            logger.warning("Received interrupt signal. Saving checkpoint...")
            self.interrupted = True
        
        signal.signal(signal.SIGINT, signal_handler)
        signal.signal(signal.SIGTERM, signal_handler)
    
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Train for one epoch.

        Args:
            dataloader (DataLoader): Training data loader.

        Returns:
            Dict[str, float]: Dictionary of training metrics.
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        self.optimizer.zero_grad()
        
        for batch_idx, batch in enumerate(dataloader):
            # Handle interruption
            if self.interrupted:
                self._save_interrupted_checkpoint()
                raise KeyboardInterrupt("Training interrupted by user")
            
            # Unpack batch (assuming tuple of (features, labels, metadata))
            if isinstance(batch, (tuple, list)):
                features = batch[0].to(self.device)
                labels = batch[1].to(self.device)
            else:
                features = batch.to(self.device)
                labels = None
            
            # Forward pass with AMP
            with autocast(enabled=self.use_amp):
                # Assuming model has get_loss method
                if hasattr(self.model, 'get_loss'):
                    predictions = self.model(features)
                    loss = self.model.get_loss(predictions, labels)
                else:
                    outputs = self.model(features)
                    if labels is not None:
                        loss = nn.functional.cross_entropy(outputs, labels)
                    else:
                        loss = outputs.mean()  # Dummy loss for unsupervised
                
                # Scale loss for gradient accumulation
                loss = loss / self.accumulation_steps
            
            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Gradient accumulation step
            if (batch_idx + 1) % self.accumulation_steps == 0:
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # Update EMA
                if self.ema:
                    self.ema.update(self.model)
                
                self.global_step += 1
            
            # Track metrics
            total_loss += loss.item() * self.accumulation_steps
            num_batches += 1
            
            # Log progress
            if batch_idx % 10 == 0:
                logger.info(f"Epoch {self.current_epoch}, Batch {batch_idx}/{len(dataloader)}, "
                           f"Loss: {loss.item() * self.accumulation_steps:.4f}")
        
        avg_loss = total_loss / max(num_batches, 1)
        
        return {
            "train_loss": avg_loss,
            "learning_rate": self.optimizer.param_groups[0]["lr"],
        }
    
    @torch.no_grad()
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """
        Validate the model.

        Args:
            dataloader (DataLoader): Validation data loader.

        Returns:
            Dict[str, float]: Dictionary of validation metrics.
        """
        self.model.eval()
        
        # Apply EMA for validation if available
        if self.ema:
            self.ema.apply_shadow(self.model)
        
        total_loss = 0.0
        correct = 0
        total = 0
        
        try:
            for batch in dataloader:
                if isinstance(batch, (tuple, list)):
                    features = batch[0].to(self.device)
                    labels = batch[1].to(self.device)
                else:
                    features = batch.to(self.device)
                    labels = None
                
                with autocast(enabled=self.use_amp):
                    if hasattr(self.model, 'get_loss'):
                        predictions = self.model(features)
                        loss = self.model.get_loss(predictions, labels)
                        outputs = predictions[0] if isinstance(predictions, tuple) else predictions
                    else:
                        outputs = self.model(features)
                        if labels is not None:
                            loss = nn.functional.cross_entropy(outputs, labels)
                        else:
                            loss = outputs.mean()
                
                total_loss += loss.item()
                
                if labels is not None:
                    preds = outputs.argmax(dim=-1)
                    correct += (preds == labels).sum().item()
                    total += labels.size(0)
        finally:
            # Restore original parameters
            if self.ema:
                self.ema.restore(self.model)
        
        avg_loss = total_loss / len(dataloader)
        accuracy = correct / max(total, 1)
        
        return {
            "val_loss": avg_loss,
            "val_accuracy": accuracy,
        }
    
    def fit(
        self,
        train_loader: DataLoader,
        val_loader: DataLoader,
        metric_name: str = "val_loss",
        mode: str = "min",
    ) -> Dict[str, Any]:
        """
        Main training loop with early stopping.

        Args:
            train_loader (DataLoader): Training data loader.
            val_loader (DataLoader): Validation data loader.
            metric_name (str): Metric to monitor for early stopping.
            mode (str): "min" or "max" for the metric.

        Returns:
            Dict[str, Any]: Training history and best checkpoint info.
        """
        logger.info(f"Starting training for {self.max_epochs} epochs")
        
        is_better = (lambda x, y: x < y) if mode == "min" else (lambda x, y: x > y)
        best_metric = float('inf') if mode == "min" else float('-inf')
        
        for epoch in range(self.current_epoch, self.max_epochs):
            self.current_epoch = epoch
            logger.info(f"\n{'='*60}")
            logger.info(f"Epoch {epoch + 1}/{self.max_epochs}")
            logger.info(f"{'='*60}")
            
            # Training
            train_metrics = self.train_epoch(train_loader)
            
            # Validation
            val_metrics = self.validate(val_loader)
            
            # Combine metrics
            metrics = {**train_metrics, **val_metrics}
            
            # Log metrics
            for key, value in metrics.items():
                self.history[key].append(value)
                logger.info(f"{key}: {value:.4f}")
            
            # Learning rate scheduling
            current_metric = val_metrics.get(metric_name, val_metrics.get("val_loss"))
            if isinstance(self.scheduler, ReduceLROnPlateau):
                self.scheduler.step(current_metric)
            elif self.scheduler is not None:
                self.scheduler.step()
            
            # Check for improvement
            if is_better(current_metric, best_metric):
                best_metric = current_metric
                self.best_metric = best_metric
                self.best_epoch = epoch
                self.early_stop_counter = 0
                
                # Save best checkpoint
                self._save_checkpoint(is_best=True)
                logger.info(f"New best {metric_name}: {best_metric:.4f}")
            else:
                self.early_stop_counter += 1
                logger.info(f"No improvement for {self.early_stop_counter} epochs")
            
            # Always save latest checkpoint
            self._save_checkpoint(is_best=False)
            
            # Early stopping
            if self.early_stop_counter >= self.early_stop_patience:
                logger.info(f"Early stopping triggered after {epoch + 1} epochs")
                break
        
        logger.info(f"\nTraining completed. Best {metric_name}: {best_metric:.4f} at epoch {self.best_epoch}")
        
        return {
            "history": dict(self.history),
            "best_metric": best_metric,
            "best_epoch": self.best_epoch,
        }
    
    def _save_checkpoint(self, is_best: bool = False) -> None:
        """Save model checkpoint."""
        if hasattr(self.model, 'save_checkpoint'):
            save_path = self.checkpoint_dir / ("best.pt" if is_best else "latest.pt")
            self.model.save_checkpoint(
                save_path=save_path,
                optimizer=self.optimizer,
                epoch=self.current_epoch,
                best_metric=self.best_metric,
                additional_info={
                    "history": dict(self.history),
                    "config": self.config if isinstance(self.config, dict) else OmegaConf.to_container(self.config) if OMEGACONF_AVAILABLE else dict(self.config),
                }
            )
        else:
            # Fallback for models without save_checkpoint method
            checkpoint = {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epoch": self.current_epoch,
                "best_metric": self.best_metric,
            }
            save_path = self.checkpoint_dir / ("best.pt" if is_best else "latest.pt")
            torch.save(checkpoint, save_path)
    
    def _save_interrupted_checkpoint(self) -> None:
        """Save checkpoint on interruption."""
        save_path = self.checkpoint_dir / "interrupted.pt"
        logger.info(f"Saving interrupted checkpoint to {save_path}")
        
        if hasattr(self.model, 'save_checkpoint'):
            self.model.save_checkpoint(
                save_path=save_path,
                optimizer=self.optimizer,
                epoch=self.current_epoch,
                best_metric=self.best_metric,
            )
        else:
            checkpoint = {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "epoch": self.current_epoch,
                "interrupted": True,
            }
            torch.save(checkpoint, save_path)
    
    def load_checkpoint(self, checkpoint_path: Path) -> None:
        """Load training state from checkpoint."""
        if hasattr(self.model, 'load_checkpoint'):
            info = self.model.load_checkpoint(checkpoint_path, self.optimizer)
            self.current_epoch = info.get("epoch", 0) + 1
            self.best_metric = info.get("best_metric", float('inf'))
        else:
            checkpoint = torch.load(checkpoint_path, map_location=self.device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            self.current_epoch = checkpoint.get("epoch", 0) + 1
