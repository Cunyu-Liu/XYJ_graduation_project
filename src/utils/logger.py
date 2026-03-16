#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Unified logging interface for experiment tracking.

This module provides a unified interface for Weights & Biases (Wandb) and
TensorBoard logging, with automatic model watching and GPU memory monitoring.
"""

import os
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any, Union

import torch

logger = logging.getLogger(__name__)

# Optional imports - handle gracefully if not installed
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    logger.warning("wandb not installed. Wandb logging disabled.")

try:
    from torch.utils.tensorboard import SummaryWriter
    TENSORBOARD_AVAILABLE = True
except ImportError:
    TENSORBOARD_AVAILABLE = False
    logger.warning("tensorboard not installed. TensorBoard logging disabled.")


class ExperimentLogger:
    """
    Unified experiment logger supporting Wandb and TensorBoard.

    This class provides a unified interface for logging metrics, hyperparameters,
    and model artifacts to multiple backends simultaneously.

    Attributes:
        config (DictConfig): Experiment configuration.
        log_dir (Path): Local directory for logs.
        use_wandb (bool): Whether Wandb logging is enabled.
        use_tensorboard (bool): Whether TensorBoard logging is enabled.
    """

    def __init__(
        self,
        config: Any,
        log_dir: Union[str, Path],
        project_name: str = "construction-safety-vlm",
        experiment_name: Optional[str] = None,
        use_wandb: bool = True,
        use_tensorboard: bool = True,
    ):
        """
        Initialize the experiment logger.

        Args:
            config (Any): Experiment configuration (OmegaConf DictConfig or dict).
            log_dir (Union[str, Path]): Local directory for saving logs.
            project_name (str): Wandb project name. Defaults to "construction-safety-vlm".
            experiment_name (Optional[str]): Name for this experiment run.
                If None, a timestamp-based name is generated.
            use_wandb (bool): Whether to enable Wandb logging. Defaults to True.
            use_tensorboard (bool): Whether to enable TensorBoard logging. Defaults to True.

        Raises:
            RuntimeError: If requested backend is not available.
        """
        self.config = config
        self.log_dir = Path(log_dir)
        self.log_dir.mkdir(parents=True, exist_ok=True)
        
        self.use_wandb = use_wandb and WANDB_AVAILABLE
        self.use_tensorboard = use_tensorboard and TENSORBOARD_AVAILABLE
        
        if use_wandb and not WANDB_AVAILABLE:
            logger.warning("Wandb requested but not installed. Skipping Wandb initialization.")
        
        if use_tensorboard and not TENSORBOARD_AVAILABLE:
            logger.warning("TensorBoard requested but not installed. Skipping TensorBoard initialization.")
        
        # Initialize experiment name
        self.experiment_name = experiment_name or self._generate_experiment_name()
        
        # Initialize backends
        self._wandb_run = None
        self._tb_writer = None
        
        if self.use_wandb:
            self._init_wandb(project_name)
        
        if self.use_tensorboard:
            self._init_tensorboard()
        
        # Log configuration
        self.log_hyperparams(config)
        
        logger.info(f"ExperimentLogger initialized: {self.experiment_name}")

    def _generate_experiment_name(self) -> str:
        """Generate a unique experiment name based on timestamp."""
        from datetime import datetime
        return f"exp_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    def _init_wandb(self, project_name: str) -> None:
        """Initialize Wandb run."""
        try:
            import omegaconf
            config_dict = omegaconf.OmegaConf.to_container(self.config, resolve=True) \
                if isinstance(self.config, omegaconf.DictConfig) else dict(self.config)
            
            self._wandb_run = wandb.init(
                project=project_name,
                name=self.experiment_name,
                config=config_dict,
                dir=str(self.log_dir),
                reinit=True,
            )
            logger.info(f"Wandb initialized: {project_name}/{self.experiment_name}")
        except Exception as e:
            logger.error(f"Failed to initialize Wandb: {e}")
            self.use_wandb = False

    def _init_tensorboard(self) -> None:
        """Initialize TensorBoard writer."""
        try:
            tb_dir = self.log_dir / "tensorboard"
            tb_dir.mkdir(parents=True, exist_ok=True)
            self._tb_writer = SummaryWriter(log_dir=tb_dir)
            logger.info(f"TensorBoard initialized: {tb_dir}")
        except Exception as e:
            logger.error(f"Failed to initialize TensorBoard: {e}")
            self.use_tensorboard = False

    def log_metrics(self, metrics: Dict[str, float], step: Optional[int] = None) -> None:
        """
        Log metrics to all enabled backends.

        Args:
            metrics (Dict[str, float]): Dictionary of metric names and values.
            step (Optional[int]): Global step number for the metrics.
        """
        if self.use_wandb and self._wandb_run:
            wandb.log(metrics, step=step)
        
        if self.use_tensorboard and self._tb_writer:
            for key, value in metrics.items():
                self._tb_writer.add_scalar(key, value, global_step=step)

    def log_hyperparams(self, params: Any) -> None:
        """
        Log hyperparameters.

        Args:
            params (Any): Configuration object or dictionary.
        """
        # Convert to dictionary if needed
        if hasattr(params, "items"):
            params_dict = dict(params)
        else:
            try:
                import omegaconf
                if isinstance(params, omegaconf.DictConfig):
                    params_dict = omegaconf.OmegaConf.to_container(params, resolve=True)
                else:
                    params_dict = {"config": str(params)}
            except ImportError:
                params_dict = {"config": str(params)}
        
        if self.use_tensorboard and self._tb_writer:
            self._tb_writer.add_hparams(params_dict, {})

    def log_model_graph(self, model: torch.nn.Module, input_sample: torch.Tensor) -> None:
        """
        Log model graph to TensorBoard.

        Args:
            model (torch.nn.Module): The model to visualize.
            input_sample (torch.Tensor): Sample input for tracing.
        """
        if self.use_tensorboard and self._tb_writer:
            try:
                self._tb_writer.add_graph(model, input_sample)
            except Exception as e:
                logger.warning(f"Failed to log model graph: {e}")

    def watch_model(self, model: torch.nn.Module, log_freq: int = 100) -> None:
        """
        Watch model gradients and parameters with Wandb.

        Args:
            model (torch.nn.Module): The model to watch.
            log_freq (int): Frequency of gradient logging. Defaults to 100.
        """
        if self.use_wandb and self._wandb_run:
            try:
                wandb.watch(model, log="all", log_freq=log_freq)
                logger.info(f"Model watched by Wandb (log_freq={log_freq})")
            except Exception as e:
                logger.warning(f"Failed to watch model: {e}")

    def log_gpu_memory(self, step: Optional[int] = None) -> None:
        """
        Log GPU memory usage.

        Args:
            step (Optional[int]): Global step number.
        """
        if not torch.cuda.is_available():
            return
        
        for i in range(torch.cuda.device_count()):
            allocated = torch.cuda.memory_allocated(i) / 1e9  # Convert to GB
            reserved = torch.cuda.memory_reserved(i) / 1e9
            
            metrics = {
                f"gpu_{i}/memory_allocated_gb": allocated,
                f"gpu_{i}/memory_reserved_gb": reserved,
            }
            
            if self.use_wandb and self._wandb_run:
                wandb.log(metrics, step=step)
            
            if self.use_tensorboard and self._tb_writer:
                for key, value in metrics.items():
                    self._tb_writer.add_scalar(key, value, global_step=step)

    def get_max_gpu_memory(self) -> Dict[str, float]:
        """
        Get peak GPU memory usage.

        Returns:
            Dict[str, float]: Dictionary with peak memory usage per GPU.
        """
        if not torch.cuda.is_available():
            return {}
        
        max_memory = {}
        for i in range(torch.cuda.device_count()):
            max_allocated = torch.cuda.max_memory_allocated(i) / 1e9
            max_memory[f"gpu_{i}_max_memory_gb"] = max_allocated
        
        return max_memory

    def save_artifact(self, local_path: Union[str, Path], artifact_type: str = "model") -> None:
        """
        Save file as Wandb artifact.

        Args:
            local_path (Union[str, Path]): Path to the file to save.
            artifact_type (str): Type of artifact. Defaults to "model".
        """
        if self.use_wandb and self._wandb_run:
            try:
                artifact = wandb.Artifact(
                    name=f"{self.experiment_name}_{artifact_type}",
                    type=artifact_type,
                )
                artifact.add_file(str(local_path))
                wandb.log_artifact(artifact)
                logger.info(f"Artifact saved: {local_path}")
            except Exception as e:
                logger.warning(f"Failed to save artifact: {e}")

    def finish(self) -> None:
        """Close all logging backends."""
        # Log final GPU memory statistics
        max_memory = self.get_max_gpu_memory()
        if max_memory:
            self.log_metrics(max_memory)
        
        if self.use_wandb and self._wandb_run:
            wandb.finish()
            logger.info("Wandb session finished")
        
        if self.use_tensorboard and self._tb_writer:
            self._tb_writer.close()
            logger.info("TensorBoard writer closed")


def get_logger(name: str, level: int = logging.INFO) -> logging.Logger:
    """
    Get a configured logger instance.

    Args:
        name (str): Logger name.
        level (int): Logging level. Defaults to logging.INFO.

    Returns:
        logging.Logger: Configured logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid duplicate handlers
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setLevel(level)
        
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    
    return logger


def setup_wandb(
    project: str = "construction-safety-vlm",
    name: Optional[str] = None,
    config: Optional[Dict[str, Any]] = None,
    tags: Optional[List] = None,
) -> Optional[Any]:
    """
    Setup Wandb for experiment tracking.

    Args:
        project (str): Wandb project name.
        name (Optional[str]): Experiment name.
        config (Optional[Dict[str, Any]]): Configuration dictionary.
        tags (Optional[List]): List of tags for the run.

    Returns:
        Optional[Any]: Wandb run object or None if Wandb not available.
    """
    if not WANDB_AVAILABLE:
        logger.warning("Wandb not available")
        return None
    
    return wandb.init(
        project=project,
        name=name,
        config=config,
        tags=tags,
    )
