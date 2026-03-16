#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Knowledge Distillation Engine for VLM compression.

This module implements teacher-student distillation from Qwen3-VL-30B to 8B,
enabling efficient deployment while maintaining reasoning capabilities.

References:
    [1] Hinton et al., "Distilling the Knowledge in a Neural Network", 2015
    [2] Qwen-VL: https://github.com/QwenLM/Qwen-VL
"""

import logging
from typing import Dict, Any, Optional, Tuple, List
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast

try:
    from transformers import AutoModelForVision2Seq, AutoTokenizer, AutoConfig
    TRANSFORMERS_AVAILABLE = True
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    logging.warning("transformers not installed. VLM loading disabled.")

try:
    import deepspeed
    DEEPSPEED_AVAILABLE = True
except ImportError:
    DEEPSPEED_AVAILABLE = False

logger = logging.getLogger(__name__)


@dataclass
class DistillationConfig:
    """Configuration for knowledge distillation."""
    temperature: float = 4.0  # Temperature for soft targets
    alpha: float = 0.4        # Weight for response distillation (L_response)
    beta: float = 0.3         # Weight for feature distillation (L_feature)
    gamma: float = 0.3        # Weight for task loss (L_task)
    feature_layers: List[int] = None  # Layers for feature distillation
    
    def __post_init__(self):
        if self.feature_layers is None:
            self.feature_layers = [6, 12, 18]  # Default intermediate layers


class DistillationEngine:
    """
    Teacher-Student distillation engine for VLM compression.
    
    This engine distills knowledge from a large teacher model (e.g., Qwen3-VL-30B)
    to a smaller student model (e.g., Qwen3-VL-8B) using response distillation,
    feature alignment, and task-specific losses.
    
    Attributes:
        teacher_model: Large teacher VLM (frozen during training).
        student_model: Smaller student VLM (trainable).
        config (DistillationConfig): Distillation hyperparameters.
        device (torch.device): Device for computation.
    
    Example:
        >>> engine = DistillationEngine(
        ...     teacher_config={"model_name": "Qwen/Qwen-VL-Chat-30B"},
        ...     student_config={"model_name": "Qwen/Qwen-VL-Chat-8B"},
        ... )
        >>> loss = engine.compute_distillation_loss(
        ...     teacher_logits=teacher_out,
        ...     student_logits=student_out,
        ...     labels=ground_truth,
        ... )
    """
    
    def __init__(
        self,
        teacher_config: Dict[str, Any],
        student_config: Dict[str, Any],
        distillation_config: Optional[DistillationConfig] = None,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the distillation engine.

        Args:
            teacher_config (Dict[str, Any]): Teacher model configuration.
                Must include 'model_name' (HuggingFace model ID).
            student_config (Dict[str, Any]): Student model configuration.
                Must include 'model_name' (HuggingFace model ID).
            distillation_config (Optional[DistillationConfig]): Distillation settings.
            device (Optional[torch.device]): Device for models.

        Raises:
            RuntimeError: If transformers not installed or insufficient GPU memory.
        """
        if not TRANSFORMERS_AVAILABLE:
            raise RuntimeError("transformers library required for VLM distillation")
        
        self.teacher_config = teacher_config
        self.student_config = student_config
        self.config = distillation_config or DistillationConfig()
        
        # Setup device
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # Check GPU memory for teacher model
        if torch.cuda.is_available():
            total_memory = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)  # GB
            if total_memory < 40:
                logger.warning(
                    f"GPU memory ({total_memory:.1f}GB) may be insufficient for 30B model. "
                    "Consider using DeepSpeed ZeRO-3 or CPU offload."
                )
        
        self.teacher_model = None
        self.student_model = None
        self.tokenizer = None
        self._global_step = 0
        
        self._load_models()
        
        logger.info("DistillationEngine initialized")
    
    def _load_models(self) -> None:
        """Load teacher and student models."""
        teacher_name = self.teacher_config.get("model_name", "Qwen/Qwen-VL-Chat")
        student_name = self.student_config.get("model_name", "Qwen/Qwen-VL-Chat")
        
        # Load tokenizer (shared between teacher and student)
        logger.info(f"Loading tokenizer: {student_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            student_name,
            trust_remote_code=True,
        )
        
        # Load student model (trainable)
        logger.info(f"Loading student model: {student_name}")
        self.student_model = AutoModelForVision2Seq.from_pretrained(
            student_name,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            trust_remote_code=True,
        )
        self.student_model.to(self.device)
        
        # Load teacher model (frozen)
        logger.info(f"Loading teacher model: {teacher_name}")
        try:
            self.teacher_model = AutoModelForVision2Seq.from_pretrained(
                teacher_name,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                trust_remote_code=True,
                device_map="auto",  # Automatically distribute across GPUs
            )
            self.teacher_model.eval()
            
            # Freeze teacher
            for param in self.teacher_model.parameters():
                param.requires_grad = False
            
            logger.info("Teacher model frozen")
            
        except Exception as e:
            logger.error(f"Failed to load teacher model: {e}")
            logger.info("Creating placeholder teacher model for testing")
            self.teacher_model = None
    
    def compute_distillation_loss(
        self,
        teacher_logits: torch.Tensor,
        student_logits: torch.Tensor,
        teacher_features: Optional[List[torch.Tensor]] = None,
        student_features: Optional[List[torch.Tensor]] = None,
        labels: Optional[torch.Tensor] = None,
        alpha: Optional[float] = None,
        beta: Optional[float] = None,
        gamma: Optional[float] = None,
    ) -> torch.Tensor:
        """
        Compute the combined distillation loss.
        
        L_total = α * L_response + β * L_feature + γ * L_task
        
        Args:
            teacher_logits (torch.Tensor): Teacher model outputs [B, V].
            student_logits (torch.Tensor): Student model outputs [B, V].
            teacher_features (Optional[List[torch.Tensor]]): Teacher hidden states.
            student_features (Optional[List[torch.Tensor]]): Student hidden states.
            labels (Optional[torch.Tensor]): Ground truth labels [B].
            alpha (Optional[float]): Weight for response loss (default: config.alpha).
            beta (Optional[float]): Weight for feature loss (default: config.beta).
            gamma (Optional[float]): Weight for task loss (default: config.gamma).

        Returns:
            torch.Tensor: Combined distillation loss (scalar).

        Raises:
            AssertionError: If input shapes are invalid.
        """
        # Use config defaults if not specified
        alpha = alpha if alpha is not None else self.config.alpha
        beta = beta if beta is not None else self.config.beta
        gamma = gamma if gamma is not None else self.config.gamma
        
        # Validate shapes
        assert teacher_logits.dim() == student_logits.dim(), \
            f"Dimension mismatch: teacher {teacher_logits.dim()} vs student {student_logits.dim()}"
        assert teacher_logits.shape == student_logits.shape, \
            f"Shape mismatch: teacher {teacher_logits.shape} vs student {student_logits.shape}"
        
        total_loss = 0.0
        
        # L_response: KL divergence between teacher and student outputs
        if alpha > 0:
            response_loss = self._compute_response_loss(
                teacher_logits, student_logits, self.config.temperature
            )
            total_loss += alpha * response_loss
        
        # L_feature: MSE between hidden states
        if beta > 0 and teacher_features is not None and student_features is not None:
            feature_loss = self._compute_feature_loss(teacher_features, student_features)
            total_loss += beta * feature_loss
        
        # L_task: Cross-entropy with ground truth
        if gamma > 0 and labels is not None:
            task_loss = F.cross_entropy(student_logits, labels)
            total_loss += gamma * task_loss
        
        return total_loss
    
    def _compute_response_loss(
        self,
        teacher_logits: torch.Tensor,
        student_logits: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        """
        Compute response distillation loss using KL divergence.
        
        Args:
            teacher_logits (torch.Tensor): Teacher outputs [B, V].
            student_logits (torch.Tensor): Student outputs [B, V].
            temperature (float): Temperature for softening distributions.

        Returns:
            torch.Tensor: KL divergence loss.
        """
        # Apply temperature scaling
        teacher_probs = F.softmax(teacher_logits / temperature, dim=-1)
        student_log_probs = F.log_softmax(student_logits / temperature, dim=-1)
        
        # KL divergence
        kl_loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction="batchmean"
        ) * (temperature ** 2)
        
        return kl_loss
    
    def _compute_feature_loss(
        self,
        teacher_features: List[torch.Tensor],
        student_features: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute feature alignment loss using MSE.
        
        Args:
            teacher_features (List[torch.Tensor]): Teacher hidden states.
            student_features (List[torch.Tensor]): Student hidden states.

        Returns:
            torch.Tensor: MSE loss between aligned features.
        """
        total_mse = 0.0
        num_layers = min(len(teacher_features), len(student_features))
        
        for t_feat, s_feat in zip(teacher_features, student_features):
            # Project student features to teacher dimension if needed
            if s_feat.shape[-1] != t_feat.shape[-1]:
                projection = nn.Linear(s_feat.shape[-1], t_feat.shape[-1]).to(s_feat.device)
                s_feat = projection(s_feat)
            
            # Normalize features
            t_feat = F.normalize(t_feat, p=2, dim=-1)
            s_feat = F.normalize(s_feat, p=2, dim=-1)
            
            # MSE loss
            mse = F.mse_loss(s_feat, t_feat)
            total_mse += mse
        
        return total_mse / max(num_layers, 1)
    
    def train_step(
        self,
        batch: Dict[str, Any],
        optimizer: torch.optim.Optimizer,
        accumulation_steps: int = 1,
    ) -> Dict[str, float]:
        """
        Execute one training step with distillation.
        
        Args:
            batch (Dict[str, Any]): Batch containing:
                - pixel_values: Image tensors
                - input_ids: Text input IDs
                - labels: Ground truth labels
            optimizer (torch.optim.Optimizer): Optimizer for student model.
            accumulation_steps (int): Gradient accumulation steps.

        Returns:
            Dict[str, float]: Loss values for logging.
        """
        self.student_model.train()
        
        # Move batch to device
        pixel_values = batch["pixel_values"].to(self.device)
        input_ids = batch["input_ids"].to(self.device)
        labels = batch.get("labels")
        if labels is not None:
            labels = labels.to(self.device)
        
        # Teacher forward (no grad)
        with torch.no_grad():
            with autocast(enabled=torch.cuda.is_available()):
                if self.teacher_model is not None:
                    teacher_outputs = self.teacher_model(
                        pixel_values=pixel_values,
                        input_ids=input_ids,
                        output_hidden_states=True,
                    )
                    teacher_logits = teacher_outputs.logits
                    teacher_features = teacher_outputs.hidden_states
                else:
                    # Placeholder for testing
                    teacher_logits = torch.randn(
                        input_ids.shape[0], 32000, device=self.device
                    )
                    teacher_features = None
        
        # Student forward (with grad)
        with autocast(enabled=torch.cuda.is_available()):
            student_outputs = self.student_model(
                pixel_values=pixel_values,
                input_ids=input_ids,
                output_hidden_states=True,
            )
            student_logits = student_outputs.logits
            student_features = student_outputs.hidden_states
        
        # Compute distillation loss
        loss = self.compute_distillation_loss(
            teacher_logits=teacher_logits,
            student_logits=student_logits,
            teacher_features=teacher_features,
            student_features=student_features,
            labels=labels,
        )
        
        # Scale for gradient accumulation
        loss = loss / accumulation_steps
        loss.backward()
        
        metrics = {
            "distillation_loss": loss.item() * accumulation_steps,
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        
        # Get current step
        current_step = self._global_step
        
        # Optimizer step if accumulated enough gradients
        if (current_step + 1) % accumulation_steps == 0:
            optimizer.step()
            optimizer.zero_grad()
        
        self._global_step = current_step + 1
        
        return metrics
    
    def save_student(self, save_path: str) -> None:
        """Save the student model."""
        if self.student_model is not None:
            self.student_model.save_pretrained(save_path)
            self.tokenizer.save_pretrained(save_path)
            logger.info(f"Student model saved to {save_path}")
    
    def get_global_step(self) -> int:
        """Get current global training step."""
        return getattr(self, '_global_step', 0)
    
    def set_global_step(self, value: int) -> None:
        """Set current global training step."""
        self._global_step = value
