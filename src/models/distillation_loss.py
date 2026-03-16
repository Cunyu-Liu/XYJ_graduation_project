#!/usr/bin/env python3
"""
蒸馏损失函数 - 支持CoT Loss

实现三合一损失：
- Soft Label Loss (KL散度)
- CoT Loss (思维链对齐)
- Hard Label Loss (标准CE)

权重配置: α=0.4, β=0.3, γ=0.3
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, List
from dataclasses import dataclass


@dataclass
class DistillationLossConfig:
    """蒸馏损失配置"""
    alpha: float = 0.4       # Soft Label权重 (KL散度)
    beta: float = 0.3        # CoT Loss权重 (思维链对齐)
    gamma: float = 0.3       # Hard Label权重 (标准CE)
    temperature: float = 4.0 # 温度参数
    cot_token_weight: float = 1.0  # CoT token权重


class CoTLoss(nn.Module):
    """
    CoT (Chain-of-Thought) Loss
    
    对齐教师模型和学生模型的思维链生成
    """
    
    def __init__(self, weight: float = 1.0, ignore_index: int = -100):
        super().__init__()
        self.weight = weight
        self.ignore_index = ignore_index
    
    def forward(
        self,
        student_logits: torch.Tensor,  # [batch, seq_len, vocab_size]
        teacher_cot_tokens: torch.Tensor,  # [batch, seq_len] 教师的CoT token IDs
        cot_mask: Optional[torch.Tensor] = None,  # [batch, seq_len] CoT区域掩码
    ) -> torch.Tensor:
        """
        计算CoT Loss
        
        Args:
            student_logits: 学生模型的输出logits
            teacher_cot_tokens: 教师模型生成的CoT token IDs
            cot_mask: CoT区域的掩码（只计算CoT部分的loss）
            
        Returns:
            CoT Loss
        """
        batch_size, seq_len, vocab_size = student_logits.shape
        
        # 重塑为2D进行交叉熵计算
        student_logits_flat = student_logits.view(-1, vocab_size)
        teacher_cot_flat = teacher_cot_tokens.view(-1)
        
        # 计算交叉熵
        loss = F.cross_entropy(
            student_logits_flat,
            teacher_cot_flat,
            ignore_index=self.ignore_index,
            reduction='none'
        )
        
        # 应用CoT掩码
        if cot_mask is not None:
            cot_mask_flat = cot_mask.view(-1).float()
            loss = loss * cot_mask_flat
            # 只对掩码区域求平均
            loss = loss.sum() / (cot_mask_flat.sum() + 1e-8)
        else:
            loss = loss.mean()
        
        return loss * self.weight


class DistillationLoss(nn.Module):
    """
    蒸馏训练总损失
    
    L_total = α * L_soft + β * L_cot + γ * L_hard
    """
    
    def __init__(self, config: Optional[DistillationLossConfig] = None):
        super().__init__()
        self.config = config or DistillationLossConfig()
        self.cot_loss_fn = CoTLoss(weight=self.config.cot_token_weight)
    
    def forward(
        self,
        student_logits: torch.Tensor,      # [batch, vocab_size]
        teacher_logits: torch.Tensor,      # [batch, vocab_size]
        labels: torch.Tensor,              # [batch] 硬标签
        teacher_cot_tokens: Optional[torch.Tensor] = None,  # [batch, seq_len]
        cot_mask: Optional[torch.Tensor] = None,            # [batch, seq_len]
        student_cot_logits: Optional[torch.Tensor] = None,  # [batch, seq_len, vocab]
    ) -> Dict[str, torch.Tensor]:
        """
        计算蒸馏损失
        
        Args:
            student_logits: 学生模型输出logits（用于分类）
            teacher_logits: 教师模型输出logits（软标签）
            labels: 真实硬标签
            teacher_cot_tokens: 教师生成的CoT tokens
            cot_mask: CoT区域掩码
            student_cot_logits: 学生模型的CoT生成logits
            
        Returns:
            包含各项损失的字典
        """
        losses = {}
        total_loss = 0.0
        
        # 1. Soft Label Loss (KL散度)
        if self.config.alpha > 0:
            soft_loss = self._compute_soft_label_loss(
                student_logits, 
                teacher_logits, 
                self.config.temperature
            )
            losses['soft_label'] = soft_loss
            total_loss += self.config.alpha * soft_loss
        
        # 2. CoT Loss (思维链对齐)
        if self.config.beta > 0 and teacher_cot_tokens is not None and student_cot_logits is not None:
            cot_loss = self.cot_loss_fn(student_cot_logits, teacher_cot_tokens, cot_mask)
            losses['cot'] = cot_loss
            total_loss += self.config.beta * cot_loss
        
        # 3. Hard Label Loss (标准CE)
        if self.config.gamma > 0 and labels is not None:
            hard_loss = F.cross_entropy(student_logits, labels)
            losses['hard_label'] = hard_loss
            total_loss += self.config.gamma * hard_loss
        
        losses['total'] = total_loss
        return losses
    
    def _compute_soft_label_loss(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        temperature: float,
    ) -> torch.Tensor:
        """计算软标签损失 (KL散度)"""
        T = temperature
        
        # 软标签
        teacher_probs = F.softmax(teacher_logits / T, dim=-1)
        student_log_probs = F.log_softmax(student_logits / T, dim=-1)
        
        # KL散度
        kl_loss = F.kl_div(
            student_log_probs,
            teacher_probs,
            reduction='batchmean'
        ) * (T ** 2)
        
        return kl_loss


class FeatureAlignmentLoss(nn.Module):
    """特征对齐损失 (中间层特征MSE)"""
    
    def __init__(self, layer_weights: Optional[List[float]] = None):
        super().__init__()
        self.layer_weights = layer_weights
    
    def forward(
        self,
        student_features: List[torch.Tensor],
        teacher_features: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        计算特征对齐损失
        
        Args:
            student_features: 学生模型中间层特征列表
            teacher_features: 教师模型中间层特征列表
            
        Returns:
            MSE损失
        """
        total_loss = 0.0
        
        for i, (s_feat, t_feat) in enumerate(zip(student_features, teacher_features)):
            # 如果维度不匹配，进行投影
            if s_feat.shape != t_feat.shape:
                # 简单平均池化到相同维度
                s_feat = F.adaptive_avg_pool1d(
                    s_feat.transpose(1, 2), 
                    t_feat.size(1)
                ).transpose(1, 2)
            
            mse = F.mse_loss(s_feat, t_feat)
            
            # 应用层权重
            if self.layer_weights and i < len(self.layer_weights):
                mse = mse * self.layer_weights[i]
            
            total_loss += mse
        
        return total_loss / len(student_features)


def create_distillation_loss(config_dict: Optional[Dict] = None):
    """
    创建蒸馏损失函数的工厂函数
    
    Args:
        config_dict: 配置字典，包含alpha, beta, gamma, temperature等
        
    Returns:
        DistillationLoss实例
    """
    if config_dict is None:
        config = DistillationLossConfig()
    else:
        config = DistillationLossConfig(
            alpha=config_dict.get('alpha', 0.4),
            beta=config_dict.get('beta', 0.3),
            gamma=config_dict.get('gamma', 0.3),
            temperature=config_dict.get('temperature', 4.0),
            cot_token_weight=config_dict.get('cot_token_weight', 1.0),
        )
    
    return DistillationLoss(config)


# ========== 测试代码 ==========

if __name__ == "__main__":
    print("="*60)
    print("蒸馏损失函数测试")
    print("="*60)
    
    # 创建损失函数
    loss_fn = DistillationLoss()
    
    # 模拟数据
    batch_size = 4
    vocab_size = 1000
    seq_len = 50
    
    student_logits = torch.randn(batch_size, vocab_size)
    teacher_logits = torch.randn(batch_size, vocab_size)
    labels = torch.randint(0, vocab_size, (batch_size,))
    
    # 模拟CoT数据
    student_cot_logits = torch.randn(batch_size, seq_len, vocab_size)
    teacher_cot_tokens = torch.randint(0, vocab_size, (batch_size, seq_len))
    cot_mask = torch.ones(batch_size, seq_len)
    cot_mask[:, 25:] = 0  # 只有前25个token是CoT
    
    # 计算损失
    losses = loss_fn(
        student_logits=student_logits,
        teacher_logits=teacher_logits,
        labels=labels,
        teacher_cot_tokens=teacher_cot_tokens,
        cot_mask=cot_mask,
        student_cot_logits=student_cot_logits,
    )
    
    print("\n损失分解:")
    for name, value in losses.items():
        print(f"  {name}: {value.item():.4f}")
    
    print("\n" + "="*60)
    print("✓ 测试通过!")
    print("="*60)
