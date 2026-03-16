#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Visualization utilities for evaluation results.

This module provides plotting functions for PR curves, confusion matrices,
and embedding visualizations.
"""

import logging
from pathlib import Path
from typing import List, Optional, Dict, Any, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    import matplotlib.patches as mpatches
    from matplotlib import rcParams
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False
    logging.warning("matplotlib not installed. Visualization disabled.")

try:
    import seaborn as sns
    SEABORN_AVAILABLE = True
except ImportError:
    SEABORN_AVAILABLE = False

logger = logging.getLogger(__name__)

# Configure matplotlib for Chinese characters
def configure_matplotlib_chinese():
    """Configure matplotlib to display Chinese characters."""
    if MATPLOTLIB_AVAILABLE:
        plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
        plt.rcParams['axes.unicode_minus'] = False


def plot_pr_curve(
    results_list: List[Dict[str, Any]],
    model_names: List[str],
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 8),
) -> Optional[Any]:
    """
    Plot Precision-Recall curves for multiple models.

    Args:
        results_list (List[Dict[str, Any]]): List of result dictionaries containing
            'precision' and 'recall' arrays.
        model_names (List[str]): Names for each model.
        save_path (Optional[Path]): Path to save the figure.
        figsize (Tuple[int, int]): Figure size.

    Returns:
        Optional[Any]: Matplotlib figure or None if unavailable.

    Example:
        >>> results = [
        ...     {"precision": [0.9, 0.85, 0.8], "recall": [0.5, 0.7, 0.9]},
        ...     {"precision": [0.85, 0.8, 0.75], "recall": [0.45, 0.65, 0.85]},
        ... ]
        >>> fig = plot_pr_curve(results, ["Model A", "Model B"], Path("pr_curve.png"))
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available")
        return None
    
    configure_matplotlib_chinese()
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(results_list)))
    
    for results, name, color in zip(results_list, model_names, colors):
        precision = results.get("precision", [])
        recall = results.get("recall", [])
        ap = results.get("average_precision", 0)
        
        ax.plot(
            recall,
            precision,
            color=color,
            linewidth=2,
            label=f"{name} (AP={ap:.3f})",
        )
    
    ax.set_xlabel("Recall", fontsize=12)
    ax.set_ylabel("Precision", fontsize=12)
    ax.set_title("Precision-Recall Curve", fontsize=14)
    ax.legend(loc="lower left")
    ax.grid(True, alpha=0.3)
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"PR curve saved to {save_path}")
    
    return fig


def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 8),
    normalize: bool = False,
) -> Optional[Any]:
    """
    Plot confusion matrix as a heatmap.

    Args:
        y_true (np.ndarray): Ground truth labels.
        y_pred (np.ndarray): Predicted labels.
        class_names (Optional[List[str]]): Names for each class.
        save_path (Optional[Path]): Path to save the figure.
        figsize (Tuple[int, int]): Figure size.
        normalize (bool): Whether to normalize the confusion matrix.

    Returns:
        Optional[Any]: Matplotlib figure or None.
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available")
        return None
    
    if not SEABORN_AVAILABLE:
        logger.warning("seaborn not available")
        return None
    
    configure_matplotlib_chinese()
    
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2%'
    else:
        fmt = 'd'
    
    if class_names is None:
        class_names = [str(i) for i in range(len(cm))]
    
    fig, ax = plt.subplots(figsize=figsize)
    
    sns.heatmap(
        cm,
        annot=True,
        fmt=fmt,
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        ax=ax,
    )
    
    ax.set_xlabel('Predicted Label', fontsize=12)
    ax.set_ylabel('True Label', fontsize=12)
    ax.set_title('Confusion Matrix', fontsize=14)
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Confusion matrix saved to {save_path}")
    
    return fig


def plot_tsne_embeddings(
    embeddings: np.ndarray,
    labels: Optional[np.ndarray] = None,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (12, 10),
    perplexity: float = 30.0,
    random_state: int = 42,
) -> Optional[Any]:
    """
    Plot t-SNE visualization of embeddings.

    Args:
        embeddings (np.ndarray): High-dimensional embeddings [N, D].
        labels (Optional[np.ndarray]): Labels for coloring [N].
        save_path (Optional[Path]): Path to save the figure.
        figsize (Tuple[int, int]): Figure size.
        perplexity (float): t-SNE perplexity parameter.
        random_state (int): Random seed.

    Returns:
        Optional[Any]: Matplotlib figure or None.
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available")
        return None
    
    try:
        from sklearn.manifold import TSNE
    except ImportError:
        logger.warning("scikit-learn not available for t-SNE")
        return None
    
    configure_matplotlib_chinese()
    
    # Perform t-SNE
    logger.info("Computing t-SNE...")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_state,
        n_iter=1000,
    )
    embeddings_2d = tsne.fit_transform(embeddings)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    if labels is not None:
        unique_labels = np.unique(labels)
        colors = plt.cm.tab10(np.linspace(0, 1, len(unique_labels)))
        
        for label, color in zip(unique_labels, colors):
            mask = labels == label
            ax.scatter(
                embeddings_2d[mask, 0],
                embeddings_2d[mask, 1],
                c=[color],
                label=f"Class {label}",
                alpha=0.6,
                s=50,
            )
        ax.legend()
    else:
        ax.scatter(
            embeddings_2d[:, 0],
            embeddings_2d[:, 1],
            alpha=0.6,
            s=50,
        )
    
    ax.set_xlabel('t-SNE Dimension 1', fontsize=12)
    ax.set_ylabel('t-SNE Dimension 2', fontsize=12)
    ax.set_title('t-SNE Embedding Visualization', fontsize=14)
    ax.grid(True, alpha=0.3)
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"t-SNE plot saved to {save_path}")
    
    return fig


def plot_training_curves(
    history: Dict[str, List[float]],
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (12, 5),
) -> Optional[Any]:
    """
    Plot training and validation curves.

    Args:
        history (Dict[str, List[float]]): Training history dictionary.
        save_path (Optional[Path]): Path to save the figure.
        figsize (Tuple[int, int]): Figure size.

    Returns:
        Optional[Any]: Matplotlib figure or None.
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available")
        return None
    
    configure_matplotlib_chinese()
    
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Loss curve
    if 'train_loss' in history or 'val_loss' in history:
        ax = axes[0]
        if 'train_loss' in history:
            ax.plot(history['train_loss'], label='Train Loss', linewidth=2)
        if 'val_loss' in history:
            ax.plot(history['val_loss'], label='Val Loss', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('Loss', fontsize=11)
        ax.set_title('Training Loss', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    # Accuracy curve
    if 'train_accuracy' in history or 'val_accuracy' in history:
        ax = axes[1]
        if 'train_accuracy' in history:
            ax.plot(history['train_accuracy'], label='Train Accuracy', linewidth=2)
        if 'val_accuracy' in history:
            ax.plot(history['val_accuracy'], label='Val Accuracy', linewidth=2)
        ax.set_xlabel('Epoch', fontsize=11)
        ax.set_ylabel('Accuracy', fontsize=11)
        ax.set_title('Training Accuracy', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Training curves saved to {save_path}")
    
    return fig


def plot_risk_distribution(
    risk_levels: np.ndarray,
    save_path: Optional[Path] = None,
    figsize: Tuple[int, int] = (10, 6),
) -> Optional[Any]:
    """
    Plot distribution of risk levels.

    Args:
        risk_levels (np.ndarray): Risk level assignments (0-4).
        save_path (Optional[Path]): Path to save the figure.
        figsize (Tuple[int, int]): Figure size.

    Returns:
        Optional[Any]: Matplotlib figure or None.
    """
    if not MATPLOTLIB_AVAILABLE:
        logger.warning("matplotlib not available")
        return None
    
    configure_matplotlib_chinese()
    
    risk_names = ['None', 'Low', 'Medium', 'High', 'Critical']
    colors = ['#28a745', '#17a2b8', '#ffc107', '#fd7e14', '#dc3545']
    
    counts = np.bincount(risk_levels, minlength=5)
    percentages = counts / len(risk_levels) * 100
    
    fig, ax = plt.subplots(figsize=figsize)
    
    bars = ax.bar(risk_names, counts, color=colors, edgecolor='black')
    
    # Add percentage labels
    for bar, pct in zip(bars, percentages):
        height = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            height,
            f'{int(height)}\n({pct:.1f}%)',
            ha='center',
            va='bottom',
            fontsize=10,
        )
    
    ax.set_xlabel('Risk Level', fontsize=12)
    ax.set_ylabel('Count', fontsize=12)
    ax.set_title('Risk Level Distribution', fontsize=14)
    ax.grid(True, alpha=0.3, axis='y')
    
    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches="tight")
        logger.info(f"Risk distribution saved to {save_path}")
    
    return fig


# Type hint fix
from typing import Union
