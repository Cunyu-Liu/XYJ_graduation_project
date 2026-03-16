#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation metrics for construction safety VLM.

This module provides detection metrics, risk classification metrics,
explainability metrics, and efficiency metrics.
"""

import time
import logging
from typing import List, Dict, Any, Optional, Tuple, Callable, Union

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

try:
    import matplotlib.pyplot as plt
    import seaborn as sns
    MATPLOTLIB_AVAILABLE = True
except ImportError:
    MATPLOTLIB_AVAILABLE = False

logger = logging.getLogger(__name__)


def calculate_map(
    pred_boxes: List[np.ndarray],
    gt_boxes: List[np.ndarray],
    iou_thresholds: List[float] = [0.5, 0.75],
) -> Dict[str, float]:
    """
    Calculate mean Average Precision for object detection.

    Args:
        pred_boxes (List[np.ndarray]): Predicted bounding boxes per image.
            Each array has shape [N, 5] with (x1, y1, x2, y2, score).
        gt_boxes (List[np.ndarray]): Ground truth boxes per image.
            Each array has shape [M, 4] with (x1, y1, x2, y2).
        iou_thresholds (List[float]): IoU thresholds for evaluation.

    Returns:
        Dict[str, float]: mAP at each IoU threshold.

    Example:
        >>> pred = [np.array([[10, 10, 50, 50, 0.9]])]  # [x1, y1, x2, y2, conf]
        >>> gt = [np.array([[12, 12, 48, 48]])]  # [x1, y1, x2, y2]
        >>> results = calculate_map(pred, gt)
        >>> print(f"mAP@0.5: {results['map@0.5']:.3f}")
    """
    def compute_iou(box1: np.ndarray, box2: np.ndarray) -> float:
        """Compute IoU between two boxes."""
        x1 = max(box1[0], box2[0])
        y1 = max(box1[1], box2[1])
        x2 = min(box1[2], box2[2])
        y2 = min(box1[3], box2[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        union_area = box1_area + box2_area - inter_area
        
        return inter_area / union_area if union_area > 0 else 0
    
    def compute_ap(recalls: np.ndarray, precisions: np.ndarray) -> float:
        """Compute Average Precision using all-point interpolation."""
        # Append sentinel values
        recalls = np.concatenate(([0.0], recalls, [1.0]))
        precisions = np.concatenate(([0.0], precisions, [0.0]))
        
        # Compute precision envelope
        for i in range(len(precisions) - 1, 0, -1):
            precisions[i - 1] = max(precisions[i - 1], precisions[i])
        
        # Compute AP
        indices = np.where(recalls[1:] != recalls[:-1])[0]
        ap = np.sum((recalls[indices + 1] - recalls[indices]) * precisions[indices + 1])
        
        return ap
    
    results = {}
    
    for iou_thresh in iou_thresholds:
        aps = []
        
        for pred, gt in zip(pred_boxes, gt_boxes):
            if len(pred) == 0:
                continue
            
            if len(gt) == 0:
                continue
            
            # Sort predictions by confidence
            sorted_indices = np.argsort(-pred[:, 4])
            pred_sorted = pred[sorted_indices]
            
            # Match predictions to ground truth
            tp = np.zeros(len(pred_sorted))
            fp = np.zeros(len(pred_sorted))
            
            matched = np.zeros(len(gt), dtype=bool)
            
            for i, p_box in enumerate(pred_sorted):
                best_iou = 0
                best_gt_idx = -1
                
                for j, g_box in enumerate(gt):
                    if matched[j]:
                        continue
                    
                    iou = compute_iou(p_box[:4], g_box[:4])
                    if iou > best_iou:
                        best_iou = iou
                        best_gt_idx = j
                
                if best_iou >= iou_thresh and best_gt_idx >= 0:
                    tp[i] = 1
                    matched[best_gt_idx] = True
                else:
                    fp[i] = 1
            
            # Compute precision and recall
            tp_cumsum = np.cumsum(tp)
            fp_cumsum = np.cumsum(fp)
            
            recalls = tp_cumsum / len(gt)
            precisions = tp_cumsum / (tp_cumsum + fp_cumsum + 1e-10)
            
            ap = compute_ap(recalls, precisions)
            aps.append(ap)
        
        key = f"map@{iou_thresh}"
        results[key] = np.mean(aps) if aps else 0.0
    
    # Mean across all thresholds
    results["map"] = np.mean([results[f"map@{t}"] for t in iou_thresholds])
    
    return results


def accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """
    Calculate accuracy.

    Args:
        y_true (np.ndarray): Ground truth labels.
        y_pred (np.ndarray): Predicted labels.

    Returns:
        float: Accuracy score.
    """
    return accuracy_score(y_true, y_pred)


def precision_recall_f1(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    average: str = "weighted",
) -> Tuple[float, float, float]:
    """
    Calculate precision, recall, and F1 score.

    Args:
        y_true (np.ndarray): Ground truth labels.
        y_pred (np.ndarray): Predicted labels.
        average (str): Averaging method ('micro', 'macro', 'weighted').

    Returns:
        Tuple[float, float, float]: (precision, recall, f1)
    """
    precision = precision_score(y_true, y_pred, average=average, zero_division=0)
    recall = recall_score(y_true, y_pred, average=average, zero_division=0)
    f1 = f1_score(y_true, y_pred, average=average, zero_division=0)
    
    return precision, recall, f1


def auroc(
    y_true: np.ndarray,
    y_score: np.ndarray,
    multi_class: str = "raise",
) -> float:
    """
    Calculate Area Under ROC Curve.

    Args:
        y_true (np.ndarray): Ground truth labels.
        y_score (np.ndarray): Predicted probabilities.
        multi_class (str): Multi-class strategy ('ovr', 'ovo', 'raise').

    Returns:
        float: AUROC score.
    """
    try:
        if multi_class == "raise":
            return roc_auc_score(y_true, y_score)
        else:
            return roc_auc_score(y_true, y_score, multi_class=multi_class, average="weighted")
    except ValueError:
        return 0.0


def average_precision(
    y_true: np.ndarray,
    y_score: np.ndarray,
) -> float:
    """
    Calculate Average Precision.

    Args:
        y_true (np.ndarray): Ground truth labels.
        y_score (np.ndarray): Predicted probabilities.

    Returns:
        float: Average precision score.
    """
    try:
        return average_precision_score(y_true, y_score)
    except ValueError:
        return 0.0


def hallucination_rate(
    citations: List[Dict[str, Any]],
    valid_regulations: List[str],
) -> float:
    """
    Calculate hallucination rate for regulation citations.

    Args:
        citations (List[Dict[str, Any]]): List of cited regulations.
        valid_regulations (List[str]): List of valid regulation IDs.

    Returns:
        float: Hallucination rate (0.0 = no hallucination, 1.0 = all hallucinated).

    Example:
        >>> citations = [{"id": "JGJ80-2016-4.1.1"}, {"id": "INVALID-001"}]
        >>> valid = ["JGJ80-2016-4.1.1", "JGJ80-2016-4.1.2"]
        >>> rate = hallucination_rate(citations, valid)
        >>> print(f"Hallucination rate: {rate:.2%}")
    """
    if not citations:
        return 0.0
    
    hallucinated = 0
    for citation in citations:
        citation_id = citation.get("id", citation.get("regulation_id", ""))
        if citation_id not in valid_regulations:
            hallucinated += 1
    
    return hallucinated / len(citations)


def inference_latency(
    model: nn.Module,
    input_shape: Tuple[int, ...],
    device: Optional[torch.device] = None,
    n_runs: int = 100,
    warmup: int = 10,
) -> Dict[str, float]:
    """
    Measure inference latency and throughput.

    Args:
        model (nn.Module): Model to benchmark.
        input_shape (Tuple[int, ...]): Input tensor shape (without batch dim).
        device (Optional[torch.device]): Device for inference.
        n_runs (int): Number of inference runs.
        warmup (int): Number of warmup runs.

    Returns:
        Dict[str, float]: Latency statistics including:
            - mean_latency_ms: Average latency in milliseconds
            - std_latency_ms: Standard deviation
            - min_latency_ms: Minimum latency
            - max_latency_ms: Maximum latency
            - p50_latency_ms: 50th percentile (median)
            - p95_latency_ms: 95th percentile
            - p99_latency_ms: 99th percentile
            - throughput_fps: Frames per second

    Example:
        >>> stats = inference_latency(model, (3, 224, 224), n_runs=100)
        >>> print(f"Mean latency: {stats['mean_latency_ms']:.2f} ms")
        >>> print(f"Throughput: {stats['throughput_fps']:.1f} FPS")
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    model.to(device)
    model.eval()
    
    # Create dummy input
    dummy_input = torch.randn(1, *input_shape).to(device)
    
    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(dummy_input)
    
    if torch.cuda.is_available():
        torch.cuda.synchronize()
    
    # Measure
    latencies = []
    with torch.no_grad():
        for _ in range(n_runs):
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            start = time.perf_counter()
            _ = model(dummy_input)
            
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            
            end = time.perf_counter()
            latencies.append((end - start) * 1000)  # Convert to ms
    
    latencies = np.array(latencies)
    
    return {
        "mean_latency_ms": float(np.mean(latencies)),
        "std_latency_ms": float(np.std(latencies)),
        "min_latency_ms": float(np.min(latencies)),
        "max_latency_ms": float(np.max(latencies)),
        "p50_latency_ms": float(np.percentile(latencies, 50)),
        "p95_latency_ms": float(np.percentile(latencies, 95)),
        "p99_latency_ms": float(np.percentile(latencies, 99)),
        "throughput_fps": float(1000.0 / np.mean(latencies)),
    }


def bootstrap_confidence_interval(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    metric_fn: Callable = accuracy,
    n_bootstrap: int = 1000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> Tuple[float, float, float]:
    """
    Compute bootstrap confidence interval for a metric.

    Args:
        y_true (np.ndarray): Ground truth labels.
        y_pred (np.ndarray): Predicted labels.
        metric_fn (Callable): Function to compute metric.
        n_bootstrap (int): Number of bootstrap samples.
        confidence (float): Confidence level (e.g., 0.95 for 95%).
        random_state (int): Random seed.

    Returns:
        Tuple[float, float, float]: (mean, ci_lower, ci_upper)
    """
    rng = np.random.RandomState(random_state)
    n_samples = len(y_true)
    
    bootstrap_scores = []
    
    for _ in range(n_bootstrap):
        indices = rng.randint(0, n_samples, n_samples)
        y_true_boot = y_true[indices]
        y_pred_boot = y_pred[indices]
        
        score = metric_fn(y_true_boot, y_pred_boot)
        bootstrap_scores.append(score)
    
    bootstrap_scores = np.array(bootstrap_scores)
    
    mean = np.mean(bootstrap_scores)
    alpha = 1 - confidence
    ci_lower = np.percentile(bootstrap_scores, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_scores, 100 * (1 - alpha / 2))
    
    return mean, ci_lower, ci_upper


# Type hint fix
from typing import Union
