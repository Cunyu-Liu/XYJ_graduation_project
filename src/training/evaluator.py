#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Evaluation engine with comprehensive metrics and bootstrap confidence intervals.

This module provides evaluation capabilities including multi-label metrics,
statistical significance testing, and visualization generation.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple, Union
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

try:
    from sklearn.metrics import (
        accuracy_score, precision_score, recall_score, f1_score,
        roc_auc_score, average_precision_score,
        confusion_matrix, precision_recall_curve
    )
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    # Define placeholder functions
    def accuracy_score(y_true, y_pred): raise ImportError("sklearn is required")
    def precision_score(y_true, y_pred, average=None, zero_division=0): raise ImportError("sklearn is required")
    def recall_score(y_true, y_pred, average=None, zero_division=0): raise ImportError("sklearn is required")
    def f1_score(y_true, y_pred, average=None, zero_division=0): raise ImportError("sklearn is required")
    def roc_auc_score(y_true, y_score, **kwargs): raise ImportError("sklearn is required")
    def average_precision_score(y_true, y_score, **kwargs): raise ImportError("sklearn is required")
    def confusion_matrix(y_true, y_pred, **kwargs): raise ImportError("sklearn is required")
    def precision_recall_curve(y_true, y_score, **kwargs): raise ImportError("sklearn is required")

logger = logging.getLogger(__name__)


class Evaluator:
    """
    Comprehensive evaluation engine for construction safety models.
    
    This evaluator computes:
    - Classification metrics: Accuracy, Precision, Recall, F1
    - Ranking metrics: AUROC, Average Precision
    - Multi-label metrics for construction safety scenarios
    - Bootstrap confidence intervals for statistical validity
    
    Attributes:
        model (nn.Module): Model to evaluate.
        device (torch.device): Device for evaluation.
        num_classes (int): Number of classes.
    
    Example:
        >>> evaluator = Evaluator(model, num_classes=5)
        >>> results = evaluator.evaluate(test_loader)
        >>> evaluator.save_results(results, "results.json")
    """
    
    def __init__(
        self,
        model: nn.Module,
        num_classes: int = 5,
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the evaluator.

        Args:
            model (nn.Module): Model to evaluate.
            num_classes (int): Number of output classes.
            device (Optional[torch.device]): Device for evaluation.
        """
        self.model = model
        self.num_classes = num_classes
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        self.model.to(self.device)
        self.model.eval()
        
        logger.info(f"Evaluator initialized: num_classes={num_classes}")
    
    @torch.no_grad()
    def predict(
        self,
        dataloader: DataLoader,
        return_probabilities: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray]]:
        """
        Generate predictions for a dataset.

        Args:
            dataloader (DataLoader): Data loader for evaluation.
            return_probabilities (bool): Whether to return probability scores.

        Returns:
            Tuple containing:
                - predictions: Predicted class labels [N]
                - labels: Ground truth labels [N]
                - probabilities: Class probabilities [N, num_classes] (if requested)
        """
        all_preds = []
        all_labels = []
        all_probs = [] if return_probabilities else None
        
        for batch in dataloader:
            if isinstance(batch, (tuple, list)):
                features = batch[0].to(self.device)
                labels = batch[1]
            else:
                features = batch.to(self.device)
                labels = None
            
            outputs = self.model(features)
            
            # Handle tuple outputs (some models return multiple values)
            if isinstance(outputs, tuple):
                outputs = outputs[0]
            
            probs = torch.softmax(outputs, dim=-1)
            preds = outputs.argmax(dim=-1)
            
            all_preds.extend(preds.cpu().numpy())
            
            if labels is not None:
                all_labels.extend(labels.numpy())
            
            if return_probabilities:
                all_probs.extend(probs.cpu().numpy())
        
        predictions = np.array(all_preds)
        labels = np.array(all_labels) if all_labels else None
        probabilities = np.array(all_probs) if return_probabilities else None
        
        return predictions, labels, probabilities
    
    def compute_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        average: str = "weighted",
    ) -> Dict[str, float]:
        """
        Compute classification metrics.

        Args:
            y_true (np.ndarray): Ground truth labels.
            y_pred (np.ndarray): Predicted labels.
            y_prob (Optional[np.ndarray]): Predicted probabilities.
            average (str): Averaging method for multi-class metrics.

        Returns:
            Dict[str, float]: Dictionary of computed metrics.
        """
        metrics = {}
        
        # Basic classification metrics
        metrics["accuracy"] = accuracy_score(y_true, y_pred)
        metrics["precision"] = precision_score(y_true, y_pred, average=average, zero_division=0)
        metrics["recall"] = recall_score(y_true, y_pred, average=average, zero_division=0)
        metrics["f1"] = f1_score(y_true, y_pred, average=average, zero_division=0)
        
        # Per-class metrics
        precision_per_class = precision_score(y_true, y_pred, average=None, zero_division=0)
        recall_per_class = recall_score(y_true, y_pred, average=None, zero_division=0)
        f1_per_class = f1_score(y_true, y_pred, average=None, zero_division=0)
        
        for i, (p, r, f) in enumerate(zip(precision_per_class, recall_per_class, f1_per_class)):
            metrics[f"precision_class_{i}"] = p
            metrics[f"recall_class_{i}"] = r
            metrics[f"f1_class_{i}"] = f
        
        # ROC AUC (requires probabilities)
        if y_prob is not None:
            try:
                if self.num_classes == 2:
                    metrics["auroc"] = roc_auc_score(y_true, y_prob[:, 1])
                    metrics["average_precision"] = average_precision_score(y_true, y_prob[:, 1])
                else:
                    # Multi-class ROC AUC
                    metrics["auroc"] = roc_auc_score(
                        y_true, y_prob, multi_class="ovr", average=average
                    )
                    metrics["average_precision"] = average_precision_score(
                        y_true, y_prob, average=average
                    )
            except ValueError as e:
                logger.warning(f"Could not compute ROC AUC: {e}")
        
        return metrics
    
    def bootstrap_confidence_interval(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_prob: Optional[np.ndarray] = None,
        n_bootstrap: int = 1000,
        alpha: float = 0.05,
        random_state: int = 42,
    ) -> Dict[str, Dict[str, float]]:
        """
        Compute bootstrap confidence intervals for metrics.

        Args:
            y_true (np.ndarray): Ground truth labels.
            y_pred (np.ndarray): Predicted labels.
            y_prob (Optional[np.ndarray]): Predicted probabilities.
            n_bootstrap (int): Number of bootstrap samples.
            alpha (float): Significance level (e.g., 0.05 for 95% CI).
            random_state (int): Random seed for reproducibility.

        Returns:
            Dict[str, Dict[str, float]]: Metrics with confidence intervals.
                Format: {metric_name: {"mean": x, "ci_lower": y, "ci_upper": z}}
        """
        rng = np.random.RandomState(random_state)
        n_samples = len(y_true)
        
        # Store bootstrap metrics
        bootstrap_metrics = defaultdict(list)
        
        logger.info(f"Running {n_bootstrap} bootstrap iterations...")
        
        for i in range(n_bootstrap):
            # Resample with replacement
            indices = rng.randint(0, n_samples, n_samples)
            y_true_boot = y_true[indices]
            y_pred_boot = y_pred[indices]
            y_prob_boot = y_prob[indices] if y_prob is not None else None
            
            # Compute metrics
            metrics = self.compute_metrics(y_true_boot, y_pred_boot, y_prob_boot)
            
            for key, value in metrics.items():
                bootstrap_metrics[key].append(value)
        
        # Compute confidence intervals
        results = {}
        for key, values in bootstrap_metrics.items():
            values = np.array(values)
            mean = np.mean(values)
            ci_lower = np.percentile(values, 100 * alpha / 2)
            ci_upper = np.percentile(values, 100 * (1 - alpha / 2))
            
            results[key] = {
                "mean": float(mean),
                "std": float(np.std(values)),
                "ci_lower": float(ci_lower),
                "ci_upper": float(ci_upper),
                "ci_95": (float(ci_lower), float(ci_upper)),
            }
        
        return results
    
    def evaluate(
        self,
        dataloader: DataLoader,
        compute_ci: bool = True,
        n_bootstrap: int = 1000,
    ) -> Dict[str, Any]:
        """
        Comprehensive evaluation with metrics and confidence intervals.

        Args:
            dataloader (DataLoader): Data loader for evaluation.
            compute_ci (bool): Whether to compute confidence intervals.
            n_bootstrap (int): Number of bootstrap samples for CI.

        Returns:
            Dict[str, Any]: Comprehensive evaluation results.
        """
        logger.info("Generating predictions...")
        y_pred, y_true, y_prob = self.predict(dataloader, return_probabilities=True)
        
        if y_true is None:
            raise ValueError("Cannot evaluate without ground truth labels")
        
        logger.info("Computing metrics...")
        metrics = self.compute_metrics(y_true, y_pred, y_prob)
        
        results = {
            "metrics": metrics,
            "num_samples": len(y_true),
            "num_classes": self.num_classes,
        }
        
        # Bootstrap confidence intervals
        if compute_ci:
            logger.info("Computing confidence intervals...")
            ci_results = self.bootstrap_confidence_interval(
                y_true, y_pred, y_prob, n_bootstrap=n_bootstrap
            )
            results["confidence_intervals"] = ci_results
        
        # Confusion matrix
        cm = confusion_matrix(y_true, y_pred, labels=list(range(self.num_classes)))
        results["confusion_matrix"] = cm.tolist()
        
        # Per-class counts
        unique, counts = np.unique(y_true, return_counts=True)
        results["class_distribution"] = {
            int(k): int(v) for k, v in zip(unique, counts)
        }
        
        return results
    
    def save_results(
        self,
        results: Dict[str, Any],
        output_dir: Union[str, Path],
    ) -> None:
        """
        Save evaluation results to files.

        Args:
            results (Dict[str, Any]): Evaluation results dictionary.
            output_dir (Union[str, Path]): Directory to save results.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Save results as JSON
        results_file = output_dir / "results.json"
        with open(results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        
        logger.info(f"Results saved to {results_file}")
        
        # Save metrics as CSV for easy import to Excel/LaTeX
        if "confidence_intervals" in results:
            import csv
            csv_file = output_dir / "metrics.csv"
            with open(csv_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["Metric", "Mean", "Std", "CI_Lower", "CI_Upper"])
                for metric, values in results["confidence_intervals"].items():
                    writer.writerow([
                        metric,
                        f"{values['mean']:.4f}",
                        f"{values['std']:.4f}",
                        f"{values['ci_lower']:.4f}",
                        f"{values['ci_upper']:.4f}",
                    ])
            logger.info(f"Metrics CSV saved to {csv_file}")
    
    @staticmethod
    def compare_models(
        results_list: List[Dict[str, Any]],
        model_names: List[str],
    ) -> Dict[str, Any]:
        """
        Compare multiple model results.

        Args:
            results_list (List[Dict[str, Any]]): List of evaluation results.
            model_names (List[str]): Names corresponding to each result.

        Returns:
            Dict[str, Any]: Comparison results.
        """
        comparison = {
            "models": model_names,
            "metrics": {},
        }
        
        # Collect metrics
        all_metrics = set()
        for results in results_list:
            if "metrics" in results:
                all_metrics.update(results["metrics"].keys())
        
        # Compare each metric across models
        for metric in sorted(all_metrics):
            comparison["metrics"][metric] = {}
            for name, results in zip(model_names, results_list):
                if "metrics" in results and metric in results["metrics"]:
                    comparison["metrics"][metric][name] = results["metrics"][metric]
        
        # Determine best model per metric
        comparison["best_per_metric"] = {}
        for metric, values in comparison["metrics"].items():
            if values:
                # Assuming higher is better for most metrics
                # (except loss-like metrics which should be lower)
                if "loss" in metric.lower():
                    best_model = min(values, key=values.get)
                else:
                    best_model = max(values, key=values.get)
                comparison["best_per_metric"][metric] = best_model
        
        return comparison
