#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Benchmark system for comprehensive model evaluation.

This module implements the three-dimensional validation framework:
1. Accuracy validation against baselines
2. Ablation studies for component analysis
3. Edge deployment performance testing

References:
    [1] Guo et al., "Construction Safety VLM Benchmark", 2024
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Any, Optional, Tuple
from datetime import datetime
from dataclasses import dataclass, field, asdict

import numpy as np
import torch

from .metrics import (
    calculate_map,
    accuracy,
    precision_recall_f1,
    auroc,
    inference_latency,
)
from .statistical_test import paired_t_test

logger = logging.getLogger(__name__)


@dataclass
class BenchmarkResult:
    """Container for benchmark results."""
    model_name: str
    config_name: str
    timestamp: str
    metrics: Dict[str, float] = field(default_factory=dict)
    confidence_intervals: Dict[str, Tuple[float, float]] = field(default_factory=dict)
    inference_stats: Dict[str, Any] = field(default_factory=dict)
    git_commit: str = ""
    environment: Dict[str, Any] = field(default_factory=dict)
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert to dictionary."""
        return asdict(self)


class SafetyBenchmark:
    """
    Comprehensive benchmark system for construction safety VLM.
    
    This class orchestrates full benchmark suites including:
    - Baseline comparisons (YOLOv8, GPT-4V, Qwen-VL)
    - Ablation studies (w/o distillation, w/o RAG, etc.)
    - Edge deployment validation (latency, memory)
    
    Attributes:
        output_dir (Path): Directory for saving benchmark results.
        device (torch.device): Device for evaluation.
    
    Example:
        >>> benchmark = SafetyBenchmark(output_dir="./results")
        >>> results = benchmark.run_full_benchmark(
        ...     model=model,
        ...     test_loader=test_loader,
        ...     config_name="full_model"
        ... )
    """
    
    # Baseline model configurations
    BASELINES = {
        "yolo_only": {
            "name": "YOLOv8-only",
            "description": "Pure object detection without VLM reasoning",
            "has_reasoning": False,
        },
        "gpt4v": {
            "name": "GPT-4V",
            "description": "GPT-4 Vision direct inference",
            "has_reasoning": True,
        },
        "qwen_vl": {
            "name": "Qwen-VL",
            "description": "Qwen-VL base model",
            "has_reasoning": True,
        },
    }
    
    def __init__(
        self,
        output_dir: Union[str, Path],
        device: Optional[torch.device] = None,
    ):
        """
        Initialize the benchmark system.

        Args:
            output_dir (Union[str, Path]): Directory for saving results.
            device (Optional[torch.device]): Device for evaluation.
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = device
        
        # Record environment
        self.env_info = self._collect_environment_info()
        
        logger.info(f"SafetyBenchmark initialized: output_dir={self.output_dir}")
    
    def _collect_environment_info(self) -> Dict[str, Any]:
        """Collect environment information for reproducibility."""
        import sys
        import subprocess
        
        info = {
            "python_version": sys.version,
            "pytorch_version": torch.__version__,
            "cuda_available": torch.cuda.is_available(),
            "timestamp": datetime.now().isoformat(),
        }
        
        # Try to get git commit
        try:
            result = subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=Path.cwd(),
            )
            if result.returncode == 0:
                info["git_commit"] = result.stdout.strip()
        except Exception:
            info["git_commit"] = "unknown"
        
        # GPU info
        if torch.cuda.is_available():
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["gpu_memory_gb"] = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        
        return info
    
    def run_full_benchmark(
        self,
        model: torch.nn.Module,
        test_loader: Any,
        config_name: str,
        model_name: str = "Ours",
    ) -> BenchmarkResult:
        """
        Run the complete benchmark suite.

        Args:
            model (torch.nn.Module): Model to evaluate.
            test_loader: Test data loader.
            config_name (str): Configuration identifier.
            model_name (str): Model name for reporting.

        Returns:
            BenchmarkResult: Complete benchmark results.
        """
        logger.info(f"Running full benchmark for {model_name} ({config_name})")
        
        result = BenchmarkResult(
            model_name=model_name,
            config_name=config_name,
            timestamp=datetime.now().isoformat(),
            git_commit=self.env_info.get("git_commit", ""),
            environment=self.env_info,
        )
        
        # 1. Accuracy metrics
        logger.info("Computing accuracy metrics...")
        accuracy_metrics = self._compute_accuracy_metrics(model, test_loader)
        result.metrics.update(accuracy_metrics)
        
        # 2. Inference performance
        logger.info("Computing inference performance...")
        inference_stats = self._compute_inference_stats(model, test_loader)
        result.inference_stats = inference_stats
        
        # 3. Confidence intervals (bootstrap)
        logger.info("Computing confidence intervals...")
        ci_results = self._compute_confidence_intervals(model, test_loader)
        result.confidence_intervals = ci_results
        
        # Save results
        self._save_result(result)
        
        logger.info("Full benchmark complete")
        return result
    
    def _compute_accuracy_metrics(
        self,
        model: torch.nn.Module,
        test_loader: Any,
    ) -> Dict[str, float]:
        """Compute accuracy-related metrics."""
        model.eval()
        
        all_preds = []
        all_labels = []
        all_probs = []
        
        with torch.no_grad():
            for batch in test_loader:
                if isinstance(batch, (tuple, list)):
                    features = batch[0].to(self.device)
                    labels = batch[1]
                else:
                    features = batch.to(self.device)
                    labels = None
                
                outputs = model(features)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                
                probs = torch.softmax(outputs, dim=-1)
                preds = outputs.argmax(dim=-1)
                
                all_preds.extend(preds.cpu().numpy())
                all_probs.extend(probs.cpu().numpy())
                if labels is not None:
                    all_labels.extend(labels.numpy())
        
        all_preds = np.array(all_preds)
        all_probs = np.array(all_probs)
        all_labels = np.array(all_labels) if all_labels else None
        
        metrics = {}
        
        # Classification metrics
        if all_labels is not None:
            acc = accuracy(all_labels, all_preds)
            prec, rec, f1 = precision_recall_f1(all_labels, all_preds, average="weighted")
            
            metrics["accuracy"] = acc
            metrics["precision"] = prec
            metrics["recall"] = rec
            metrics["f1"] = f1
            
            # AUROC
            if all_probs.shape[1] == 2:
                auroc_score = auroc(all_labels, all_probs[:, 1])
            else:
                auroc_score = auroc(all_labels, all_probs, multi_class="ovr")
            metrics["auroc"] = auroc_score
        
        return metrics
    
    def _compute_inference_stats(
        self,
        model: torch.nn.Module,
        test_loader: Any,
    ) -> Dict[str, Any]:
        """Compute inference performance statistics."""
        # Get sample input shape
        sample_batch = next(iter(test_loader))
        if isinstance(sample_batch, (tuple, list)):
            sample_input = sample_batch[0]
        else:
            sample_input = sample_batch
        
        input_shape = tuple(sample_input.shape[1:])  # Exclude batch dim
        
        # Measure latency
        latency_stats = inference_latency(
            model=model,
            input_shape=input_shape,
            device=self.device,
            n_runs=100,
            warmup=10,
        )
        
        # Memory usage
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
            model(sample_input.to(self.device))
            max_memory = torch.cuda.max_memory_allocated() / (1024 ** 2)  # MB
            latency_stats["peak_memory_mb"] = max_memory
        
        return latency_stats
    
    def _compute_confidence_intervals(
        self,
        model: torch.nn.Module,
        test_loader: Any,
        n_bootstrap: int = 1000,
    ) -> Dict[str, Tuple[float, float]]:
        """Compute bootstrap confidence intervals."""
        from .metrics import bootstrap_confidence_interval
        
        # Collect predictions
        model.eval()
        all_preds = []
        all_labels = []
        
        with torch.no_grad():
            for batch in test_loader:
                if isinstance(batch, (tuple, list)):
                    features = batch[0].to(self.device)
                    labels = batch[1]
                else:
                    features = batch.to(self.device)
                    labels = None
                
                outputs = model(features)
                if isinstance(outputs, tuple):
                    outputs = outputs[0]
                
                preds = outputs.argmax(dim=-1)
                all_preds.extend(preds.cpu().numpy())
                if labels is not None:
                    all_labels.extend(labels.numpy())
        
        if len(all_labels) == 0:
            return {}
        
        all_preds = np.array(all_preds)
        all_labels = np.array(all_labels)
        
        # Compute CI for accuracy
        ci_dict = {}
        acc_mean, acc_ci_lower, acc_ci_upper = bootstrap_confidence_interval(
            all_labels, all_preds, metric_fn=accuracy, n_bootstrap=n_bootstrap
        )
        ci_dict["accuracy"] = (acc_ci_lower, acc_ci_upper)
        
        return ci_dict
    
    def compare_baselines(
        self,
        results: Dict[str, BenchmarkResult],
    ) -> Dict[str, Any]:
        """
        Compare model against baselines.

        Args:
            results (Dict[str, BenchmarkResult]): Results for each model.

        Returns:
            Dict[str, Any]: Comparison table and statistical tests.
        """
        comparison = {
            "models": list(results.keys()),
            "metrics_comparison": {},
            "best_per_metric": {},
            "statistical_tests": {},
        }
        
        # Collect all metrics
        all_metrics = set()
        for result in results.values():
            all_metrics.update(result.metrics.keys())
        
        # Compare each metric
        for metric in sorted(all_metrics):
            comparison["metrics_comparison"][metric] = {}
            values = []
            
            for name, result in results.items():
                if metric in result.metrics:
                    value = result.metrics[metric]
                    comparison["metrics_comparison"][metric][name] = value
                    values.append((name, value))
            
            # Find best
            if values:
                # Higher is better for most metrics (except loss)
                if "loss" in metric.lower():
                    best_name, best_value = min(values, key=lambda x: x[1])
                else:
                    best_name, best_value = max(values, key=lambda x: x[1])
                comparison["best_per_metric"][metric] = best_name
        
        # Statistical tests (if we have "Ours" result)
        if "Ours" in results:
            our_result = results["Ours"]
            for baseline_name in ["YOLOv8-only", "GPT-4V", "Qwen-VL"]:
                if baseline_name in results:
                    baseline_result = results[baseline_name]
                    # Paired t-test would require multiple runs
                    # For now, just record the difference
                    diff = {
                        metric: our_result.metrics.get(metric, 0) - baseline_result.metrics.get(metric, 0)
                        for metric in our_result.metrics.keys()
                    }
                    comparison["statistical_tests"][f"Ours_vs_{baseline_name}"] = diff
        
        return comparison
    
    def generate_latex_table(
        self,
        comparison: Dict[str, Any],
        output_path: Optional[Path] = None,
    ) -> str:
        """
        Generate LaTeX table for thesis.

        Args:
            comparison (Dict[str, Any]): Comparison results.
            output_path (Optional[Path]): Path to save LaTeX file.

        Returns:
            str: LaTeX table code.
        """
        models = comparison.get("models", [])
        metrics = list(comparison.get("metrics_comparison", {}).keys())
        
        # Start table
        latex = []
        latex.append("% Three-line table for thesis")
        latex.append("\\begin{table}[htbp]")
        latex.append("  \\centering")
        latex.append("  \\caption{模型性能对比}")
        latex.append("  \\label{tab:model_comparison}")
        
        # Column format
        col_format = "l" + "c" * len(models)
        latex.append(f"  \\begin{{tabular}}{{{col_format}}}")
        latex.append("    \\toprule")
        
        # Header
        header = "指标 & " + " & ".join(models) + " \\\\"
        latex.append(f"    {header}")
        latex.append("    \\midrule")
        
        # Data rows
        for metric in metrics:
            row_values = comparison["metrics_comparison"][metric]
            best_model = comparison["best_per_metric"].get(metric)
            
            row_values_str = []
            for model_name in models:
                value = row_values.get(model_name, 0)
                formatted = f"{value:.4f}"
                if model_name == best_model:
                    formatted = f"\\textbf{{{formatted}}}"
                row_values_str.append(formatted)
            
            row = metric + " & " + " & ".join(row_values_str) + " \\\\"
            latex.append(f"    {row}")
        
        latex.append("    \\bottomrule")
        latex.append("  \\end{tabular}")
        latex.append("\\end{table}")
        
        latex_str = "\n".join(latex)
        
        if output_path:
            with open(output_path, "w", encoding="utf-8") as f:
                f.write(latex_str)
            logger.info(f"LaTeX table saved to {output_path}")
        
        return latex_str
    
    def _save_result(self, result: BenchmarkResult) -> None:
        """Save benchmark result to file."""
        output_file = self.output_dir / f"{result.config_name}_benchmark.json"
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(result.to_dict(), f, indent=2, ensure_ascii=False)
        logger.info(f"Benchmark result saved to {output_file}")


# Type hint fix
from typing import Union
