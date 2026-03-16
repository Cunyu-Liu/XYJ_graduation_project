#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Statistical significance testing for model comparison.

This module provides paired t-tests and bootstrap hypothesis testing
to validate performance improvements.
"""

import logging
from typing import Tuple, Optional, List, Dict, Any

import numpy as np
from scipy import stats

logger = logging.getLogger(__name__)


def paired_t_test(
    model_a_scores: np.ndarray,
    model_b_scores: np.ndarray,
    alternative: str = "two-sided",
) -> Tuple[float, float, bool]:
    """
    Perform paired t-test to compare two models.
    
    This test is appropriate when comparing models on the same test set
    or when scores are paired (e.g., same folds in cross-validation).

    Args:
        model_a_scores (np.ndarray): Scores from model A.
        model_b_scores (np.ndarray): Scores from model B.
        alternative (str): Alternative hypothesis ('two-sided', 'less', 'greater').

    Returns:
        Tuple[float, float, bool]: (t-statistic, p-value, is_significant)
            - t-statistic: Test statistic value
            - p-value: P-value for the test
            - is_significant: True if p < 0.05

    Example:
        >>> model_a = np.array([0.85, 0.87, 0.86, 0.88, 0.85])
        >>> model_b = np.array([0.80, 0.82, 0.81, 0.83, 0.80])
        >>> t, p, sig = paired_t_test(model_a, model_b)
        >>> print(f"t={t:.3f}, p={p:.4f}, significant={sig}")
        t=7.071, p=0.0021, significant=True
    """
    # Input validation
    assert len(model_a_scores) == len(model_b_scores), \
        f"Score arrays must have same length: {len(model_a_scores)} vs {len(model_b_scores)}"
    
    assert len(model_a_scores) >= 2, "Need at least 2 samples for t-test"
    
    # Perform paired t-test
    t_stat, p_value = stats.ttest_rel(
        model_a_scores,
        model_b_scores,
        alternative=alternative,
    )
    
    is_significant = p_value < 0.05
    
    logger.info(
        f"Paired t-test: t={t_stat:.4f}, p={p_value:.4f}, "
        f"significant={is_significant}"
    )
    
    return t_stat, p_value, is_significant


def bootstrap_test(
    model_a_scores: np.ndarray,
    model_b_scores: np.ndarray,
    n_bootstrap: int = 10000,
    confidence: float = 0.95,
    random_state: int = 42,
) -> Dict[str, Any]:
    """
    Bootstrap hypothesis test for comparing two models.
    
    This non-parametric test is more robust than t-test for small samples
    or when the distribution of differences is non-normal.

    Args:
        model_a_scores (np.ndarray): Scores from model A.
        model_b_scores (np.ndarray): Scores from model B.
        n_bootstrap (int): Number of bootstrap iterations.
        confidence (float): Confidence level.
        random_state (int): Random seed.

    Returns:
        Dict[str, Any]: Test results including:
            - observed_difference: Mean difference between models
            - p_value: Bootstrap p-value
            - ci_lower: Lower bound of confidence interval
            - ci_upper: Upper bound of confidence interval
            - is_significant: Whether difference is significant

    Example:
        >>> model_a = np.array([0.85, 0.87, 0.86, 0.88])
        >>> model_b = np.array([0.80, 0.82, 0.81, 0.83])
        >>> result = bootstrap_test(model_a, model_b)
        >>> print(f"Observed improvement: {result['observed_difference']:.4f}")
        >>> print(f"P-value: {result['p_value']:.4f}")
    """
    rng = np.random.RandomState(random_state)
    n_samples = len(model_a_scores)
    
    # Observed difference
    observed_diff = np.mean(model_a_scores - model_b_scores)
    
    # Bootstrap
    bootstrap_diffs = []
    
    for _ in range(n_bootstrap):
        # Resample with replacement
        indices = rng.randint(0, n_samples, n_samples)
        a_boot = model_a_scores[indices]
        b_boot = model_b_scores[indices]
        
        diff = np.mean(a_boot - b_boot)
        bootstrap_diffs.append(diff)
    
    bootstrap_diffs = np.array(bootstrap_diffs)
    
    # Calculate p-value (two-sided)
    p_value = 2 * min(
        np.mean(bootstrap_diffs <= 0),
        np.mean(bootstrap_diffs >= 0)
    )
    p_value = max(p_value, 1.0 / n_bootstrap)  # Minimum p-value
    
    # Confidence interval
    alpha = 1 - confidence
    ci_lower = np.percentile(bootstrap_diffs, 100 * alpha / 2)
    ci_upper = np.percentile(bootstrap_diffs, 100 * (1 - alpha / 2))
    
    is_significant = p_value < (1 - confidence)
    
    result = {
        "observed_difference": float(observed_diff),
        "p_value": float(p_value),
        "ci_lower": float(ci_lower),
        "ci_upper": float(ci_upper),
        "confidence": confidence,
        "is_significant": is_significant,
        "n_bootstrap": n_bootstrap,
    }
    
    logger.info(
        f"Bootstrap test: diff={observed_diff:.4f}, "
        f"p={p_value:.4f}, CI=[{ci_lower:.4f}, {ci_upper:.4f}], "
        f"significant={is_significant}"
    )
    
    return result


def wilcoxon_signed_rank_test(
    model_a_scores: np.ndarray,
    model_b_scores: np.ndarray,
    alternative: str = "two-sided",
) -> Tuple[float, float, bool]:
    """
    Wilcoxon signed-rank test (non-parametric alternative to paired t-test).
    
    This test is appropriate when the differences between paired samples
    are not normally distributed.

    Args:
        model_a_scores (np.ndarray): Scores from model A.
        model_b_scores (np.ndarray): Scores from model B.
        alternative (str): Alternative hypothesis.

    Returns:
        Tuple[float, float, bool]: (statistic, p-value, is_significant)
    """
    statistic, p_value = stats.wilcoxon(
        model_a_scores,
        model_b_scores,
        alternative=alternative,
    )
    
    is_significant = p_value < 0.05
    
    logger.info(
        f"Wilcoxon test: statistic={statistic:.4f}, p={p_value:.4f}, "
        f"significant={is_significant}"
    )
    
    return statistic, p_value, is_significant


def mcnemar_test(
    model_a_correct: np.ndarray,
    model_b_correct: np.ndarray,
) -> Tuple[float, float, bool]:
    """
    McNemar's test for comparing two classifiers.
    
    This test is specifically designed for comparing two classifiers
    on the same test set, looking at disagreements between them.

    Args:
        model_a_correct (np.ndarray): Boolean array of correct predictions by model A.
        model_b_correct (np.ndarray): Boolean array of correct predictions by model B.

    Returns:
        Tuple[float, float, bool]: (statistic, p-value, is_significant)

    Example:
        >>> # Both models correct/incorrect
        >>> a_correct = np.array([True, True, False, True, False])
        >>> b_correct = np.array([True, False, False, True, True])
        >>> stat, p, sig = mcnemar_test(a_correct, b_correct)
    """
    # Construct contingency table
    # b: correct, incorrect
    # a:
    # correct    n00  n01
    # incorrect  n10  n11
    
    n00 = np.sum(model_a_correct & model_b_correct)      # Both correct
    n01 = np.sum(model_a_correct & ~model_b_correct)     # A correct, B wrong
    n10 = np.sum(~model_a_correct & model_b_correct)     # A wrong, B correct
    n11 = np.sum(~model_a_correct & ~model_b_correct)    # Both wrong
    
    # McNemar's statistic with continuity correction
    if n01 + n10 == 0:
        statistic = 0.0
        p_value = 1.0
    else:
        statistic = (abs(n01 - n10) - 1) ** 2 / (n01 + n10)
        p_value = 1 - stats.chi2.cdf(statistic, df=1)
    
    is_significant = p_value < 0.05
    
    logger.info(
        f"McNemar test: statistic={statistic:.4f}, p={p_value:.4f}, "
        f"contingency=[{n00}, {n01}, {n10}, {n11}], significant={is_significant}"
    )
    
    return statistic, p_value, is_significant


def cohen_d(
    model_a_scores: np.ndarray,
    model_b_scores: np.ndarray,
) -> float:
    """
    Calculate Cohen's d effect size.
    
    Args:
        model_a_scores (np.ndarray): Scores from model A.
        model_b_scores (np.ndarray): Scores from model B.

    Returns:
        float: Cohen's d effect size.
            - Small: 0.2
            - Medium: 0.5
            - Large: 0.8
    """
    mean_diff = np.mean(model_a_scores) - np.mean(model_b_scores)
    
    # Pooled standard deviation
    pooled_std = np.sqrt(
        (np.std(model_a_scores, ddof=1) ** 2 + np.std(model_b_scores, ddof=1) ** 2) / 2
    )
    
    if pooled_std == 0:
        return 0.0
    
    d = mean_diff / pooled_std
    
    logger.info(f"Cohen's d: {d:.4f}")
    
    return d


# Type hint fix
from typing import Union
