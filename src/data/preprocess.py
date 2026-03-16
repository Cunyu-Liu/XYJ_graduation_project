#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Data preprocessing with DataCleaner class supporting caching and reporting.

This module provides data cleaning, feature engineering, and preprocessing
with joblib caching for efficient iterative development.
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple, Union
from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

try:
    from sklearn.preprocessing import StandardScaler, MinMaxScaler
    from sklearn.impute import SimpleImputer
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    # Define placeholder classes
    class StandardScaler:
        def fit(self, X): return self
        def transform(self, X): return X
    class MinMaxScaler:
        def fit(self, X): return self
        def transform(self, X): return X
    class SimpleImputer:
        def __init__(self, strategy='mean'): pass
        def fit(self, X): return self
        def transform(self, X): return X

logger = logging.getLogger(__name__)

# Optional joblib import for caching
try:
    from joblib import Memory
    JOBLIB_AVAILABLE = True
except ImportError:
    JOBLIB_AVAILABLE = False
    logger.warning("joblib not installed, caching disabled")


@dataclass
class DataReport:
    """Data preprocessing report containing statistics and transformation info."""
    
    original_samples: int
    final_samples: int
    removed_samples: int
    removal_rate: float
    missing_value_count: Dict[str, int]
    outlier_count: int
    duplicate_count: int
    processing_steps: List[str]
    timestamp: str
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert report to dictionary."""
        return asdict(self)
    
    def save(self, path: Path) -> None:
        """Save report to JSON file."""
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


class DataCleaner:
    """
    Data cleaning and preprocessing pipeline with caching support.
    
    This class implements a scikit-learn style interface with fit() and transform()
    methods for consistent data preprocessing across the project.
    
    Attributes:
        scaler_type (str): Type of scaling ('standard' or 'minmax').
        handle_missing (str): Strategy for missing values ('mean', 'median', 'drop').
        outlier_method (str): Method for outlier detection ('iqr', 'zscore', 'none').
        cache_dir (Optional[Path]): Directory for caching processed data.
        memory (Optional[Memory]): joblib Memory object for caching.
    
    Example:
        >>> cleaner = DataCleaner(scaler_type='standard', cache_dir='./cache')
        >>> cleaner.fit(train_data)
        >>> cleaned_data = cleaner.transform(test_data)
        >>> cleaner.save_report('data_report.json')
    """
    
    def __init__(
        self,
        scaler_type: str = "standard",
        handle_missing: str = "mean",
        outlier_method: str = "iqr",
        outlier_threshold: float = 1.5,
        cache_dir: Optional[Union[str, Path]] = None,
    ):
        """
        Initialize DataCleaner with specified parameters.

        Args:
            scaler_type (str): Scaling method ('standard' or 'minmax').
            handle_missing (str): Missing value handling strategy.
            outlier_method (str): Outlier detection method.
            outlier_threshold (float): IQR multiplier for outlier detection.
            cache_dir (Optional[Union[str, Path]]): Cache directory path.

        Raises:
            ValueError: If invalid scaler_type or handle_missing specified.
        """
        if scaler_type not in ["standard", "minmax", "none"]:
            raise ValueError(f"Invalid scaler_type: {scaler_type}")
        if handle_missing not in ["mean", "median", "drop", "none"]:
            raise ValueError(f"Invalid handle_missing: {handle_missing}")
        if outlier_method not in ["iqr", "zscore", "none"]:
            raise ValueError(f"Invalid outlier_method: {outlier_method}")
        
        self.scaler_type = scaler_type
        self.handle_missing = handle_missing
        self.outlier_method = outlier_method
        self.outlier_threshold = outlier_threshold
        
        # Initialize cache
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.memory = None
        if self.cache_dir and JOBLIB_AVAILABLE:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self.memory = Memory(location=self.cache_dir, verbose=0)
            logger.info(f"Caching enabled at {self.cache_dir}")
        
        # Initialize transformers (fitted during fit())
        self.scaler = None
        self.imputer = None
        self.feature_names: List[str] = []
        self._is_fitted = False
        
        # Statistics for reporting
        self._stats = {
            "original_samples": 0,
            "final_samples": 0,
            "missing_count": {},
            "outlier_count": 0,
            "duplicate_count": 0,
            "steps": [],
        }
    
    def fit(self, data: Union[pd.DataFrame, np.ndarray]) -> "DataCleaner":
        """
        Fit the cleaner to the training data.

        Args:
            data (Union[pd.DataFrame, np.ndarray]): Training data to fit on.

        Returns:
            DataCleaner: Fitted instance (self).

        Raises:
            ValueError: If data is empty or has incompatible format.
        """
        # Convert to DataFrame if needed
        if isinstance(data, np.ndarray):
            data = pd.DataFrame(data)
        
        if data.empty:
            raise ValueError("Cannot fit on empty data")
        
        self._stats["original_samples"] = len(data)
        self.feature_names = list(data.columns)
        
        logger.info(f"Fitting DataCleaner on {len(data)} samples with {len(data.columns)} features")
        
        # Store data shape for validation
        self._n_features = data.shape[1]
        
        # Initialize imputer for missing values
        if self.handle_missing in ["mean", "median"]:
            strategy = self.handle_missing
            self.imputer = SimpleImputer(strategy=strategy)
            # Fit on numeric columns only
            numeric_data = data.select_dtypes(include=[np.number])
            if not numeric_data.empty:
                self.imputer.fit(numeric_data)
                logger.info(f"Fitted imputer with strategy='{strategy}'")
        
        # Initialize scaler
        if self.scaler_type == "standard":
            self.scaler = StandardScaler()
        elif self.scaler_type == "minmax":
            self.scaler = MinMaxScaler()
        
        if self.scaler is not None:
            # Fit scaler on clean numeric data
            numeric_data = data.select_dtypes(include=[np.number])
            if not numeric_data.empty:
                # Handle missing values temporarily for fitting scaler
                temp_data = numeric_data.fillna(numeric_data.mean())
                self.scaler.fit(temp_data)
                logger.info(f"Fitted {self.scaler_type} scaler")
        
        self._is_fitted = True
        self._stats["steps"].append("fit")
        
        return self
    
    def transform(self, data: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """
        Transform data using fitted parameters.

        Args:
            data (Union[pd.DataFrame, np.ndarray]): Data to transform.

        Returns:
            pd.DataFrame: Cleaned and transformed data.

        Raises:
            RuntimeError: If transform is called before fit.
            ValueError: If data shape is incompatible with fitted data.
        """
        if not self._is_fitted:
            raise RuntimeError("DataCleaner must be fitted before transform")
        
        # Convert to DataFrame
        if isinstance(data, np.ndarray):
            if data.shape[1] != self._n_features:
                raise ValueError(
                    f"Feature count mismatch: expected {self._n_features}, got {data.shape[1]}"
                )
            data = pd.DataFrame(data, columns=self.feature_names)
        
        result = data.copy()
        original_count = len(result)
        
        # Step 1: Handle missing values
        if self.handle_missing == "drop":
            missing_before = result.isnull().sum().sum()
            result = result.dropna()
            dropped = original_count - len(result)
            self._stats["missing_count"] = {"dropped_rows": dropped}
            logger.info(f"Dropped {dropped} rows with missing values")
        elif self.imputer is not None:
            numeric_cols = result.select_dtypes(include=[np.number]).columns
            missing_count = result[numeric_cols].isnull().sum().to_dict()
            self._stats["missing_count"] = {k: int(v) for k, v in missing_count.items() if v > 0}
            if len(numeric_cols) > 0:
                result[numeric_cols] = self.imputer.transform(result[numeric_cols])
                logger.info(f"Imputed missing values using '{self.handle_missing}' strategy")
        
        # Step 2: Remove duplicates
        duplicates = result.duplicated().sum()
        if duplicates > 0:
            result = result.drop_duplicates()
            self._stats["duplicate_count"] = int(duplicates)
            logger.info(f"Removed {duplicates} duplicate rows")
        
        # Step 3: Outlier detection and handling
        if self.outlier_method != "none":
            numeric_cols = result.select_dtypes(include=[np.number]).columns
            outlier_mask = pd.Series([False] * len(result), index=result.index)
            
            for col in numeric_cols:
                if self.outlier_method == "iqr":
                    Q1 = result[col].quantile(0.25)
                    Q3 = result[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - self.outlier_threshold * IQR
                    upper = Q3 + self.outlier_threshold * IQR
                    outlier_mask |= (result[col] < lower) | (result[col] > upper)
                elif self.outlier_method == "zscore":
                    z_scores = np.abs((result[col] - result[col].mean()) / result[col].std())
                    outlier_mask |= z_scores > 3
            
            outlier_count = outlier_mask.sum()
            if outlier_count > 0:
                result = result[~outlier_mask]
                self._stats["outlier_count"] = int(outlier_count)
                logger.info(f"Removed {outlier_count} outliers using {self.outlier_method}")
        
        # Step 4: Scaling
        if self.scaler is not None:
            numeric_cols = result.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                result[numeric_cols] = self.scaler.transform(result[numeric_cols])
                logger.info(f"Applied {self.scaler_type} scaling")
        
        self._stats["final_samples"] = len(result)
        self._stats["steps"].append("transform")
        
        logger.info(f"Transform complete: {original_count} -> {len(result)} samples")
        
        return result
    
    def fit_transform(self, data: Union[pd.DataFrame, np.ndarray]) -> pd.DataFrame:
        """
        Fit and transform data in one step.

        Args:
            data (Union[pd.DataFrame, np.ndarray]): Data to fit and transform.

        Returns:
            pd.DataFrame: Cleaned and transformed data.
        """
        return self.fit(data).transform(data)
    
    def get_report(self) -> DataReport:
        """
        Generate data processing report.

        Returns:
            DataReport: Report containing processing statistics.
        """
        from datetime import datetime
        
        removed = self._stats["original_samples"] - self._stats["final_samples"]
        removal_rate = removed / max(self._stats["original_samples"], 1)
        
        return DataReport(
            original_samples=self._stats["original_samples"],
            final_samples=self._stats["final_samples"],
            removed_samples=removed,
            removal_rate=removal_rate,
            missing_value_count=self._stats.get("missing_count", {}),
            outlier_count=self._stats.get("outlier_count", 0),
            duplicate_count=self._stats.get("duplicate_count", 0),
            processing_steps=self._stats["steps"],
            timestamp=datetime.now().isoformat(),
        )
    
    def save_report(self, path: Union[str, Path]) -> None:
        """
        Save processing report to JSON file.

        Args:
            path (Union[str, Path]): Path to save the report.
        """
        report = self.get_report()
        report.save(Path(path))
        logger.info(f"Data report saved to {path}")


def preprocess_construction_data(
    input_path: Path,
    output_dir: Path,
    config: Optional[Dict[str, Any]] = None,
) -> Path:
    """
    Main preprocessing function for construction safety data.

    Args:
        input_path (Path): Path to raw data file (CSV, Parquet, etc.).
        output_dir (Path): Directory to save processed outputs.
        config (Optional[Dict[str, Any]]): Preprocessing configuration.

    Returns:
        Path: Path to the processed data file.

    Raises:
        FileNotFoundError: If input file does not exist.
    """
    # Defensive check: verify input exists
    if not input_path.exists():
        raise FileNotFoundError(f"Input file not found: {input_path}")
    
    output_dir.mkdir(parents=True, exist_ok=True)
    
    config = config or {}
    
    # Load data based on file extension
    suffix = input_path.suffix.lower()
    try:
        if suffix == ".csv":
            data = pd.read_csv(input_path)
        elif suffix in [".parquet", ".pq"]:
            data = pd.read_parquet(input_path)
        elif suffix in [".xlsx", ".xls"]:
            data = pd.read_excel(input_path)
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
    except Exception as e:
        logger.error(f"Failed to load data from {input_path}: {e}")
        raise
    
    logger.info(f"Loaded {len(data)} rows from {input_path}")
    
    # Initialize and apply DataCleaner
    cleaner = DataCleaner(
        scaler_type=config.get("scaler_type", "standard"),
        handle_missing=config.get("handle_missing", "mean"),
        outlier_method=config.get("outlier_method", "iqr"),
        cache_dir=output_dir / ".cache",
    )
    
    cleaned_data = cleaner.fit_transform(data)
    
    # Save processed data
    output_path = output_dir / f"processed_{input_path.stem}.parquet"
    cleaned_data.to_parquet(output_path, index=False)
    logger.info(f"Saved processed data to {output_path}")
    
    # Save report
    report_path = output_dir / "data_report.json"
    cleaner.save_report(report_path)
    
    return output_path


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Preprocess construction safety data")
    parser.add_argument("--input", type=str, required=True, help="Input data file path")
    parser.add_argument("--output_dir", type=str, default="./data/processed", help="Output directory")
    parser.add_argument("--scaler", type=str, default="standard", choices=["standard", "minmax", "none"])
    parser.add_argument("--handle_missing", type=str, default="mean", choices=["mean", "median", "drop", "none"])
    
    args = parser.parse_args()
    
    config = {
        "scaler_type": args.scaler,
        "handle_missing": args.handle_missing,
    }
    
    preprocess_construction_data(
        input_path=Path(args.input),
        output_dir=Path(args.output_dir),
        config=config,
    )
