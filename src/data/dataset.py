#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
PyTorch Dataset implementation for construction safety data.

This module provides custom Dataset classes with support for multi-modal data,
split generation, and weighted sampling for class imbalance.
"""

import os
import json
import logging
from pathlib import Path
from typing import Optional, Dict, List, Any, Tuple, Union, Callable

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Sampler, WeightedRandomSampler

try:
    from sklearn.model_selection import train_test_split, StratifiedShuffleSplit
    SKLEARN_AVAILABLE = True
except ImportError:
    SKLEARN_AVAILABLE = False
    # Define placeholder functions
    def train_test_split(*args, **kwargs):
        raise ImportError("sklearn is required for train_test_split")
    class StratifiedShuffleSplit:
        pass

logger = logging.getLogger(__name__)


def seed_worker(worker_id: int) -> None:
    """
    Worker initialization function for DataLoader reproducibility.
    
    Args:
        worker_id (int): ID of the worker process.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    import random
    random.seed(worker_seed)


class ConstructionSafetyDataset(Dataset):
    """
    Construction safety dataset with multi-modal support.
    
    This dataset returns (feature, label, metadata) tuples and supports
    image data, tabular features, and text annotations.
    
    Attributes:
        data_dir (Path): Directory containing dataset files.
        split (str): Dataset split ('train', 'val', 'test').
        transform (Optional[Callable]): Image transformation pipeline.
        cache_in_memory (bool): Whether to cache data in memory.
    
    Example:
        >>> dataset = ConstructionSafetyDataset(
        ...     data_dir="./data/processed",
        ...     split="train",
        ...     transform=transforms.Compose([...])
        ... )
        >>> feature, label, metadata = dataset[0]
    """
    
    def __init__(
        self,
        data_dir: Union[str, Path],
        split: str = "train",
        transform: Optional[Callable] = None,
        target_transform: Optional[Callable] = None,
        cache_in_memory: bool = False,
    ):
        """
        Initialize the dataset.

        Args:
            data_dir (Union[str, Path]): Path to processed data directory.
            split (str): Dataset split ('train', 'val', 'test').
            transform (Optional[Callable]): Feature transformation function.
            target_transform (Optional[Callable]): Label transformation function.
            cache_in_memory (bool): Whether to load all data into memory.

        Raises:
            FileNotFoundError: If data directory or split file does not exist.
            ValueError: If split is not one of ['train', 'val', 'test'].
        """
        if split not in ["train", "val", "test"]:
            raise ValueError(f"Invalid split: {split}. Must be 'train', 'val', or 'test'")
        
        self.data_dir = Path(data_dir).resolve()
        self.split = split
        self.transform = transform
        self.target_transform = target_transform
        self.cache_in_memory = cache_in_memory
        
        # Defensive check: verify data directory exists
        if not self.data_dir.exists():
            raise FileNotFoundError(f"Data directory not found: {self.data_dir}")
        
        # Load metadata
        metadata_path = self.data_dir / "metadata.json"
        if metadata_path.exists():
            with open(metadata_path, "r", encoding="utf-8") as f:
                self.metadata_info = json.load(f)
        else:
            self.metadata_info = {}
            logger.warning(f"Metadata file not found: {metadata_path}")
        
        # Load data indices for this split
        split_file = self.data_dir / f"{split}_indices.json"
        if split_file.exists():
            with open(split_file, "r") as f:
                self.indices = json.load(f)
        else:
            # If no split file, assume single data file and split by percentage
            data_file = self.data_dir / "processed_data.pt"
            if not data_file.exists():
                raise FileNotFoundError(f"Data file not found: {data_file}")
            
            # Load full dataset
            full_data = torch.load(data_file, map_location="cpu")
            total_samples = len(full_data["features"])
            
            # Create deterministic split
            all_indices = list(range(total_samples))
            np.random.seed(42)  # For reproducible splits
            np.random.shuffle(all_indices)
            
            # 80/10/10 split
            train_end = int(0.8 * total_samples)
            val_end = int(0.9 * total_samples)
            
            split_indices = {
                "train": all_indices[:train_end],
                "val": all_indices[train_end:val_end],
                "test": all_indices[val_end:],
            }
            
            # Save split indices for future use
            for s, idxs in split_indices.items():
                with open(self.data_dir / f"{s}_indices.json", "w") as f:
                    json.dump(idxs, f)
            
            self.indices = split_indices[split]
        
        # Load data
        if cache_in_memory:
            self._load_data_to_memory()
        else:
            self.cached_data = None
        
        logger.info(f"Initialized {split} dataset with {len(self)} samples")
    
    def _load_data_to_memory(self) -> None:
        """Load all data into memory for faster access."""
        data_file = self.data_dir / "processed_data.pt"
        if not data_file.exists():
            raise FileNotFoundError(f"Data file not found: {data_file}")
        
        full_data = torch.load(data_file, map_location="cpu")
        
        self.cached_data = {
            "features": full_data["features"][self.indices],
            "labels": full_data["labels"][self.indices] if "labels" in full_data else None,
            "metadata": [full_data.get("metadata", [])[i] for i in self.indices] if "metadata" in full_data else [{}] * len(self.indices),
        }
        
        logger.info(f"Cached {len(self.indices)} samples in memory")
    
    def __len__(self) -> int:
        """Return the number of samples in the dataset."""
        return len(self.indices)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]:
        """
        Get a single sample from the dataset.

        Args:
            idx (int): Index of the sample.

        Returns:
            Tuple[torch.Tensor, torch.Tensor, Dict[str, Any]]: 
                (feature, label, metadata) tuple.

        Raises:
            IndexError: If index is out of range.
        """
        if idx < 0 or idx >= len(self):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self)}")
        
        if self.cached_data is not None:
            # Use cached data
            feature = self.cached_data["features"][idx]
            label = self.cached_data["labels"][idx] if self.cached_data["labels"] is not None else torch.tensor(0)
            metadata = self.cached_data["metadata"][idx]
        else:
            # Load from disk
            data_file = self.data_dir / "processed_data.pt"
            full_data = torch.load(data_file, map_location="cpu")
            
            actual_idx = self.indices[idx]
            feature = full_data["features"][actual_idx]
            label = full_data["labels"][actual_idx] if "labels" in full_data else torch.tensor(0)
            metadata = full_data.get("metadata", [{}])[actual_idx] if "metadata" in full_data else {}
        
        # Apply transforms
        if self.transform:
            feature = self.transform(feature)
        
        if self.target_transform:
            label = self.target_transform(label)
        
        # Ensure metadata is a dict
        if isinstance(metadata, str):
            try:
                metadata = json.loads(metadata)
            except json.JSONDecodeError:
                metadata = {"raw": metadata}
        elif not isinstance(metadata, dict):
            metadata = {"value": metadata}
        
        # Add split info to metadata
        metadata["split"] = self.split
        metadata["index"] = idx
        
        return feature, label, metadata
    
    def get_class_distribution(self) -> Dict[int, int]:
        """
        Get the distribution of classes in the dataset.

        Returns:
            Dict[int, int]: Dictionary mapping class labels to counts.
        """
        labels = []
        for i in range(len(self)):
            _, label, _ = self[i]
            labels.append(int(label.item()) if torch.is_tensor(label) else int(label))
        
        unique, counts = np.unique(labels, return_counts=True)
        return {int(u): int(c) for u, c in zip(unique, counts)}
    
    def get_weighted_sampler(self) -> WeightedRandomSampler:
        """
        Create a weighted sampler to handle class imbalance.

        Returns:
            WeightedRandomSampler: Sampler with weights inversely proportional
                to class frequencies.
        """
        # Get all labels
        labels = []
        for i in range(len(self)):
            _, label, _ = self[i]
            labels.append(int(label.item()) if torch.is_tensor(label) else int(label))
        
        # Calculate class weights
        class_counts = self.get_class_distribution()
        num_samples = len(labels)
        num_classes = len(class_counts)
        
        # Weight = total_samples / (num_classes * class_count)
        class_weights = {cls: num_samples / (num_classes * count) 
                        for cls, count in class_counts.items()}
        
        # Assign weight to each sample
        sample_weights = [class_weights[label] for label in labels]
        
        sampler = WeightedRandomSampler(
            weights=torch.DoubleTensor(sample_weights),
            num_samples=len(sample_weights),
            replacement=True
        )
        
        logger.info(f"Created weighted sampler for {num_classes} classes")
        return sampler
    
    @staticmethod
    def get_split(
        data_dir: Union[str, Path],
        labels: Optional[np.ndarray] = None,
        split_ratio: Tuple[float, float, float] = (0.8, 0.1, 0.1),
        stratify: bool = True,
        random_state: int = 42,
    ) -> Dict[str, List[int]]:
        """
        Generate train/val/test split indices.

        Args:
            data_dir (Union[str, Path]): Directory to save split indices.
            labels (Optional[np.ndarray]): Array of labels for stratification.
            split_ratio (Tuple[float, float, float]): (train, val, test) ratios.
            stratify (bool): Whether to use stratified splitting.
            random_state (int): Random seed for reproducibility.

        Returns:
            Dict[str, List[int]]: Dictionary with 'train', 'val', 'test' indices.

        Raises:
            ValueError: If split ratios don't sum to 1.0.
        """
        if abs(sum(split_ratio) - 1.0) > 1e-6:
            raise ValueError(f"Split ratios must sum to 1.0, got {split_ratio}")
        
        data_dir = Path(data_dir)
        data_dir.mkdir(parents=True, exist_ok=True)
        
        # Determine total samples
        data_file = data_dir / "processed_data.pt"
        if data_file.exists():
            data = torch.load(data_file, map_location="cpu")
            total_samples = len(data["features"])
        else:
            raise FileNotFoundError(f"Data file not found: {data_file}")
        
        all_indices = np.arange(total_samples)
        
        if labels is None and "labels" in data:
            labels = data["labels"].numpy()
        
        train_ratio, val_ratio, test_ratio = split_ratio
        
        # First split: separate test set
        if stratify and labels is not None:
            train_val_idx, test_idx = train_test_split(
                all_indices,
                test_size=test_ratio,
                stratify=labels,
                random_state=random_state,
            )
            # Second split: separate train and val
            val_size = val_ratio / (train_ratio + val_ratio)
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=val_size,
                stratify=labels[train_val_idx],
                random_state=random_state,
            )
        else:
            train_val_idx, test_idx = train_test_split(
                all_indices,
                test_size=test_ratio,
                random_state=random_state,
            )
            val_size = val_ratio / (train_ratio + val_ratio)
            train_idx, val_idx = train_test_split(
                train_val_idx,
                test_size=val_size,
                random_state=random_state,
            )
        
        split_dict = {
            "train": train_idx.tolist(),
            "val": val_idx.tolist(),
            "test": test_idx.tolist(),
        }
        
        # Save split indices
        for split_name, indices in split_dict.items():
            split_file = data_dir / f"{split_name}_indices.json"
            with open(split_file, "w") as f:
                json.dump(indices, f)
            logger.info(f"Saved {split_name} split: {len(indices)} samples")
        
        return split_dict


def get_dataloader(
    data_dir: Union[str, Path],
    split: str = "train",
    batch_size: int = 32,
    num_workers: int = 4,
    shuffle: bool = True,
    use_weighted_sampler: bool = False,
    pin_memory: bool = True,
    drop_last: bool = False,
    transform: Optional[Callable] = None,
) -> DataLoader:
    """
    Create a DataLoader for the specified split.

    Args:
        data_dir (Union[str, Path]): Path to processed data directory.
        split (str): Dataset split ('train', 'val', 'test').
        batch_size (int): Number of samples per batch.
        num_workers (int): Number of worker processes for data loading.
        shuffle (bool): Whether to shuffle the data.
        use_weighted_sampler (bool): Use weighted sampling for class balance.
        pin_memory (bool): Pin memory for faster GPU transfer.
        drop_last (bool): Drop last incomplete batch.
        transform (Optional[Callable]): Data transformation function.

    Returns:
        DataLoader: Configured DataLoader instance.

    Example:
        >>> train_loader = get_dataloader(
        ...     data_dir="./data/processed",
        ...     split="train",
        ...     batch_size=64,
        ...     use_weighted_sampler=True
        ... )
    """
    dataset = ConstructionSafetyDataset(
        data_dir=data_dir,
        split=split,
        transform=transform,
    )
    
    # Determine sampler
    sampler = None
    if use_weighted_sampler and split == "train":
        sampler = dataset.get_weighted_sampler()
        shuffle = False  # Sampler handles shuffling
    
    # Defensive check: adjust num_workers based on system
    if num_workers > 0:
        import multiprocessing as mp
        max_workers = mp.cpu_count()
        if num_workers > max_workers:
            logger.warning(f"Reducing num_workers from {num_workers} to {max_workers}")
            num_workers = max_workers
    
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=num_workers,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=drop_last,
        worker_init_fn=seed_worker,
    )
    
    logger.info(
        f"Created {split} DataLoader: "
        f"batch_size={batch_size}, "
        f"num_workers={num_workers}, "
        f"shuffle={shuffle}, "
        f"sampler={'weighted' if use_weighted_sampler else 'none'}"
    )
    
    return loader
