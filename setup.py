#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Setup script for Construction Safety VLM.

This package provides tools for construction safety risk assessment
using vision-language models and graph neural networks.
"""

from setuptools import setup, find_packages
from pathlib import Path

# Read README
readme_path = Path(__file__).parent / "README.md"
long_description = readme_path.read_text(encoding="utf-8") if readme_path.exists() else ""

# Read requirements
requirements_path = Path(__file__).parent / "requirements.txt"
if requirements_path.exists():
    with open(requirements_path, "r", encoding="utf-8") as f:
        install_requires = [
            line.strip()
            for line in f
            if line.strip() and not line.startswith("#")
        ]
else:
    install_requires = [
        # Core dependencies
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "torch-geometric>=2.3.0",
        "numpy>=1.24.0",
        "scipy>=1.10.0",
        
        # Data processing
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "pillow>=10.0.0",
        
        # Configuration and logging
        "omegaconf>=2.3.0",
        "hydra-core>=1.3.0",
        "tensorboard>=2.13.0",
        "wandb>=0.15.0",
        
        # Visualization
        "matplotlib>=3.7.0",
        "seaborn>=0.12.0",
        
        # Utilities
        "tqdm>=4.65.0",
        "joblib>=1.3.0",
        "pydantic>=2.0.0",
        
        # API (optional)
        "fastapi>=0.100.0",
        "uvicorn>=0.23.0",
        
        # Web interface (optional)
        "streamlit>=1.25.0",
    ]

setup(
    name="construction-safety-vlm",
    version="1.0.0",
    author="Academic Research Team",
    author_email="research@example.edu",
    description="Construction Safety Vision-Language Model with Graph Neural Networks",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/your-org/construction-safety-vlm",
    packages=find_packages(where=".", include=["src", "src.*"]),
    package_dir={"": "."},
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "License :: OSI Approved :: MIT License",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
    python_requires=">=3.9",
    install_requires=install_requires,
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "pytest-cov>=4.1.0",
            "black>=23.0.0",
            "flake8>=6.0.0",
            "mypy>=1.4.0",
            "pre-commit>=3.3.0",
        ],
        "docs": [
            "sphinx>=7.0.0",
            "sphinx-rtd-theme>=1.3.0",
            "myst-parser>=2.0.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "safety-vlm-train=src.training.cli:main",
            "safety-vlm-eval=src.evaluation.cli:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)
