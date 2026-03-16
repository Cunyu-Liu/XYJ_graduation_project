#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Edge deployment optimization for NVIDIA Jetson and other edge devices.

This module provides model quantization, TensorRT conversion, and
optimization utilities for edge deployment.
"""

import os
import logging
from pathlib import Path
from typing import Dict, Any, Optional, Tuple

import torch
import torch.nn as nn

logger = logging.getLogger(__name__)


class EdgeOptimizer:
    """
    Optimization toolkit for edge device deployment.
    
    Supports:
    - INT8/FP16 quantization
    - TensorRT conversion
    - ONNX export
    - Dynamic batching
    
    Attributes:
        model (nn.Module): PyTorch model to optimize.
        device (str): Target device type.
    """
    
    def __init__(
        self,
        model: nn.Module,
        device: str = "jetson_agx_orin",
    ):
        """
        Initialize edge optimizer.

        Args:
            model (nn.Module): Model to optimize.
            device (str): Target device ('jetson_agx_orin', 'jetson_nano', 'xavier').
        """
        self.model = model
        self.device = device
        self.model.eval()
        
        logger.info(f"EdgeOptimizer initialized for {device}")
    
    def quantize_int8(
        self,
        calibration_data: torch.Tensor,
    ) -> torch.nn.Module:
        """
        Perform INT8 quantization using PyTorch quantization.
        
        Args:
            calibration_data (torch.Tensor): Sample data for calibration.
            
        Returns:
            torch.nn.Module: Quantized model.
        """
        logger.info("Starting INT8 quantization...")
        
        try:
            # Prepare model for quantization
            self.model.qconfig = torch.quantization.get_default_qconfig('fbgemm')
            torch.quantization.prepare(self.model, inplace=True)
            
            # Calibrate
            with torch.no_grad():
                self.model(calibration_data)
            
            # Convert to quantized model
            torch.quantization.convert(self.model, inplace=True)
            
            logger.info("INT8 quantization complete")
            return self.model
            
        except Exception as e:
            logger.error(f"Quantization failed: {e}")
            raise
    
    def export_onnx(
        self,
        save_path: Path,
        input_shape: Tuple[int, ...] = (1, 3, 224, 224),
        opset_version: int = 11,
    ) -> Path:
        """
        Export model to ONNX format.
        
        Args:
            save_path (Path): Path to save ONNX model.
            input_shape (Tuple[int, ...]): Input tensor shape.
            opset_version (int): ONNX opset version.
            
        Returns:
            Path: Path to exported model.
        """
        logger.info(f"Exporting to ONNX: {save_path}")
        
        dummy_input = torch.randn(*input_shape)
        
        torch.onnx.export(
            self.model,
            dummy_input,
            save_path,
            export_params=True,
            opset_version=opset_version,
            do_constant_folding=True,
            input_names=['input'],
            output_names=['output'],
            dynamic_axes={
                'input': {0: 'batch_size'},
                'output': {0: 'batch_size'}
            }
        )
        
        logger.info(f"ONNX model saved to {save_path}")
        return save_path
    
    def convert_tensorrt(
        self,
        onnx_path: Path,
        save_path: Path,
        fp16: bool = True,
        max_batch_size: int = 1,
    ) -> Path:
        """
        Convert ONNX model to TensorRT engine.
        
        Args:
            onnx_path (Path): Path to ONNX model.
            save_path (Path): Path to save TensorRT engine.
            fp16 (bool): Use FP16 precision.
            max_batch_size (int): Maximum batch size.
            
        Returns:
            Path: Path to TensorRT engine.
        """
        try:
            import tensorrt as trt
        except ImportError:
            logger.error("TensorRT not installed")
            raise
        
        logger.info(f"Converting to TensorRT: {save_path}")
        
        TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
        builder = trt.Builder(TRT_LOGGER)
        network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
        parser = trt.OnnxParser(network, TRT_LOGGER)
        
        # Parse ONNX
        with open(onnx_path, 'rb') as f:
            if not parser.parse(f.read()):
                for error in range(parser.num_errors):
                    logger.error(parser.get_error(error))
                raise RuntimeError("ONNX parsing failed")
        
        # Build engine
        config = builder.create_builder_config()
        config.max_workspace_size = 1 << 30  # 1GB
        
        if fp16:
            config.set_flag(trt.BuilderFlag.FP16)
        
        profile = builder.create_optimization_profile()
        profile.set_shape("input", (1, 3, 224, 224), (max_batch_size, 3, 224, 224), (max_batch_size, 3, 224, 224))
        config.add_optimization_profile(profile)
        
        engine = builder.build_engine(network, config)
        
        # Save engine
        with open(save_path, 'wb') as f:
            f.write(engine.serialize())
        
        logger.info(f"TensorRT engine saved to {save_path}")
        return save_path


class DynamicBatcher:
    """
    Dynamic batching for efficient inference.
    
    Buffers inference requests and processes them in optimally-sized batches.
    """
    
    def __init__(
        self,
        model: nn.Module,
        max_batch_size: int = 8,
        max_wait_ms: float = 10.0,
    ):
        """
        Initialize dynamic batcher.
        
        Args:
            model (nn.Module): Model for inference.
            max_batch_size (int): Maximum batch size.
            max_wait_ms (float): Maximum wait time for batch formation.
        """
        self.model = model
        self.max_batch_size = max_batch_size
        self.max_wait_ms = max_wait_ms
        self.request_queue = []
        
        logger.info(f"DynamicBatcher initialized: max_batch={max_batch_size}")
    
    def infer(self, inputs: torch.Tensor) -> torch.Tensor:
        """
        Run inference with dynamic batching.
        
        Args:
            inputs (torch.Tensor): Input tensor.
            
        Returns:
            torch.Tensor: Output tensor.
        """
        # For simplicity, direct inference (would implement actual batching in production)
        with torch.no_grad():
            return self.model(inputs)


def optimize_for_jetson(
    model: nn.Module,
    save_dir: Path,
    input_shape: Tuple[int, ...] = (1, 3, 224, 224),
) -> Dict[str, Path]:
    """
    Full optimization pipeline for NVIDIA Jetson deployment.
    
    Args:
        model (nn.Module): Model to optimize.
        save_dir (Path): Directory to save optimized models.
        input_shape (Tuple[int, ...]): Input shape.
        
    Returns:
        Dict[str, Path]: Paths to optimized models.
    """
    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    
    optimizer = EdgeOptimizer(model, device="jetson_agx_orin")
    
    results = {}
    
    # Export ONNX
    onnx_path = optimizer.export_onnx(
        save_dir / "model.onnx",
        input_shape=input_shape,
    )
    results["onnx"] = onnx_path
    
    # Convert to TensorRT
    try:
        trt_path = optimizer.convert_tensorrt(
            onnx_path,
            save_dir / "model.trt",
            fp16=True,
        )
        results["tensorrt"] = trt_path
    except Exception as e:
        logger.warning(f"TensorRT conversion failed: {e}")
    
    return results


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Optimize model for edge deployment")
    parser.add_argument("--model_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--output_dir", type=str, default="./optimized", help="Output directory")
    parser.add_argument("--device", type=str, default="jetson_agx_orin", help="Target device")
    
    args = parser.parse_args()
    
    # Load model
    model = torch.load(args.model_path, map_location="cpu")
    
    # Optimize
    results = optimize_for_jetson(
        model,
        Path(args.output_dir),
    )
    
    print("Optimization complete:")
    for name, path in results.items():
        print(f"  {name}: {path}")
