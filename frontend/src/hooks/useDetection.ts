/**
 * Detection Hook
 * 
 * Handles image detection workflow with:
 * - File validation
 * - Upload progress tracking
 * - Error handling
 * - History management
 */

import { useCallback, useState } from 'react';
import { message } from 'antd';
import { apiService, validateImageFile, fileToBase64 } from '../services/api';
import { useDetectionStore, useUIStore } from '../store/useStore';
import type { DetectionConfig, DetectionResult } from '../types/api';

interface UseDetectionOptions {
  onSuccess?: (result: DetectionResult) => void;
  onError?: (error: Error) => void;
}

interface UseDetectionReturn {
  isLoading: boolean;
  uploadProgress: number;
  previewUrl: string | null;
  currentResult: DetectionResult | null;
  detect: (file: File, config?: Partial<DetectionConfig>) => Promise<void>;
  setPreview: (url: string | null) => void;
  reset: () => void;
}

export function useDetection(options: UseDetectionOptions = {}): UseDetectionReturn {
  const [previewUrl, setPreviewUrl] = useState<string | null>(null);
  
  const {
    currentResult,
    isLoading,
    uploadProgress,
    setCurrentResult,
    setLoading,
    setUploadProgress,
    addToHistory,
  } = useDetectionStore();
  
  const { confidenceThreshold } = useUIStore();

  const setPreview = useCallback((url: string | null) => {
    setPreviewUrl(url);
  }, []);

  const reset = useCallback(() => {
    setPreviewUrl(null);
    setCurrentResult(null);
    setUploadProgress(0);
    setLoading(false);
  }, [setCurrentResult, setUploadProgress, setLoading]);

  const detect = useCallback(async (
    file: File,
    config?: Partial<DetectionConfig>
  ): Promise<void> => {
    // Validate file
    const validation = validateImageFile(file);
    if (!validation.valid) {
      message.error(validation.error);
      return;
    }

    // Set preview
    try {
      const base64 = await fileToBase64(file);
      setPreviewUrl(base64);
    } catch (err) {
      console.error('Failed to create preview:', err);
    }

    // Start detection
    setLoading(true);
    setUploadProgress(0);

    try {
      const result = await apiService.uploadImage(
        file,
        {
          confidence_threshold: confidenceThreshold,
          ...config,
        },
        (progress) => {
          setUploadProgress(progress);
        }
      );

      setCurrentResult(result);
      addToHistory(result);
      
      message.success('检测完成');
      options.onSuccess?.(result);
      
    } catch (error) {
      console.error('Detection failed:', error);
      message.error('检测失败，请重试');
      options.onError?.(error as Error);
    } finally {
      setLoading(false);
    }
  }, [confidenceThreshold, setCurrentResult, setLoading, setUploadProgress, addToHistory, options]);

  return {
    isLoading,
    uploadProgress,
    previewUrl,
    currentResult,
    detect,
    setPreview,
    reset,
  };
}

/**
 * Hook for batch detection of multiple images
 */
export function useBatchDetection() {
  const [isProcessing, setIsProcessing] = useState(false);
  const [progress, setProgress] = useState({ current: 0, total: 0 });
  const [results, setResults] = useState<DetectionResult[]>([]);
  const { addToHistory } = useDetectionStore();

  const detectBatch = useCallback(async (
    files: File[],
    config?: Partial<DetectionConfig>
  ): Promise<DetectionResult[]> => {
    setIsProcessing(true);
    setProgress({ current: 0, total: files.length });
    setResults([]);

    const batchResults: DetectionResult[] = [];

    for (let i = 0; i < files.length; i++) {
      const file = files[i];
      
      // Validate
      const validation = validateImageFile(file);
      if (!validation.valid) {
        message.warning(`${file.name}: ${validation.error}`);
        continue;
      }

      try {
        const result = await apiService.uploadImage(file, config);
        batchResults.push(result);
        addToHistory(result);
        setProgress({ current: i + 1, total: files.length });
      } catch (error) {
        message.error(`${file.name} 检测失败`);
      }
    }

    setResults(batchResults);
    setIsProcessing(false);
    
    message.success(`批量检测完成：${batchResults.length}/${files.length} 成功`);
    
    return batchResults;
  }, [addToHistory]);

  return {
    isProcessing,
    progress,
    results,
    detectBatch,
  };
}
