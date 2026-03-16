/**
 * API Service
 * 
 * Axios-based HTTP client with interceptors for error handling,
 * request ID tracking, and type-safe API methods.
 */

import axios, { AxiosError, AxiosRequestConfig } from 'axios';
import { message } from 'antd';
import { v4 as uuidv4 } from 'uuid';
import type {
  DetectionConfig,
  DetectionResult,
  ExplanationRequest,
  ExplanationResponse,
  HealthResponse,
  RegulationSearchRequest,
  RegulationSearchResponse,
  SafetyReport,
  CostAnalysisInput,
  CostAnalysisResult,
} from '../types/api';

// ============================================================================
// Axios Instance Configuration
// ============================================================================

const api = axios.create({
  baseURL: process.env.REACT_APP_API_URL || 'http://localhost:8000',
  timeout: 60000, // 60 seconds for large image uploads and model inference
  headers: {
    'Content-Type': 'application/json',
  },
});

// Request interceptor: Add request ID for tracing
api.interceptors.request.use(
  (config) => {
    config.headers['X-Request-ID'] = uuidv4();
    return config;
  },
  (error) => Promise.reject(error)
);

// Response interceptor: Handle errors gracefully
api.interceptors.response.use(
  (response) => response.data,
  (error: AxiosError) => {
    handleApiError(error);
    return Promise.reject(error);
  }
);

// ============================================================================
// Error Handling
// ============================================================================

function handleApiError(error: AxiosError): void {
  if (error.code === 'ECONNABORTED') {
    message.error('请求超时，请检查后端服务是否启动');
  } else if (error.code === 'ERR_NETWORK') {
    message.error('网络连接失败，请检查网络设置');
  } else if (error.response) {
    const status = error.response.status;
    const data = error.response.data as any;
    
    switch (status) {
      case 400:
        message.error(data.detail || '请求参数错误');
        break;
      case 403:
        message.error('没有权限执行此操作');
        break;
      case 404:
        message.error('请求的资源不存在');
        break;
      case 413:
        message.error('上传文件过大，请压缩后重试');
        break;
      case 422:
        message.error('数据验证失败: ' + (data.detail || '未知错误'));
        break;
      case 503:
        message.error('模型正在加载中，请稍后再试');
        break;
      case 504:
        message.error('服务器响应超时，请稍后重试');
        break;
      default:
        message.error(data.detail || `服务器错误 (${status})`);
    }
  } else {
    message.error('发生未知错误，请刷新页面重试');
  }
}

// ============================================================================
// API Methods
// ============================================================================

export const apiService = {
  /**
   * Health check
   */
  async healthCheck(): Promise<HealthResponse> {
    return api.get('/health');
  },

  /**
   * Upload image for hazard detection
   */
  async uploadImage(
    file: File,
    config?: Partial<DetectionConfig>,
    onProgress?: (percent: number) => void
  ): Promise<DetectionResult> {
    const formData = new FormData();
    formData.append('file', file);
    
    if (config?.confidence_threshold !== undefined) {
      formData.append('confidence_threshold', String(config.confidence_threshold));
    }

    return api.post('/api/v1/detect', formData, {
      headers: { 'Content-Type': 'multipart/form-data' },
      onUploadProgress: (progressEvent) => {
        if (progressEvent.total && onProgress) {
          const percent = Math.round((progressEvent.loaded * 100) / progressEvent.total);
          onProgress(percent);
        }
      },
    });
  },

  /**
   * Get detailed explanation for a risk
   */
  async explainRisk(request: ExplanationRequest): Promise<ExplanationResponse> {
    return api.post('/api/v1/explain', request);
  },

  /**
   * Search safety regulations
   */
  async searchRegulations(
    params: RegulationSearchRequest
  ): Promise<RegulationSearchResponse> {
    return api.get('/api/v1/regulations/search', {
      params,
    });
  },

  /**
   * Get detection result by ID
   */
  async getDetectionResult(detectionId: string): Promise<DetectionResult> {
    return api.get(`/api/v1/detections/${detectionId}`);
  },

  /**
   * Export detection as PDF
   * Note: This is handled client-side using html2canvas + jspdf
   */
  async exportDetectionPDF(detectionId: string): Promise<Blob> {
    return api.get(`/api/v1/detections/${detectionId}/pdf`, {
      responseType: 'blob',
    });
  },

  /**
   * Export detection as JSON
   */
  async exportDetectionJSON(detectionId: string): Promise<Record<string, any>> {
    return api.get(`/api/v1/detections/${detectionId}/json`);
  },

  /**
   * Get real-time statistics
   */
  async getRealtimeStats(): Promise<any> {
    return api.get('/api/v1/stats/realtime');
  },

  /**
   * Get camera list
   */
  async getCameras(): Promise<any[]> {
    return api.get('/api/v1/cameras');
  },

  /**
   * Calculate cost analysis
   */
  async calculateCostAnalysis(
    input: CostAnalysisInput
  ): Promise<CostAnalysisResult> {
    return api.post('/api/v1/cost-analysis', input);
  },
};

// ============================================================================
// Utility Functions
// ============================================================================

/**
 * Validate file before upload
 */
export function validateImageFile(file: File): { valid: boolean; error?: string } {
  // Check file type
  if (!file.type.startsWith('image/')) {
    return { valid: false, error: '只支持图片文件（JPG/PNG）' };
  }

  // Check file size (20MB limit)
  const maxSize = 20 * 1024 * 1024; // 20MB
  if (file.size > maxSize) {
    return { valid: false, error: '图片大小不能超过20MB' };
  }

  return { valid: true };
}

/**
 * Convert file to base64 for preview
 */
export function fileToBase64(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(reader.result as string);
    reader.onerror = reject;
    reader.readAsDataURL(file);
  });
}

export default apiService;
