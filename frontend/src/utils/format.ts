/**
 * Format Utilities
 * 
 * Helper functions for formatting dates, numbers, and other data
 */

import { RiskLevel } from '../types/api';

// ============================================================================
// Date/Time Formatting
// ============================================================================

/**
 * Format date to local string
 */
export function formatDate(date: Date | string | number): string {
  const d = new Date(date);
  return d.toLocaleDateString('zh-CN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
  });
}

/**
 * Format time to local string
 */
export function formatTime(date: Date | string | number): string {
  const d = new Date(date);
  return d.toLocaleTimeString('zh-CN', {
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

/**
 * Format datetime to local string
 */
export function formatDateTime(date: Date | string | number): string {
  const d = new Date(date);
  return d.toLocaleString('zh-CN', {
    year: 'numeric',
    month: '2-digit',
    day: '2-digit',
    hour: '2-digit',
    minute: '2-digit',
    second: '2-digit',
  });
}

/**
 * Format relative time (e.g., "5分钟前")
 */
export function formatRelativeTime(date: Date | string | number): string {
  const now = new Date();
  const d = new Date(date);
  const diff = now.getTime() - d.getTime();
  
  const seconds = Math.floor(diff / 1000);
  const minutes = Math.floor(seconds / 60);
  const hours = Math.floor(minutes / 60);
  const days = Math.floor(hours / 24);
  
  if (seconds < 60) {
    return '刚刚';
  } else if (minutes < 60) {
    return `${minutes}分钟前`;
  } else if (hours < 24) {
    return `${hours}小时前`;
  } else if (days < 7) {
    return `${days}天前`;
  } else {
    return formatDate(date);
  }
}

// ============================================================================
// Number Formatting
// ============================================================================

/**
 * Format number with fixed decimal places
 */
export function formatNumber(num: number, decimals: number = 2): string {
  return num.toFixed(decimals);
}

/**
 * Format percentage
 */
export function formatPercentage(value: number, decimals: number = 1): string {
  return `${(value * 100).toFixed(decimals)}%`;
}

/**
 * Format currency (Chinese Yuan)
 */
export function formatCurrency(amount: number): string {
  return new Intl.NumberFormat('zh-CN', {
    style: 'currency',
    currency: 'CNY',
    minimumFractionDigits: 0,
    maximumFractionDigits: 0,
  }).format(amount);
}

/**
 * Format large numbers with units (万, 亿)
 */
export function formatLargeNumber(num: number): string {
  if (num >= 100000000) {
    return `${(num / 100000000).toFixed(2)}亿`;
  } else if (num >= 10000) {
    return `${(num / 10000).toFixed(2)}万`;
  } else {
    return num.toLocaleString('zh-CN');
  }
}

/**
 * Format file size
 */
export function formatFileSize(bytes: number): string {
  if (bytes === 0) return '0 B';
  
  const k = 1024;
  const sizes = ['B', 'KB', 'MB', 'GB', 'TB'];
  const i = Math.floor(Math.log(bytes) / Math.log(k));
  
  return `${(bytes / Math.pow(k, i)).toFixed(2)} ${sizes[i]}`;
}

/**
 * Format duration in milliseconds
 */
export function formatDuration(ms: number): string {
  if (ms < 1000) {
    return `${ms.toFixed(0)}ms`;
  } else if (ms < 60000) {
    return `${(ms / 1000).toFixed(1)}s`;
  } else {
    const minutes = Math.floor(ms / 60000);
    const seconds = ((ms % 60000) / 1000).toFixed(1);
    return `${minutes}m ${seconds}s`;
  }
}

// ============================================================================
// Risk Level Formatting
// ============================================================================

const RISK_LEVEL_NAMES: Record<RiskLevel, string> = {
  [RiskLevel.NONE]: '安全',
  [RiskLevel.LOW]: '低风险',
  [RiskLevel.MEDIUM]: '中风险',
  [RiskLevel.HIGH]: '高风险',
  [RiskLevel.CRITICAL]: '极高风险',
};

const RISK_LEVEL_COLORS: Record<RiskLevel, string> = {
  [RiskLevel.NONE]: '#16A34A',
  [RiskLevel.LOW]: '#16A34A',
  [RiskLevel.MEDIUM]: '#CA8A04',
  [RiskLevel.HIGH]: '#EA580C',
  [RiskLevel.CRITICAL]: '#DC2626',
};

/**
 * Get risk level display name
 */
export function getRiskLevelName(level: RiskLevel): string {
  return RISK_LEVEL_NAMES[level] || '未知';
}

/**
 * Get risk level color
 */
export function getRiskLevelColor(level: RiskLevel): string {
  return RISK_LEVEL_COLORS[level] || '#6B7280';
}

/**
 * Get risk level tag color for Ant Design
 */
export function getRiskLevelTagColor(level: RiskLevel): string {
  switch (level) {
    case RiskLevel.NONE:
      return 'success';
    case RiskLevel.LOW:
      return 'success';
    case RiskLevel.MEDIUM:
      return 'warning';
    case RiskLevel.HIGH:
      return 'orange';
    case RiskLevel.CRITICAL:
      return 'error';
    default:
      return 'default';
  }
}

// ============================================================================
// String Formatting
// ============================================================================

/**
 * Truncate text with ellipsis
 */
export function truncateText(text: string, maxLength: number): string {
  if (text.length <= maxLength) return text;
  return `${text.slice(0, maxLength)}...`;
}

/**
 * Format regulation ID
 */
export function formatRegulationId(id: string): string {
  // Convert JGJ80-2016-4.1.1 to JGJ 80-2016 第4.1.1条
  const match = id.match(/([A-Z]+)(\d+)-(\d+)-([\d.]+)/);
  if (match) {
    return `${match[1]} ${match[2]}-${match[3]} 第${match[4]}条`;
  }
  return id;
}

/**
 * Format confidence score
 */
export function formatConfidence(confidence: number): string {
  return `${(confidence * 100).toFixed(1)}%`;
}

// ============================================================================
// Coordinate Formatting
// ============================================================================

/**
 * Format bounding box coordinates
 */
export function formatBBox(x: number, y: number, width: number, height: number): string {
  return `(${x.toFixed(1)}, ${y.toFixed(1)}, ${width.toFixed(1)}, ${height.toFixed(1)})`;
}

/**
 * Format pixel coordinates to meters
 */
export function formatDistance(pixels: number, pixelToMeter: number = 0.01): string {
  const meters = pixels * pixelToMeter;
  return `${meters.toFixed(2)}m`;
}
