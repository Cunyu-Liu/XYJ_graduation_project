/**
 * Canvas Utilities
 * 
 * Functions for drawing detection boxes, hazards, and annotations on canvas
 */

import type { DetectionItem, HazardArea, Point2D, BoundingBox } from '../types/api';

// Color constants matching the design system
export const COLORS = {
  primary: '#1E3A8A',
  person: '#1E3A8A',
  helmet: '#16A34A',
  vest: '#16A34A',
  edge: '#DC2626',
  opening: '#DC2626',
  guardrail: '#16A34A',
  text: '#1F2937',
  warning: '#DC2626',
  alert: '#EA580C',
};

export interface CanvasTransform {
  scale: number;
  offsetX: number;
  offsetY: number;
}

/**
 * Clear canvas with optional background color
 */
export function clearCanvas(
  ctx: CanvasRenderingContext2D,
  width: number,
  height: number,
  backgroundColor?: string
): void {
  ctx.clearRect(0, 0, width, height);
  
  if (backgroundColor) {
    ctx.fillStyle = backgroundColor;
    ctx.fillRect(0, 0, width, height);
  }
}

/**
 * Draw image on canvas with transform support
 */
export function drawImage(
  ctx: CanvasRenderingContext2D,
  image: HTMLImageElement,
  transform: CanvasTransform = { scale: 1, offsetX: 0, offsetY: 0 }
): void {
  ctx.save();
  ctx.translate(transform.offsetX, transform.offsetY);
  ctx.scale(transform.scale, transform.scale);
  ctx.drawImage(image, 0, 0);
  ctx.restore();
}

/**
 * Draw a bounding box with label
 */
export function drawBoundingBox(
  ctx: CanvasRenderingContext2D,
  bbox: BoundingBox,
  label: string,
  confidence: number,
  color: string = COLORS.person,
  transform: CanvasTransform = { scale: 1, offsetX: 0, offsetY: 0 },
  isSelected: boolean = false
): void {
  const { x, y, width, height } = bbox;
  
  ctx.save();
  ctx.translate(transform.offsetX, transform.offsetY);
  ctx.scale(transform.scale, transform.scale);
  
  // Box style
  ctx.strokeStyle = color;
  ctx.lineWidth = isSelected ? 3 : 2;
  ctx.setLineDash(isSelected ? [] : []);
  
  // Draw rectangle
  ctx.strokeRect(x, y, width, height);
  
  // Fill with semi-transparent color if selected
  if (isSelected) {
    ctx.fillStyle = `${color}20`;
    ctx.fillRect(x, y, width, height);
  }
  
  // Draw label background
  const labelText = `${label} ${(confidence * 100).toFixed(0)}%`;
  ctx.font = 'bold 14px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto';
  const textMetrics = ctx.measureText(labelText);
  const labelWidth = textMetrics.width + 10;
  const labelHeight = 24;
  
  ctx.fillStyle = color;
  ctx.fillRect(x, y - labelHeight, labelWidth, labelHeight);
  
  // Draw label text
  ctx.fillStyle = '#FFFFFF';
  ctx.textBaseline = 'middle';
  ctx.fillText(labelText, x + 5, y - labelHeight / 2);
  
  ctx.restore();
}

/**
 * Draw a polygon (for hazard areas)
 */
export function drawPolygon(
  ctx: CanvasRenderingContext2D,
  points: Point2D[],
  label: string,
  color: string = COLORS.edge,
  transform: CanvasTransform = { scale: 1, offsetX: 0, offsetY: 0 },
  fillOpacity: number = 0.2
): void {
  if (points.length < 3) return;
  
  ctx.save();
  ctx.translate(transform.offsetX, transform.offsetY);
  ctx.scale(transform.scale, transform.scale);
  
  // Begin path
  ctx.beginPath();
  ctx.moveTo(points[0].x, points[0].y);
  
  for (let i = 1; i < points.length; i++) {
    ctx.lineTo(points[i].x, points[i].y);
  }
  
  ctx.closePath();
  
  // Fill with semi-transparent color
  const r = parseInt(color.slice(1, 3), 16);
  const g = parseInt(color.slice(3, 5), 16);
  const b = parseInt(color.slice(5, 7), 16);
  ctx.fillStyle = `rgba(${r}, ${g}, ${b}, ${fillOpacity})`;
  ctx.fill();
  
  // Stroke with dashed line
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.setLineDash([5, 5]);
  ctx.stroke();
  
  // Draw label at centroid
  const centroid = calculateCentroid(points);
  ctx.font = 'bold 12px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto';
  ctx.fillStyle = color;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, centroid.x, centroid.y);
  
  ctx.restore();
}

/**
 * Draw a connection line between two points (for spatial relationships)
 */
export function drawConnectionLine(
  ctx: CanvasRenderingContext2D,
  from: Point2D,
  to: Point2D,
  label: string,
  color: string = COLORS.warning,
  transform: CanvasTransform = { scale: 1, offsetX: 0, offsetY: 0 }
): void {
  ctx.save();
  ctx.translate(transform.offsetX, transform.offsetY);
  ctx.scale(transform.scale, transform.scale);
  
  // Draw dashed line
  ctx.beginPath();
  ctx.moveTo(from.x, from.y);
  ctx.lineTo(to.x, to.y);
  ctx.strokeStyle = color;
  ctx.lineWidth = 2;
  ctx.setLineDash([8, 4]);
  ctx.stroke();
  
  // Draw label at midpoint
  const midX = (from.x + to.x) / 2;
  const midY = (from.y + to.y) / 2;
  
  ctx.font = '12px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto';
  const textMetrics = ctx.measureText(label);
  
  ctx.fillStyle = color;
  ctx.fillRect(midX - textMetrics.width / 2 - 4, midY - 10, textMetrics.width + 8, 20);
  
  ctx.fillStyle = '#FFFFFF';
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(label, midX, midY);
  
  ctx.restore();
}

/**
 * Draw PPE status indicators
 */
export function drawPPEStatus(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  status: { helmet: boolean; vest: boolean; harness: boolean },
  transform: CanvasTransform = { scale: 1, offsetX: 0, offsetY: 0 }
): void {
  ctx.save();
  ctx.translate(transform.offsetX, transform.offsetY);
  ctx.scale(transform.scale, transform.scale);
  
  const iconSize = 16;
  const spacing = 4;
  const items = [
    { icon: 'H', present: status.helmet, label: '安全帽' },
    { icon: 'V', present: status.vest, label: '反光背心' },
    { icon: 'S', present: status.harness, label: '安全带' },
  ];
  
  items.forEach((item, index) => {
    const itemX = x + index * (iconSize + spacing);
    const itemY = y;
    
    // Draw circle background
    ctx.beginPath();
    ctx.arc(itemX + iconSize / 2, itemY + iconSize / 2, iconSize / 2, 0, Math.PI * 2);
    ctx.fillStyle = item.present ? COLORS.helmet : COLORS.warning;
    ctx.fill();
    
    // Draw text
    ctx.fillStyle = '#FFFFFF';
    ctx.font = 'bold 10px -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto';
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillText(item.icon, itemX + iconSize / 2, itemY + iconSize / 2);
  });
  
  ctx.restore();
}

/**
 * Calculate centroid of a polygon
 */
function calculateCentroid(points: Point2D[]): Point2D {
  let cx = 0;
  let cy = 0;
  let a = 0;
  
  for (let i = 0; i < points.length; i++) {
    const j = (i + 1) % points.length;
    const factor = points[i].x * points[j].y - points[j].x * points[i].y;
    cx += (points[i].x + points[j].x) * factor;
    cy += (points[i].y + points[j].y) * factor;
    a += factor;
  }
  
  a = a / 2;
  cx = cx / (6 * a);
  cy = cy / (6 * a);
  
  return { x: cx, y: cy };
}

/**
 * Get color for detection type
 */
export function getDetectionColor(type: string): string {
  switch (type) {
    case 'person':
      return COLORS.person;
    case 'helmet':
    case 'vest':
    case 'guardrail':
      return COLORS.helmet;
    case 'edge':
    case 'opening':
      return COLORS.edge;
    default:
      return COLORS.primary;
  }
}

/**
 * Transform mouse coordinates to canvas coordinates with zoom/pan
 */
export function transformPoint(
  x: number,
  y: number,
  transform: CanvasTransform
): Point2D {
  return {
    x: (x - transform.offsetX) / transform.scale,
    y: (y - transform.offsetY) / transform.scale,
  };
}

/**
 * Check if point is inside bounding box
 */
export function isPointInBBox(
  point: Point2D,
  bbox: BoundingBox,
  transform: CanvasTransform
): boolean {
  const transformed = transformPoint(point.x, point.y, transform);
  return (
    transformed.x >= bbox.x &&
    transformed.x <= bbox.x + bbox.width &&
    transformed.y >= bbox.y &&
    transformed.y <= bbox.y + bbox.height
  );
}

/**
 * Calculate distance between two points in meters
 * (assuming pixel_to_meter ratio from camera calibration)
 */
export function calculateDistance(
  p1: Point2D,
  p2: Point2D,
  pixelToMeter: number = 0.01
): number {
  const dx = p2.x - p1.x;
  const dy = p2.y - p1.y;
  const pixelDistance = Math.sqrt(dx * dx + dy * dy);
  return pixelDistance * pixelToMeter;
}
