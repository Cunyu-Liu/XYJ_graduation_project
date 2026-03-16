/**
 * Detection Canvas Component
 * 
 * Interactive canvas for displaying detection results with:
 * - Bounding boxes for persons and PPE
 * - Polygon highlighting for hazard areas
 * - Zoom and pan support
 * - Hover tooltips
 */

import React, {
  useRef,
  useEffect,
  useState,
  useCallback,
  forwardRef,
  useImperativeHandle,
} from 'react';
import { Tooltip, Tag } from 'antd';
import type { DetectionItem, HazardArea, Point2D, RiskAssessment } from '../types/api';
import { RiskLevel } from '../types/api';
import {
  clearCanvas,
  drawBoundingBox,
  drawPolygon,
  drawConnectionLine,
  drawPPEStatus,
  getDetectionColor,
  CanvasTransform,
  transformPoint,
  isPointInBBox,
} from '../utils/canvas';

interface DetectionCanvasProps {
  imageUrl: string;
  detections: DetectionItem[];
  hazards: HazardArea[];
  assessments: RiskAssessment[];
  width?: number;
  height?: number;
  onDetectionClick?: (detection: DetectionItem) => void;
  onHazardClick?: (hazard: HazardArea) => void;
  highlightedIds?: string[];
  showPPEStatus?: boolean;
  showRiskConnections?: boolean;
  pixelToMeter?: number;
}

export interface DetectionCanvasRef {
  resetTransform: () => void;
  zoomIn: () => void;
  zoomOut: () => void;
  getTransform: () => CanvasTransform;
}

const DetectionCanvas = forwardRef<DetectionCanvasRef, DetectionCanvasProps>(
  (
    {
      imageUrl,
      detections,
      hazards,
      assessments,
      width = 800,
      height = 600,
      onDetectionClick,
      onHazardClick,
      highlightedIds = [],
      showPPEStatus = true,
      showRiskConnections = true,
      pixelToMeter = 0.01,
    },
    ref
  ) => {
    const canvasRef = useRef<HTMLCanvasElement>(null);
    const containerRef = useRef<HTMLDivElement>(null);
    const imageRef = useRef<HTMLImageElement | null>(null);
    
    const [transform, setTransform] = useState<CanvasTransform>({
      scale: 1,
      offsetX: 0,
      offsetY: 0,
    });
    const [isDragging, setIsDragging] = useState(false);
    const [dragStart, setDragStart] = useState<Point2D>({ x: 0, y: 0 });
    const [hoveredItem, setHoveredItem] = useState<{
      type: 'detection' | 'hazard';
      item: DetectionItem | HazardArea;
      x: number;
      y: number;
    } | null>(null);

    // Load image
    useEffect(() => {
      const img = new Image();
      img.crossOrigin = 'anonymous';
      img.onload = () => {
        imageRef.current = img;
        draw();
      };
      img.src = imageUrl;
    }, [imageUrl]);

    // Draw everything on canvas
    const draw = useCallback(() => {
      const canvas = canvasRef.current;
      if (!canvas || !imageRef.current) return;

      const ctx = canvas.getContext('2d');
      if (!ctx) return;

      // Clear canvas
      clearCanvas(ctx, width, height, '#F8FAFC');

      // Draw image
      const img = imageRef.current;
      ctx.save();
      ctx.translate(transform.offsetX, transform.offsetY);
      ctx.scale(transform.scale, transform.scale);
      ctx.drawImage(img, 0, 0, width, height);
      ctx.restore();

      // Draw hazard areas (polygons)
      hazards.forEach((hazard) => {
        const isHighlighted = highlightedIds.includes(hazard.id);
        const color = isHighlighted ? '#DC2626' : getDetectionColor(hazard.type);
        
        if (hazard.polygon.length >= 3) {
          drawPolygon(
            ctx,
            hazard.polygon,
            hazard.type === 'edge' ? '临边区域' : '洞口',
            color,
            transform,
            isHighlighted ? 0.4 : 0.2
          );
        }
      });

      // Draw risk connections
      if (showRiskConnections) {
        assessments.forEach((assessment) => {
          if (assessment.risk_level >= RiskLevel.HIGH && assessment.entities.length >= 2) {
            // Find connected entities
            const entity1 = detections.find((d) => d.id === assessment.entities[0]);
            const entity2 = [...detections, ...hazards].find(
              (e) => 'polygon' in e ? e.id === assessment.entities[1] : e.id === assessment.entities[1]
            );

            if (entity1 && entity2) {
              const p1 = {
                x: entity1.bbox.x + entity1.bbox.width / 2,
                y: entity1.bbox.y + entity1.bbox.height / 2,
              };
              const p2 = 'polygon' in entity2 && entity2.polygon.length > 0
                ? entity2.polygon[0]
                : { x: entity1.bbox.x + 100, y: entity1.bbox.y };

              const distance = Math.sqrt(
                Math.pow(p2.x - p1.x, 2) + Math.pow(p2.y - p1.y, 2)
              );
              const meters = distance * pixelToMeter;

              drawConnectionLine(
                ctx,
                p1,
                p2,
                `${meters.toFixed(1)}m`,
                '#DC2626',
                transform
              );
            }
          }
        });
      }

      // Draw detection boxes
      detections.forEach((detection) => {
        const isHighlighted = highlightedIds.includes(detection.id);
        const color = getDetectionColor(detection.type);
        const label = detection.type === 'person' 
          ? `工人${detection.track_id || ''}` 
          : detection.type;

        drawBoundingBox(
          ctx,
          detection.bbox,
          label,
          detection.confidence,
          color,
          transform,
          isHighlighted
        );

        // Draw PPE status for persons
        if (showPPEStatus && detection.type === 'person' && detection.ppe_status) {
          drawPPEStatus(
            ctx,
            detection.bbox.x + detection.bbox.width + 5,
            detection.bbox.y,
            detection.ppe_status,
            transform
          );
        }
      });
    }, [
      detections,
      hazards,
      assessments,
      highlightedIds,
      showPPEStatus,
      showRiskConnections,
      transform,
      width,
      height,
      pixelToMeter,
    ]);

    // Redraw when dependencies change
    useEffect(() => {
      draw();
    }, [draw]);

    // Expose methods via ref
    useImperativeHandle(ref, () => ({
      resetTransform: () => {
        setTransform({ scale: 1, offsetX: 0, offsetY: 0 });
      },
      zoomIn: () => {
        setTransform((t) => ({ ...t, scale: Math.min(t.scale * 1.2, 5) }));
      },
      zoomOut: () => {
        setTransform((t) => ({ ...t, scale: Math.max(t.scale / 1.2, 0.5) }));
      },
      getTransform: () => transform,
    }));

    // Mouse event handlers
    const handleMouseDown = (e: React.MouseEvent) => {
      const rect = canvasRef.current?.getBoundingClientRect();
      if (!rect) return;

      setIsDragging(true);
      setDragStart({
        x: e.clientX - rect.left,
        y: e.clientY - rect.top,
      });
    };

    const handleMouseMove = (e: React.MouseEvent) => {
      const rect = canvasRef.current?.getBoundingClientRect();
      if (!rect) return;

      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      if (isDragging) {
        const dx = mouseX - dragStart.x;
        const dy = mouseY - dragStart.y;
        
        setTransform((t) => ({
          ...t,
          offsetX: t.offsetX + dx,
          offsetY: t.offsetY + dy,
        }));
        
        setDragStart({ x: mouseX, y: mouseY });
      } else {
        // Check for hover
        const point = transformPoint(mouseX, mouseY, transform);
        
        // Check detections
        for (const detection of detections) {
          if (isPointInBBox(point, detection.bbox, { scale: 1, offsetX: 0, offsetY: 0 })) {
            setHoveredItem({
              type: 'detection',
              item: detection,
              x: e.clientX,
              y: e.clientY,
            });
            return;
          }
        }
        
        setHoveredItem(null);
      }
    };

    const handleMouseUp = () => {
      setIsDragging(false);
    };

    const handleClick = (e: React.MouseEvent) => {
      if (isDragging) return;
      
      const rect = canvasRef.current?.getBoundingClientRect();
      if (!rect) return;

      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;
      const point = transformPoint(mouseX, mouseY, transform);

      // Check detections
      for (const detection of detections) {
        if (isPointInBBox(point, detection.bbox, { scale: 1, offsetX: 0, offsetY: 0 })) {
          onDetectionClick?.(detection);
          return;
        }
      }
    };

    const handleWheel = (e: React.WheelEvent) => {
      e.preventDefault();
      
      const rect = canvasRef.current?.getBoundingClientRect();
      if (!rect) return;

      const mouseX = e.clientX - rect.left;
      const mouseY = e.clientY - rect.top;

      // Calculate zoom
      const delta = e.deltaY > 0 ? 0.9 : 1.1;
      const newScale = Math.max(0.5, Math.min(5, transform.scale * delta));

      // Adjust offset to zoom towards mouse position
      const scaleRatio = newScale / transform.scale;
      const newOffsetX = mouseX - (mouseX - transform.offsetX) * scaleRatio;
      const newOffsetY = mouseY - (mouseY - transform.offsetY) * scaleRatio;

      setTransform({
        scale: newScale,
        offsetX: newOffsetX,
        offsetY: newOffsetY,
      });
    };

    return (
      <div ref={containerRef} style={{ position: 'relative', width, height }}>
        <canvas
          ref={canvasRef}
          width={width}
          height={height}
          style={{
            cursor: isDragging ? 'grabbing' : hoveredItem ? 'pointer' : 'grab',
            border: '1px solid #E5E7EB',
            borderRadius: '8px',
          }}
          onMouseDown={handleMouseDown}
          onMouseMove={handleMouseMove}
          onMouseUp={handleMouseUp}
          onMouseLeave={handleMouseUp}
          onClick={handleClick}
          onWheel={handleWheel}
        />
        
        {/* Hover Tooltip */}
        {hoveredItem && (
          <div
            style={{
              position: 'fixed',
              left: hoveredItem.x + 10,
              top: hoveredItem.y + 10,
              zIndex: 1000,
              pointerEvents: 'none',
            }}
          >
            {hoveredItem.type === 'detection' && (
              <Tooltip
                title={
                  <div>
                    <div>类别: {(hoveredItem.item as DetectionItem).type}</div>
                    <div>
                      置信度: {((hoveredItem.item as DetectionItem).confidence * 100).toFixed(1)}%
                    </div>
                    {(hoveredItem.item as DetectionItem).ppe_status && (
                      <div style={{ marginTop: 4 }}>
                        <Tag color={(hoveredItem.item as DetectionItem).ppe_status?.helmet ? 'success' : 'error'}>
                          安全帽
                        </Tag>
                        <Tag color={(hoveredItem.item as DetectionItem).ppe_status?.vest ? 'success' : 'error'}>
                          背心
                        </Tag>
                        <Tag color={(hoveredItem.item as DetectionItem).ppe_status?.harness ? 'success' : 'error'}>
                          安全带
                        </Tag>
                      </div>
                    )}
                  </div>
                }
                open
              >
                <span />
              </Tooltip>
            )}
          </div>
        )}
      </div>
    );
  }
);

DetectionCanvas.displayName = 'DetectionCanvas';

export default DetectionCanvas;
