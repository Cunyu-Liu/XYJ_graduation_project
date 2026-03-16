/**
 * Video Stream Component
 * 
 * Displays video feed with real-time detection overlay
 */

import React, { useRef, useEffect, useState } from 'react';
import { Card, Badge, Tooltip, Spin, Space } from 'antd';
import { VideoCameraOutlined, WarningOutlined } from '@ant-design/icons';
import type { DetectionItem, HazardArea, RiskLevel } from '../types/api';
import { RiskLevelColors } from '../types/api';

interface VideoStreamProps {
  cameraId: string;
  name: string;
  url: string;
  isMain?: boolean;
  detections?: DetectionItem[];
  hazards?: HazardArea[];
  riskLevel?: RiskLevel;
  lastUpdate?: string;
  onClick?: () => void;
  width?: number;
  height?: number;
}

const VideoStream: React.FC<VideoStreamProps> = ({
  cameraId,
  name,
  url,
  isMain = false,
  detections = [],
  hazards = [],
  riskLevel,
  lastUpdate,
  onClick,
  width = 400,
  height = 300,
}) => {
  const videoRef = useRef<HTMLVideoElement>(null);
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [isLoading, setIsLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  // Load video stream
  useEffect(() => {
    const video = videoRef.current;
    if (!video) return;

    video.src = url;
    video.load();

    video.onloadeddata = () => {
      setIsLoading(false);
    };

    video.onerror = () => {
      setError('视频流加载失败');
      setIsLoading(false);
    };

    return () => {
      video.pause();
      video.src = '';
    };
  }, [url]);

  // Draw detection overlay
  useEffect(() => {
    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    let animationId: number;

    const draw = () => {
      // Match canvas size to video
      if (canvas.width !== video.videoWidth) {
        canvas.width = video.videoWidth;
        canvas.height = video.videoHeight;
      }

      // Clear canvas
      ctx.clearRect(0, 0, canvas.width, canvas.height);

      // Draw detection boxes
      detections.forEach((detection) => {
        const { x, y, width: w, height: h } = detection.bbox;
        
        ctx.strokeStyle = '#1E3A8A';
        ctx.lineWidth = 2;
        ctx.strokeRect(x, y, w, h);

        // Label
        ctx.fillStyle = '#1E3A8A';
        ctx.fillRect(x, y - 20, 100, 20);
        ctx.fillStyle = '#FFFFFF';
        ctx.font = '12px sans-serif';
        ctx.fillText(`${detection.type} ${(detection.confidence * 100).toFixed(0)}%`, x + 4, y - 6);
      });

      // Draw hazard areas
      hazards.forEach((hazard) => {
        if (hazard.polygon.length < 3) return;

        ctx.beginPath();
        ctx.moveTo(hazard.polygon[0].x, hazard.polygon[0].y);
        hazard.polygon.forEach((p, i) => {
          if (i > 0) ctx.lineTo(p.x, p.y);
        });
        ctx.closePath();

        ctx.fillStyle = 'rgba(220, 38, 38, 0.2)';
        ctx.fill();
        ctx.strokeStyle = '#DC2626';
        ctx.setLineDash([5, 5]);
        ctx.stroke();
        ctx.setLineDash([]);
      });

      animationId = requestAnimationFrame(draw);
    };

    draw();

    return () => {
      cancelAnimationFrame(animationId);
    };
  }, [detections, hazards]);

  const borderColor = riskLevel !== undefined ? RiskLevelColors[riskLevel] : '#E5E7EB';
  const isAlert = riskLevel !== undefined && riskLevel >= 3;

  return (
    <Card
      size="small"
      style={{
        border: `2px solid ${borderColor}`,
        borderRadius: '8px',
        cursor: onClick ? 'pointer' : 'default',
        boxShadow: isAlert ? `0 0 10px ${borderColor}` : 'none',
        animation: isAlert ? 'pulse 1s infinite' : 'none',
      }}
      onClick={onClick}
      title={
        <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center' }}>
          <Space>
            <VideoCameraOutlined />
            <span>{name}</span>
          </Space>
          {isAlert && (
            <Badge
              dot
              status="error"
              style={{ animation: 'blink 1s infinite' }}
            />
          )}
        </div>
      }
    >
      <div style={{ position: 'relative', width, height, background: '#000' }}>
        {isLoading && (
          <div
            style={{
              position: 'absolute',
              top: 0,
              left: 0,
              right: 0,
              bottom: 0,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              background: '#1F2937',
            }}
          >
            <Spin tip="加载中..." />
          </div>
        )}
        
        {error ? (
          <div
            style={{
              position: 'absolute',
              top: 0,
              left: 0,
              right: 0,
              bottom: 0,
              display: 'flex',
              alignItems: 'center',
              justifyContent: 'center',
              background: '#1F2937',
              color: '#DC2626',
            }}
          >
            <Space direction="vertical" align="center">
              <WarningOutlined style={{ fontSize: 24 }} />
              <span>{error}</span>
            </Space>
          </div>
        ) : (
          <>
            <video
              ref={videoRef}
              autoPlay
              muted
              playsInline
              style={{
                width: '100%',
                height: '100%',
                objectFit: 'contain',
              }}
            />
            <canvas
              ref={canvasRef}
              style={{
                position: 'absolute',
                top: 0,
                left: 0,
                width: '100%',
                height: '100%',
                pointerEvents: 'none',
              }}
            />
          </>
        )}

        {/* Last update time */}
        {lastUpdate && (
          <div
            style={{
              position: 'absolute',
              bottom: 8,
              right: 8,
              background: 'rgba(0,0,0,0.6)',
              color: '#FFF',
              padding: '2px 8px',
              borderRadius: '4px',
              fontSize: '12px',
            }}
          >
            {lastUpdate}
          </div>
        )}
      </div>
    </Card>
  );
};

export default VideoStream;
