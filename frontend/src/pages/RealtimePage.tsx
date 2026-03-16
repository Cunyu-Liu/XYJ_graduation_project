/**
 * Realtime Monitoring Page - Premium Design
 * Real-time monitoring dashboard with Swiss minimalist aesthetic
 */

import React, { useEffect, useState } from 'react';
import {
  Row,
  Col,
  Card,
  Statistic,
  Timeline,
  Badge,
  Alert,
  Button,
} from 'antd';
import {
  Video,
  AlertTriangle,
  CheckCircle2,
  Clock,
  RefreshCw,
  Bell,
  Activity,
  Shield,
  Wifi,
  WifiOff,
  Circle,
} from 'lucide-react';
import { useWebSocket } from '../hooks/useWebSocket';
import { useRealtimeStore } from '../store/useStore';
import VideoStream from '../components/VideoStream';
import { formatRelativeTime, getRiskLevelColor, getRiskLevelName } from '../utils/format';
import type { CameraStream, RiskEvent, RealtimeStats } from '../types/api';
import { RiskLevel } from '../types/api';

// Mock camera data
const MOCK_CAMERAS: CameraStream[] = [
  { id: 'cam_01', name: '主入口', url: '/api/stream/cam_01', status: 'online', is_main: true },
  { id: 'cam_02', name: 'A区临边', url: '/api/stream/cam_02', status: 'online', is_main: false },
  { id: 'cam_03', name: 'B区洞口', url: '/api/stream/cam_03', status: 'online', is_main: false },
  { id: 'cam_04', name: '塔吊作业区', url: '/api/stream/cam_04', status: 'online', is_main: false },
  { id: 'cam_05', name: '材料堆放区', url: '/api/stream/cam_05', status: 'online', is_main: false },
  { id: 'cam_06', name: '宿舍区', url: '/api/stream/cam_06', status: 'online', is_main: false },
];

// Mock risk events
const MOCK_EVENTS: RiskEvent[] = [
  {
    id: 'evt_001',
    timestamp: new Date(Date.now() - 5 * 60 * 1000).toISOString(),
    camera_id: 'cam_02',
    camera_name: 'A区临边',
    risk_level: RiskLevel.CRITICAL,
    description: '检测到工人未系安全带靠近临边区域',
    detection_id: 'det_001',
  },
  {
    id: 'evt_002',
    timestamp: new Date(Date.now() - 15 * 60 * 1000).toISOString(),
    camera_id: 'cam_03',
    camera_name: 'B区洞口',
    risk_level: RiskLevel.HIGH,
    description: '洞口防护栏缺失',
    detection_id: 'det_002',
  },
  {
    id: 'evt_003',
    timestamp: new Date(Date.now() - 30 * 60 * 1000).toISOString(),
    camera_id: 'cam_01',
    camera_name: '主入口',
    risk_level: RiskLevel.MEDIUM,
    description: '工人进入场地未佩戴安全帽',
    detection_id: 'det_003',
  },
];

// Risk level configuration
const RISK_CONFIG: Record<number, { color: string; bgColor: string; icon: any; label: string }> = {
  [RiskLevel.NONE]: {
    color: '#059669',
    bgColor: '#d1fae5',
    icon: CheckCircle2,
    label: '安全',
  },
  [RiskLevel.LOW]: {
    color: '#059669',
    bgColor: '#d1fae5',
    icon: CheckCircle2,
    label: '低风险',
  },
  [RiskLevel.MEDIUM]: {
    color: '#d97706',
    bgColor: '#fef3c7',
    icon: AlertTriangle,
    label: '中风险',
  },
  [RiskLevel.HIGH]: {
    color: '#dc2626',
    bgColor: '#fee2e2',
    icon: AlertTriangle,
    label: '高风险',
  },
  [RiskLevel.CRITICAL]: {
    color: '#991b1b',
    bgColor: '#fecaca',
    icon: AlertTriangle,
    label: '严重',
  },
};

const RealtimePage: React.FC = () => {
  const [mainCameraId, setMainCameraId] = useState<string>('cam_01');
  const [cameras, setCameras] = useState<CameraStream[]>(MOCK_CAMERAS);
  const [events, setEvents] = useState<RiskEvent[]>(MOCK_EVENTS);
  const [stats, setStats] = useState<RealtimeStats>({
    total_detections: 128,
    active_alerts: 3,
    compliance_rate: 0.976,
    avg_processing_time_ms: 45,
  });

  const { isConnected } = useWebSocket({
    url: process.env.REACT_APP_WS_URL || 'ws://localhost:8000/ws/realtime',
    autoConnect: true,
  });

  const mainCamera = cameras.find((c) => c.id === mainCameraId) || cameras[0];
  const otherCameras = cameras.filter((c) => c.id !== mainCameraId);

  // Simulate real-time updates
  useEffect(() => {
    const interval = setInterval(() => {
      setStats((prev) => ({
        ...prev,
        total_detections: prev.total_detections + Math.floor(Math.random() * 3),
      }));
    }, 5000);

    return () => clearInterval(interval);
  }, []);

  return (
    <div style={{ maxWidth: 1600, margin: '0 auto' }}>
      {/* Stats Row */}
      <Row gutter={[16, 16]} style={{ marginBottom: 'var(--space-5)' }}>
        <Col xs={12} lg={6}>
          <Card bodyStyle={{ padding: 'var(--space-5)' }}>
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: 'var(--space-4)' }}>
              <div style={{
                width: 44,
                height: 44,
                background: 'var(--color-bg-secondary)',
                borderRadius: 'var(--radius-md)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0,
              }}>
                <Video size={22} color="var(--color-text-primary)" />
              </div>
              <div>
                <p style={{
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'var(--color-text-tertiary)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                  margin: '0 0 var(--space-1)',
                }}>
                  今日检测
                </p>
                <p style={{
                  fontSize: 'var(--text-2xl)',
                  fontWeight: 700,
                  color: 'var(--color-text-primary)',
                  lineHeight: 1.2,
                }}>
                  {stats.total_detections.toLocaleString()}
                </p>
              </div>
            </div>
          </Card>
        </Col>

        <Col xs={12} lg={6}>
          <Card bodyStyle={{ padding: 'var(--space-5)' }}>
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: 'var(--space-4)' }}>
              <div style={{
                width: 44,
                height: 44,
                background: 'rgba(220, 38, 38, 0.1)',
                borderRadius: 'var(--radius-md)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0,
              }}>
                <AlertTriangle size={22} color="var(--color-danger)" />
              </div>
              <div>
                <p style={{
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'var(--color-text-tertiary)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                  margin: '0 0 var(--space-1)',
                }}>
                  风险告警
                </p>
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                  <p style={{
                    fontSize: 'var(--text-2xl)',
                    fontWeight: 700,
                    color: 'var(--color-danger)',
                    lineHeight: 1.2,
                  }}>
                    {stats.active_alerts}
                  </p>
                  {events.filter((e) => e.risk_level >= RiskLevel.HIGH).length > 0 && (
                    <span style={{
                      padding: '2px 8px',
                      background: 'var(--color-danger)',
                      color: 'white',
                      fontSize: 'var(--text-xs)',
                      fontWeight: 700,
                      borderRadius: 'var(--radius-full)',
                    }}>
                      {events.filter((e) => e.risk_level >= RiskLevel.HIGH).length}
                    </span>
                  )}
                </div>
              </div>
            </div>
          </Card>
        </Col>

        <Col xs={12} lg={6}>
          <Card bodyStyle={{ padding: 'var(--space-5)' }}>
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: 'var(--space-4)' }}>
              <div style={{
                width: 44,
                height: 44,
                background: 'rgba(5, 150, 105, 0.1)',
                borderRadius: 'var(--radius-md)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0,
              }}>
                <Shield size={22} color="var(--color-success)" />
              </div>
              <div>
                <p style={{
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'var(--color-text-tertiary)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                  margin: '0 0 var(--space-1)',
                }}>
                  合规率
                </p>
                <p style={{
                  fontSize: 'var(--text-2xl)',
                  fontWeight: 700,
                  color: 'var(--color-success)',
                  lineHeight: 1.2,
                }}>
                  {(stats.compliance_rate * 100).toFixed(1)}%
                </p>
              </div>
            </div>
          </Card>
        </Col>

        <Col xs={12} lg={6}>
          <Card bodyStyle={{ padding: 'var(--space-5)' }}>
            <div style={{ display: 'flex', alignItems: 'flex-start', gap: 'var(--space-4)' }}>
              <div style={{
                width: 44,
                height: 44,
                background: 'var(--color-bg-secondary)',
                borderRadius: 'var(--radius-md)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                flexShrink: 0,
              }}>
                <Activity size={22} color="var(--color-text-primary)" />
              </div>
              <div>
                <p style={{
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'var(--color-text-tertiary)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                  margin: '0 0 var(--space-1)',
                }}>
                  平均处理时间
                </p>
                <p style={{
                  fontSize: 'var(--text-2xl)',
                  fontWeight: 700,
                  color: 'var(--color-text-primary)',
                  lineHeight: 1.2,
                }}>
                  {stats.avg_processing_time_ms}
                  <span style={{
                    fontSize: 'var(--text-sm)',
                    fontWeight: 500,
                    color: 'var(--color-text-tertiary)',
                    marginLeft: 4,
                  }}>
                    ms
                  </span>
                </p>
              </div>
            </div>
          </Card>
        </Col>
      </Row>

      {/* Main Content */}
      <Row gutter={[16, 16]}>
        {/* Video Grid */}
        <Col xs={24} lg={16}>
          <Row gutter={[16, 16]}>
            {/* Main Camera */}
            <Col span={24}>
              <Card 
                bodyStyle={{ padding: 0 }}
                title={
                  <div style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'space-between',
                    width: '100%',
                  }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)' }}>
                      <Video size={18} color="var(--color-text-primary)" />
                      <span style={{ fontWeight: 600 }}>{mainCamera.name}</span>
                      <span style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 6,
                        padding: '4px 10px',
                        background: 'rgba(5, 150, 105, 0.1)',
                        borderRadius: 'var(--radius-full)',
                      }}>
                        <Circle size={6} fill="#059669" color="#059669" />
                        <span style={{
                          fontSize: 'var(--text-xs)',
                          fontWeight: 600,
                          color: 'var(--color-success)',
                        }}>
                          在线
                        </span>
                      </span>
                    </div>
                    <div style={{
                      display: 'flex',
                      alignItems: 'center',
                      gap: 'var(--space-2)',
                    }}>
                      {isConnected ? (
                        <Wifi size={16} color="var(--color-success)" />
                      ) : (
                        <WifiOff size={16} color="var(--color-danger)" />
                      )}
                    </div>
                  </div>
                }
              >
                <VideoStream
                  cameraId={mainCamera.id}
                  name={mainCamera.name}
                  url={mainCamera.url}
                  isMain={true}
                  width={900}
                  height={500}
                />
              </Card>
            </Col>

            {/* Other Cameras */}
            {otherCameras.map((camera) => (
              <Col xs={12} lg={8} key={camera.id}>
                <div 
                  onClick={() => setMainCameraId(camera.id)}
                  style={{ 
                    cursor: 'pointer',
                    transition: 'transform var(--transition-fast)',
                  }}
                >
                  <Card 
                    bodyStyle={{ padding: 0 }}
                    title={
                      <div style={{
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'space-between',
                      }}>
                        <span style={{
                          fontSize: 'var(--text-sm)',
                          fontWeight: 600,
                        }}>
                          {camera.name}
                        </span>
                        <Circle size={6} fill="#059669" color="#059669" />
                      </div>
                    }
                  >
                    <VideoStream
                      cameraId={camera.id}
                      name={camera.name}
                      url={camera.url}
                      isMain={false}
                      width={280}
                      height={180}
                    />
                  </Card>
                </div>
              </Col>
            ))}
          </Row>
        </Col>

        {/* Risk Events Timeline */}
        <Col xs={24} lg={8}>
          <Card
            title={
              <div style={{
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'space-between',
                width: '100%',
              }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                  <Bell size={18} color="var(--color-text-primary)" />
                  <span style={{ fontWeight: 600 }}>风险事件</span>
                  {events.length > 0 && (
                    <span style={{
                      padding: '2px 8px',
                      background: 'var(--color-danger)',
                      color: 'white',
                      fontSize: 'var(--text-xs)',
                      fontWeight: 700,
                      borderRadius: 'var(--radius-full)',
                    }}>
                      {events.length}
                    </span>
                  )}
                </div>
                <button
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    gap: 'var(--space-1)',
                    padding: 'var(--space-2) var(--space-3)',
                    borderRadius: 'var(--radius-md)',
                    border: 'none',
                    background: 'transparent',
                    color: 'var(--color-text-tertiary)',
                    fontSize: 'var(--text-xs)',
                    fontWeight: 500,
                    cursor: 'pointer',
                    transition: 'all var(--transition-fast)',
                  }}
                  onMouseEnter={(e) => {
                    e.currentTarget.style.background = 'var(--color-bg-secondary)';
                    e.currentTarget.style.color = 'var(--color-text-secondary)';
                  }}
                  onMouseLeave={(e) => {
                    e.currentTarget.style.background = 'transparent';
                    e.currentTarget.style.color = 'var(--color-text-tertiary)';
                  }}
                >
                  <CheckCircle2 size={14} />
                  全部已读
                </button>
              </div>
            }
            bodyStyle={{ 
              padding: 'var(--space-4)',
              maxHeight: 680,
              overflowY: 'auto',
            }}
          >
            <Timeline
              mode="left"
              style={{ paddingLeft: 8 }}
            >
              {events.map((event) => {
                const config = RISK_CONFIG[event.risk_level] || RISK_CONFIG[RiskLevel.NONE];
                const Icon = config.icon;
                
                return (
                  <Timeline.Item
                    key={event.id}
                    color={config.color}
                    dot={
                      <div style={{
                        width: 32,
                        height: 32,
                        background: config.bgColor,
                        borderRadius: 'var(--radius-md)',
                        display: 'flex',
                        alignItems: 'center',
                        justifyContent: 'center',
                      }}>
                        <Icon size={16} color={config.color} />
                      </div>
                    }
                    label={
                      <span style={{
                        fontSize: 'var(--text-xs)',
                        color: 'var(--color-text-tertiary)',
                        fontWeight: 500,
                      }}>
                        {formatRelativeTime(event.timestamp)}
                      </span>
                    }
                  >
                    <div style={{
                      padding: 'var(--space-3)',
                      background: 'var(--color-bg-secondary)',
                      borderRadius: 'var(--radius-md)',
                      marginLeft: 'var(--space-2)',
                    }}>
                      <div style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 'var(--space-2)',
                        marginBottom: 'var(--space-2)',
                      }}>
                        <span style={{
                          padding: '2px 8px',
                          background: config.bgColor,
                          color: config.color,
                          fontSize: 'var(--text-xs)',
                          fontWeight: 700,
                          borderRadius: 'var(--radius-sm)',
                        }}>
                          {config.label}
                        </span>
                        <span style={{
                          fontSize: 'var(--text-sm)',
                          fontWeight: 600,
                          color: 'var(--color-text-primary)',
                        }}>
                          {event.camera_name}
                        </span>
                      </div>
                      <p style={{
                        fontSize: 'var(--text-sm)',
                        color: 'var(--color-text-secondary)',
                        margin: 0,
                        lineHeight: 1.5,
                      }}>
                        {event.description}
                      </p>
                    </div>
                  </Timeline.Item>
                );
              })}
            </Timeline>

            {!isConnected && (
              <Alert
                message="实时连接已断开"
                description="正在尝试重新连接..."
                type="warning"
                showIcon
                icon={<WifiOff size={16} />}
                action={
                  <Button size="small" icon={<RefreshCw size={14} />}>
                    重连
                  </Button>
                }
                style={{
                  marginTop: 'var(--space-4)',
                  borderRadius: 'var(--radius-md)',
                }}
              />
            )}
          </Card>
        </Col>
      </Row>
    </div>
  );
};

export default RealtimePage;
