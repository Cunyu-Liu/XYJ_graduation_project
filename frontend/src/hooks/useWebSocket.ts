/**
 * WebSocket Hook
 * 
 * Manages WebSocket connection for real-time monitoring with:
 * - Automatic reconnection with exponential backoff
 * - Heartbeat/ping-pong mechanism
 * - Message type handling
 */

import { useEffect, useRef, useCallback, useState } from 'react';
import { message } from 'antd';
import { useRealtimeStore } from '../store/useStore';
import type { WebSocketMessage, DetectionResult, RiskEvent } from '../types/api';

interface UseWebSocketOptions {
  url: string;
  autoConnect?: boolean;
  reconnectAttempts?: number;
  reconnectInterval?: number;
  heartbeatInterval?: number;
}

interface UseWebSocketReturn {
  isConnected: boolean;
  isConnecting: boolean;
  error: string | null;
  connect: () => void;
  disconnect: () => void;
  sendMessage: (data: any) => void;
}

export function useWebSocket({
  url,
  autoConnect = true,
  reconnectAttempts = 5,
  reconnectInterval = 3000,
  heartbeatInterval = 30000,
}: UseWebSocketOptions): UseWebSocketReturn {
  const ws = useRef<WebSocket | null>(null);
  const reconnectCount = useRef(0);
  const reconnectTimer = useRef<NodeJS.Timeout | null>(null);
  const heartbeatTimer = useRef<NodeJS.Timeout | null>(null);
  const isReconnecting = useRef(false);
  
  const [isConnected, setIsConnected] = useState(false);
  const [isConnecting, setIsConnecting] = useState(false);
  const [error, setError] = useState<string | null>(null);
  
  const { setConnectionStatus, addRiskEvent, updateCamera, setStats } = useRealtimeStore();

  // Cleanup function
  const cleanup = useCallback(() => {
    if (heartbeatTimer.current) {
      clearInterval(heartbeatTimer.current);
      heartbeatTimer.current = null;
    }
    if (reconnectTimer.current) {
      clearTimeout(reconnectTimer.current);
      reconnectTimer.current = null;
    }
  }, []);

  // Disconnect
  const disconnect = useCallback(() => {
    cleanup();
    isReconnecting.current = false;
    reconnectCount.current = 0;
    
    if (ws.current) {
      // Remove event listeners before closing
      ws.current.onclose = null;
      ws.current.onerror = null;
      ws.current.onmessage = null;
      ws.current.onopen = null;
      
      if (ws.current.readyState === WebSocket.OPEN) {
        ws.current.close(1000, 'Client disconnected');
      }
      ws.current = null;
    }
    
    setIsConnected(false);
    setIsConnecting(false);
    setConnectionStatus(false);
  }, [cleanup, setConnectionStatus]);

  // Handle incoming messages
  const handleMessage = useCallback((event: MessageEvent) => {
    try {
      const msg: WebSocketMessage = JSON.parse(event.data);
      
      switch (msg.type) {
        case 'detection':
          if (msg.data && msg.camera_id) {
            updateCamera({
              id: msg.camera_id,
              name: '', // Will be filled by parent
              url: '',
              status: 'online',
              is_main: false,
              last_detection: msg.data as DetectionResult,
            });
          }
          break;
          
        case 'alert':
          if (msg.data) {
            addRiskEvent(msg.data as RiskEvent);
            // Show browser notification if permitted
            if (Notification.permission === 'granted') {
              const event = msg.data as RiskEvent;
              new Notification('施工安全告警', {
                body: event.description,
                icon: '/logo192.png',
              });
            }
          }
          break;
          
        case 'stats':
          if (msg.data) {
            setStats(msg.data);
          }
          break;
          
        case 'pong':
          // Heartbeat response received
          break;
          
        default:
          console.log('Unknown message type:', msg);
      }
    } catch (err) {
      console.error('Failed to parse WebSocket message:', err);
    }
  }, [addRiskEvent, updateCamera, setStats]);

  // Connect
  const connect = useCallback(() => {
    if (ws.current?.readyState === WebSocket.OPEN) {
      console.log('WebSocket already connected');
      return;
    }
    
    if (isConnecting) {
      console.log('WebSocket already connecting');
      return;
    }
    
    setIsConnecting(true);
    setError(null);
    
    try {
      ws.current = new WebSocket(url);
      
      ws.current.onopen = () => {
        console.log('WebSocket connected');
        setIsConnected(true);
        setIsConnecting(false);
        reconnectCount.current = 0;
        isReconnecting.current = false;
        setConnectionStatus(true);
        
        // Start heartbeat
        heartbeatTimer.current = setInterval(() => {
          if (ws.current?.readyState === WebSocket.OPEN) {
            ws.current.send(JSON.stringify({ type: 'ping' }));
          }
        }, heartbeatInterval);
        
        // Request notification permission
        if (Notification.permission === 'default') {
          Notification.requestPermission();
        }
      };
      
      ws.current.onmessage = handleMessage;
      
      ws.current.onclose = (event) => {
        console.log('WebSocket closed:', event.code, event.reason);
        setIsConnected(false);
        setIsConnecting(false);
        setConnectionStatus(false);
        cleanup();
        
        // Attempt reconnection if not manually closed
        if (!isReconnecting.current && reconnectCount.current < reconnectAttempts) {
          isReconnecting.current = true;
          reconnectCount.current++;
          
          const backoffDelay = Math.min(
            reconnectInterval * Math.pow(2, reconnectCount.current - 1),
            30000 // Max 30 seconds
          );
          
          console.log(`Reconnecting in ${backoffDelay}ms (attempt ${reconnectCount.current})`);
          
          reconnectTimer.current = setTimeout(() => {
            isReconnecting.current = false;
            connect();
          }, backoffDelay);
        } else if (reconnectCount.current >= reconnectAttempts) {
          setError('连接已断开，请刷新页面重试');
          setConnectionStatus(false, 'Maximum reconnection attempts reached');
          message.error('WebSocket连接失败，请检查网络或刷新页面');
        }
      };
      
      ws.current.onerror = (error) => {
        console.error('WebSocket error:', error);
        setError('连接错误');
        setConnectionStatus(false, 'Connection error');
      };
      
    } catch (err) {
      console.error('Failed to create WebSocket:', err);
      setError('创建连接失败');
      setIsConnecting(false);
      setConnectionStatus(false, 'Failed to create connection');
    }
  }, [url, isConnecting, heartbeatInterval, reconnectAttempts, reconnectInterval, handleMessage, setConnectionStatus, cleanup]);

  // Send message
  const sendMessage = useCallback((data: any) => {
    if (ws.current?.readyState === WebSocket.OPEN) {
      ws.current.send(JSON.stringify(data));
    } else {
      console.warn('WebSocket not connected, cannot send message');
    }
  }, []);

  // Auto-connect on mount
  useEffect(() => {
    if (autoConnect) {
      connect();
    }
    
    return () => {
      disconnect();
    };
  }, [autoConnect, connect, disconnect]);

  return {
    isConnected,
    isConnecting,
    error,
    connect,
    disconnect,
    sendMessage,
  };
}
