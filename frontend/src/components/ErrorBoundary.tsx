/**
 * Error Boundary Component
 * 
 * Catches React component errors and displays a fallback UI
 * instead of crashing the entire application.
 */

import React, { Component, ErrorInfo, ReactNode } from 'react';
import { Button, Result, Typography, Space, Card } from 'antd';
import { ReloadOutlined, BugOutlined, FileTextOutlined } from '@ant-design/icons';

const { Text, Paragraph } = Typography;

interface Props {
  children: ReactNode;
  fallback?: ReactNode;
  onReset?: () => void;
}

interface State {
  hasError: boolean;
  error: Error | null;
  errorInfo: ErrorInfo | null;
}

export class ErrorBoundary extends Component<Props, State> {
  constructor(props: Props) {
    super(props);
    this.state = {
      hasError: false,
      error: null,
      errorInfo: null,
    };
  }

  static getDerivedStateFromError(error: Error): State {
    return {
      hasError: true,
      error,
      errorInfo: null,
    };
  }

  componentDidCatch(error: Error, errorInfo: ErrorInfo) {
    console.error('ErrorBoundary caught an error:', error, errorInfo);
    this.setState({
      error,
      errorInfo,
    });
    
    // Log to error tracking service in production
    // errorTracker.captureException(error, { extra: errorInfo });
  }

  handleReset = () => {
    this.setState({
      hasError: false,
      error: null,
      errorInfo: null,
    });
    this.props.onReset?.();
  };

  handleReload = () => {
    window.location.reload();
  };

  handleExportError = () => {
    const { error, errorInfo } = this.state;
    const errorData = {
      timestamp: new Date().toISOString(),
      userAgent: navigator.userAgent,
      url: window.location.href,
      error: {
        name: error?.name,
        message: error?.message,
        stack: error?.stack,
      },
      componentStack: errorInfo?.componentStack,
    };
    
    const blob = new Blob([JSON.stringify(errorData, null, 2)], {
      type: 'application/json',
    });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `error-log-${Date.now()}.json`;
    a.click();
    URL.revokeObjectURL(url);
  };

  render() {
    if (this.state.hasError) {
      // Custom fallback UI
      if (this.props.fallback) {
        return <>{this.props.fallback}</>;
      }

      return (
        <div
          style={{
            minHeight: '100vh',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
            padding: '24px',
            background: '#F8FAFC',
          }}
        >
          <Card style={{ maxWidth: 800, width: '100%' }}>
            <Result
              status="error"
              title="页面发生错误"
              subTitle="抱歉，应用程序遇到了意外错误。请尝试刷新页面或导出错误日志联系技术支持。"
              icon={<BugOutlined />}
              extra={
                <Space>
                  <Button
                    type="primary"
                    icon={<ReloadOutlined />}
                    onClick={this.handleReset}
                  >
                    重试
                  </Button>
                  <Button icon={<ReloadOutlined />} onClick={this.handleReload}>
                    刷新页面
                  </Button>
                  <Button
                    icon={<FileTextOutlined />}
                    onClick={this.handleExportError}
                  >
                    导出错误日志
                  </Button>
                </Space>
              }
            >
              <div style={{ background: '#F3F4F6', padding: '16px', borderRadius: '8px' }}>
                <Paragraph>
                  <Text strong>错误信息：</Text>
                  <br />
                  <code style={{ color: '#DC2626' }}>
                    {this.state.error?.toString()}
                  </code>
                </Paragraph>
                
                {process.env.NODE_ENV === 'development' && this.state.errorInfo && (
                  <details style={{ marginTop: '16px' }}>
                    <summary style={{ cursor: 'pointer', color: '#6B7280' }}>
                      组件堆栈（开发模式）
                    </summary>
                    <pre
                      style={{
                        marginTop: '16px',
                        padding: '16px',
                        background: '#1F2937',
                        color: '#F3F4F6',
                        borderRadius: '4px',
                        overflow: 'auto',
                        fontSize: '12px',
                      }}
                    >
                      {this.state.errorInfo.componentStack}
                    </pre>
                  </details>
                )}
              </div>
            </Result>
          </Card>
        </div>
      );
    }

    return this.props.children;
  }
}

/**
 * Hook version for functional components with error recovery
 */
export function useErrorHandler() {
  const [error, setError] = React.useState<Error | null>(null);

  if (error) {
    throw error;
  }

  return {
    handleError: (err: Error) => setError(err),
    clearError: () => setError(null),
  };
}
