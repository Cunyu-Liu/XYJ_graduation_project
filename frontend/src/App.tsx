/**
 * Main App Component - Premium Swiss Design
 * Minimalist, spa-like interface with Lucide icons
 */

import React, { Suspense, lazy, useState } from 'react';
import { BrowserRouter as Router, Routes, Route, Link, useLocation } from 'react-router-dom';
import {
  Layout,
  Menu,
  Dropdown,
  ConfigProvider,
  Drawer,
} from 'antd';
import {
  Shield,
  Camera,
  BookOpen,
  BarChart3,
  Bell,
  User,
  ChevronDown,
  Menu as MenuIcon,
  Settings,
  LogOut,
  Sparkles,
} from 'lucide-react';
import { ErrorBoundary } from './components/ErrorBoundary';
import { useUIStore, useRealtimeStore } from './store/useStore';

// Lazy load pages for code splitting
const DetectionPage = lazy(() => import('./pages/DetectionPage'));
const RealtimePage = lazy(() => import('./pages/RealtimePage'));
const KnowledgePage = lazy(() => import('./pages/KnowledgePage'));
const CostPage = lazy(() => import('./pages/CostPage'));

const { Header, Sider, Content } = Layout;

// Elegant theme configuration
const customTheme = {
  token: {
    colorPrimary: '#1c1917',
    colorSuccess: '#059669',
    colorWarning: '#d97706',
    colorError: '#dc2626',
    colorInfo: '#0369a1',
    borderRadius: 8,
    fontFamily: 'Inter, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif',
  },
};

// Loading fallback with elegant spinner
const PageLoading = () => (
  <div style={{ 
    height: '100vh', 
    display: 'flex', 
    alignItems: 'center', 
    justifyContent: 'center',
    background: 'var(--color-bg-primary)',
  }}>
    <div style={{
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      gap: 'var(--space-4)',
    }}>
      <div style={{
        width: 40,
        height: 40,
        border: '2px solid var(--color-bg-tertiary)',
        borderTopColor: 'var(--color-text-primary)',
        borderRadius: '50%',
        animation: 'spin 1s linear infinite',
      }} />
      <span style={{
        fontSize: 'var(--text-sm)',
        color: 'var(--color-text-tertiary)',
        fontWeight: 500,
      }}>
        加载中
      </span>
    </div>
    <style>{`
      @keyframes spin {
        to { transform: rotate(360deg); }
      }
    `}</style>
  </div>
);

// Navigation configuration with Lucide icons
const navigationItems = [
  {
    key: '/detection',
    icon: Shield,
    label: '智能检测',
    path: '/detection',
  },
  {
    key: '/realtime',
    icon: Camera,
    label: '实时监控',
    path: '/realtime',
  },
  {
    key: '/knowledge',
    icon: BookOpen,
    label: '知识库',
    path: '/knowledge',
  },
  {
    key: '/cost-analysis',
    icon: BarChart3,
    label: '成本分析',
    path: '/cost-analysis',
  },
];

// App Layout Component
const AppLayout: React.FC = () => {
  const location = useLocation();
  const { sidebarCollapsed, toggleSidebar } = useUIStore();
  const { unreadAlerts } = useRealtimeStore();
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const currentKey = location.pathname;

  // User menu items with icons
  const userMenuItems: any[] = [
    { 
      key: 'profile', 
      label: (
        <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <User size={16} />
          个人中心
        </span>
      ),
    },
    { 
      key: 'settings', 
      label: (
        <span style={{ display: 'flex', alignItems: 'center', gap: 8 }}>
          <Settings size={16} />
          系统设置
        </span>
      ),
    },
    { type: 'divider' as const },
    { 
      key: 'logout', 
      label: (
        <span style={{ display: 'flex', alignItems: 'center', gap: 8, color: 'var(--color-danger)' }}>
          <LogOut size={16} />
          退出登录
        </span>
      ),
    },
  ];

  // Sidebar content component
  const SidebarContent = ({ isMobile = false }: { isMobile?: boolean }) => (
    <div style={{
      height: '100%',
      display: 'flex',
      flexDirection: 'column',
      background: 'var(--color-bg-elevated)',
    }}>
      {/* Logo Section */}
      <div style={{
        height: 72,
        display: 'flex',
        alignItems: 'center',
        justifyContent: sidebarCollapsed && !isMobile ? 'center' : 'flex-start',
        padding: sidebarCollapsed && !isMobile ? 0 : '0 var(--space-5)',
        borderBottom: '1px solid var(--color-bg-tertiary)',
        gap: 'var(--space-3)',
      }}>
        <div style={{
          width: 36,
          height: 36,
          background: 'var(--color-text-primary)',
          borderRadius: 'var(--radius-md)',
          display: 'flex',
          alignItems: 'center',
          justifyContent: 'center',
          flexShrink: 0,
        }}>
          <Sparkles size={20} color="white" />
        </div>
        {(!sidebarCollapsed || isMobile) && (
          <div style={{
            display: 'flex',
            flexDirection: 'column',
          }}>
            <span style={{
              fontSize: 'var(--text-base)',
              fontWeight: 600,
              color: 'var(--color-text-primary)',
              letterSpacing: '-0.01em',
              lineHeight: 1.2,
            }}>
              施工安全VLM
            </span>
            <span style={{
              fontSize: 'var(--text-xs)',
              color: 'var(--color-text-tertiary)',
              fontWeight: 500,
            }}>
              AI智能检测系统
            </span>
          </div>
        )}
      </div>

      {/* Navigation */}
      <div style={{ flex: 1, padding: 'var(--space-3)', overflowY: 'auto' }}>
        <Menu
          mode="inline"
          selectedKeys={[currentKey]}
          inlineCollapsed={sidebarCollapsed && !isMobile}
          style={{
            border: 'none',
            background: 'transparent',
          }}
          items={navigationItems.map((item) => {
            const IconComponent = item.icon;
            return {
              key: item.key,
              icon: (
                <span style={{ 
                  display: 'flex', 
                  alignItems: 'center', 
                  justifyContent: 'center',
                  width: 20,
                }}>
                  <IconComponent 
                    size={18} 
                    color={currentKey === item.key ? 'white' : 'var(--color-text-secondary)'}
                    strokeWidth={currentKey === item.key ? 2 : 1.5}
                  />
                </span>
              ),
              label: <Link to={item.path} style={{ 
                color: 'inherit', 
                textDecoration: 'none',
                fontWeight: currentKey === item.key ? 500 : 400,
              }}>{item.label}</Link>,
            };
          })}
        />
      </div>

      {/* Bottom Section */}
      {(!sidebarCollapsed || isMobile) && (
        <div style={{
          padding: 'var(--space-4) var(--space-5)',
          borderTop: '1px solid var(--color-bg-tertiary)',
        }}>
          <div style={{
            padding: 'var(--space-3) var(--space-4)',
            background: 'var(--color-bg-secondary)',
            borderRadius: 'var(--radius-md)',
            display: 'flex',
            alignItems: 'center',
            gap: 'var(--space-3)',
          }}>
            <div style={{
              width: 8,
              height: 8,
              background: 'var(--color-success)',
              borderRadius: '50%',
              animation: 'pulse 2s ease-in-out infinite',
            }} />
            <span style={{
              fontSize: 'var(--text-sm)',
              color: 'var(--color-text-secondary)',
              fontWeight: 500,
            }}>
              系统运行正常
            </span>
          </div>
        </div>
      )}
    </div>
  );

  return (
    <Layout style={{ minHeight: '100vh', background: 'var(--color-bg-primary)' }}>
      {/* Desktop Sidebar */}
      <Sider
        trigger={null}
        collapsible
        collapsed={sidebarCollapsed}
        width={260}
        collapsedWidth={80}
        style={{
          background: 'var(--color-bg-elevated)',
          boxShadow: 'var(--shadow-sm)',
          zIndex: 100,
          display: window.innerWidth <= 768 ? 'none' : 'block',
        }}
      >
        <SidebarContent />
      </Sider>

      {/* Mobile Drawer */}
      <Drawer
        placement="left"
        closable={false}
        onClose={() => setMobileMenuOpen(false)}
        open={mobileMenuOpen}
        width={260}
        bodyStyle={{ padding: 0 }}
      >
        <SidebarContent isMobile />
      </Drawer>

      {/* Main Layout */}
      <Layout style={{ background: 'var(--color-bg-primary)' }}>
        {/* Header */}
        <Header
          style={{
            background: 'var(--color-bg-elevated)',
            padding: '0 var(--space-6)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            boxShadow: 'var(--shadow-sm)',
            zIndex: 99,
            position: 'sticky',
            top: 0,
          }}
        >
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-4)' }}>
            {/* Mobile Menu Button */}
            <button
              onClick={() => setMobileMenuOpen(true)}
              style={{
                display: window.innerWidth > 768 ? 'none' : 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                width: 36,
                height: 36,
                borderRadius: 'var(--radius-md)',
                border: 'none',
                background: 'var(--color-bg-secondary)',
                cursor: 'pointer',
                transition: 'all var(--transition-fast)',
              }}
            >
              <MenuIcon size={18} color="var(--color-text-primary)" />
            </button>

            {/* Desktop Collapse Button */}
            <button
              onClick={toggleSidebar}
              style={{
                display: window.innerWidth <= 768 ? 'none' : 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                width: 32,
                height: 32,
                borderRadius: 'var(--radius-md)',
                border: 'none',
                background: 'transparent',
                cursor: 'pointer',
                transition: 'all var(--transition-fast)',
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.background = 'var(--color-bg-secondary)';
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.background = 'transparent';
              }}
            >
              <MenuIcon size={18} color="var(--color-text-secondary)" />
            </button>

            {/* Page Title */}
            <h1 style={{
              fontSize: 'var(--text-lg)',
              fontWeight: 600,
              color: 'var(--color-text-primary)',
              margin: 0,
            }}>
              {navigationItems.find(item => item.key === currentKey)?.label || '智能检测'}
            </h1>
          </div>

          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-5)' }}>
            {/* Notifications */}
            <button
              style={{
                position: 'relative',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
                width: 40,
                height: 40,
                borderRadius: 'var(--radius-md)',
                border: 'none',
                background: 'transparent',
                cursor: 'pointer',
                transition: 'all var(--transition-fast)',
              }}
              onMouseEnter={(e) => {
                e.currentTarget.style.background = 'var(--color-bg-secondary)';
              }}
              onMouseLeave={(e) => {
                e.currentTarget.style.background = 'transparent';
              }}
            >
              <Bell size={20} color="var(--color-text-secondary)" />
              {unreadAlerts > 0 && (
                <span style={{
                  position: 'absolute',
                  top: 6,
                  right: 6,
                  width: 18,
                  height: 18,
                  background: 'var(--color-danger)',
                  borderRadius: '50%',
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'white',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  border: '2px solid var(--color-bg-elevated)',
                }}>
                  {unreadAlerts}
                </span>
              )}
            </button>

            {/* User Profile */}
            <Dropdown menu={{ items: userMenuItems }} placement="bottomRight">
              <button
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 'var(--space-3)',
                  padding: 'var(--space-2) var(--space-3)',
                  borderRadius: 'var(--radius-md)',
                  border: 'none',
                  background: 'transparent',
                  cursor: 'pointer',
                  transition: 'all var(--transition-fast)',
                }}
                onMouseEnter={(e) => {
                  e.currentTarget.style.background = 'var(--color-bg-secondary)';
                }}
                onMouseLeave={(e) => {
                  e.currentTarget.style.background = 'transparent';
                }}
              >
                <div style={{
                  width: 32,
                  height: 32,
                  background: 'var(--color-bg-tertiary)',
                  borderRadius: 'var(--radius-md)',
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                }}>
                  <User size={16} color="var(--color-text-secondary)" />
                </div>
                <span style={{
                  fontSize: 'var(--text-sm)',
                  fontWeight: 500,
                  color: 'var(--color-text-primary)',
                  display: window.innerWidth <= 640 ? 'none' : 'block',
                }}>
                  管理员
                </span>
                <ChevronDown size={14} color="var(--color-text-tertiary)" />
              </button>
            </Dropdown>
          </div>
        </Header>

        {/* Content */}
        <Content
          style={{
            margin: 0,
            padding: 'var(--space-6)',
            background: 'var(--color-bg-primary)',
            minHeight: 'calc(100vh - 64px)',
            overflow: 'auto',
          }}
        >
          <Suspense fallback={<PageLoading />}>
            <Routes>
              <Route path="/detection" element={<DetectionPage />} />
              <Route path="/realtime" element={<RealtimePage />} />
              <Route path="/knowledge" element={<KnowledgePage />} />
              <Route path="/cost-analysis" element={<CostPage />} />
              <Route path="/" element={<DetectionPage />} />
            </Routes>
          </Suspense>
        </Content>
      </Layout>
    </Layout>
  );
};

// Main App Component
const App: React.FC = () => {
  return (
    <ConfigProvider theme={customTheme}>
      <ErrorBoundary>
        <Router>
          <AppLayout />
        </Router>
      </ErrorBoundary>
    </ConfigProvider>
  );
};

export default App;
