/**
 * Zustand Global State Store
 * 
 * Centralized state management for:
 * - Detection results and loading states
 * - Real-time monitoring data
 * - UI preferences
 */

import { create } from 'zustand';
import { devtools, persist } from 'zustand/middleware';
import type {
  DetectionResult,
  RiskEvent,
  CameraStream,
  RealtimeStats,
  RiskLevel,
} from '../types/api';

// ============================================================================
// State Interfaces
// ============================================================================

interface DetectionState {
  // Current detection
  currentResult: DetectionResult | null;
  isLoading: boolean;
  uploadProgress: number;
  
  // History
  detectionHistory: DetectionResult[];
  
  // Actions
  setCurrentResult: (result: DetectionResult | null) => void;
  setLoading: (loading: boolean) => void;
  setUploadProgress: (progress: number) => void;
  addToHistory: (result: DetectionResult) => void;
  clearHistory: () => void;
}

interface RealtimeState {
  // Cameras
  cameras: CameraStream[];
  selectedCameraId: string | null;
  
  // Risk events
  riskEvents: RiskEvent[];
  unreadAlerts: number;
  
  // Stats
  stats: RealtimeStats | null;
  
  // Connection
  isConnected: boolean;
  connectionError: string | null;
  
  // Actions
  setCameras: (cameras: CameraStream[]) => void;
  updateCamera: (camera: CameraStream) => void;
  selectCamera: (cameraId: string | null) => void;
  addRiskEvent: (event: RiskEvent) => void;
  markAlertsAsRead: () => void;
  setStats: (stats: RealtimeStats) => void;
  setConnectionStatus: (connected: boolean, error?: string) => void;
  clearRiskEvents: () => void;
}

interface UIState {
  // Theme
  theme: 'light' | 'dark';
  primaryColor: string;
  
  // Layout
  sidebarCollapsed: boolean;
  
  // Detection settings
  confidenceThreshold: number;
  enabledRiskLevels: RiskLevel[];
  
  // Actions
  setTheme: (theme: 'light' | 'dark') => void;
  toggleSidebar: () => void;
  setConfidenceThreshold: (threshold: number) => void;
  toggleRiskLevel: (level: RiskLevel) => void;
  setEnabledRiskLevels: (levels: RiskLevel[]) => void;
}

// ============================================================================
// Detection Store
// ============================================================================

export const useDetectionStore = create<DetectionState>()(
  devtools(
    (set) => ({
      // Initial state
      currentResult: null,
      isLoading: false,
      uploadProgress: 0,
      detectionHistory: [],
      
      // Actions
      setCurrentResult: (result) => set({ currentResult: result }),
      
      setLoading: (loading) => set({ isLoading: loading }),
      
      setUploadProgress: (progress) => set({ uploadProgress: progress }),
      
      addToHistory: (result) =>
        set((state) => ({
          detectionHistory: [result, ...state.detectionHistory].slice(0, 100), // Keep last 100
        })),
      
      clearHistory: () => set({ detectionHistory: [] }),
    }),
    { name: 'DetectionStore' }
  )
);

// ============================================================================
// Realtime Store
// ============================================================================

export const useRealtimeStore = create<RealtimeState>()(
  devtools(
    (set) => ({
      // Initial state
      cameras: [],
      selectedCameraId: null,
      riskEvents: [],
      unreadAlerts: 0,
      stats: null,
      isConnected: false,
      connectionError: null,
      
      // Actions
      setCameras: (cameras) => set({ cameras }),
      
      updateCamera: (camera) =>
        set((state) => ({
          cameras: state.cameras.map((c) =>
            c.id === camera.id ? camera : c
          ),
        })),
      
      selectCamera: (cameraId) => set({ selectedCameraId: cameraId }),
      
      addRiskEvent: (event) =>
        set((state) => ({
          riskEvents: [event, ...state.riskEvents].slice(0, 500), // Keep last 500
          unreadAlerts: state.unreadAlerts + 1,
        })),
      
      markAlertsAsRead: () => set({ unreadAlerts: 0 }),
      
      setStats: (stats) => set({ stats }),
      
      setConnectionStatus: (connected, error) =>
        set({
          isConnected: connected,
          connectionError: error || null,
        }),
      
      clearRiskEvents: () => set({ riskEvents: [], unreadAlerts: 0 }),
    }),
    { name: 'RealtimeStore' }
  )
);

// ============================================================================
// UI Store (with persistence)
// ============================================================================

export const useUIStore = create<UIState>()(
  devtools(
    persist(
      (set) => ({
        // Initial state
        theme: 'light',
        primaryColor: '#1E3A8A',
        sidebarCollapsed: false,
        confidenceThreshold: 0.5,
        enabledRiskLevels: [0, 1, 2, 3, 4], // All levels
        
        // Actions
        setTheme: (theme) => set({ theme }),
        
        toggleSidebar: () =>
          set((state) => ({ sidebarCollapsed: !state.sidebarCollapsed })),
        
        setConfidenceThreshold: (threshold) =>
          set({ confidenceThreshold: threshold }),
        
        toggleRiskLevel: (level) =>
          set((state) => {
            const levels = state.enabledRiskLevels;
            const newLevels = levels.includes(level)
              ? levels.filter((l) => l !== level)
              : [...levels, level];
            return { enabledRiskLevels: newLevels.sort() };
          }),
        
        setEnabledRiskLevels: (levels) =>
          set({ enabledRiskLevels: levels }),
      }),
      {
        name: 'UIStore',
        partialize: (state) => ({
          theme: state.theme,
          sidebarCollapsed: state.sidebarCollapsed,
          confidenceThreshold: state.confidenceThreshold,
          enabledRiskLevels: state.enabledRiskLevels,
        }),
      }
    ),
    { name: 'UIStore' }
  )
);

// ============================================================================
// Combined Store Hook (for components that need multiple stores)
// ============================================================================

export function useStore() {
  return {
    detection: useDetectionStore(),
    realtime: useRealtimeStore(),
    ui: useUIStore(),
  };
}
