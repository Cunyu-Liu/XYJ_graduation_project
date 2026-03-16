/**
 * API Type Definitions
 * 
 * This file contains TypeScript interfaces that match the FastAPI backend
 * to ensure type safety across the full stack.
 */

// ============================================================================
// Risk Level Definitions
// ============================================================================

export enum RiskLevel {
  NONE = 0,
  LOW = 1,
  MEDIUM = 2,
  HIGH = 3,
  CRITICAL = 4,
}

export const RiskLevelNames: Record<RiskLevel, string> = {
  [RiskLevel.NONE]: '安全',
  [RiskLevel.LOW]: '低风险',
  [RiskLevel.MEDIUM]: '中风险',
  [RiskLevel.HIGH]: '高风险',
  [RiskLevel.CRITICAL]: '极高风险',
};

export const RiskLevelColors: Record<RiskLevel, string> = {
  [RiskLevel.NONE]: '#16A34A',
  [RiskLevel.LOW]: '#16A34A',
  [RiskLevel.MEDIUM]: '#CA8A04',
  [RiskLevel.HIGH]: '#EA580C',
  [RiskLevel.CRITICAL]: '#DC2626',
};

// ============================================================================
// Detection Types
// ============================================================================

export interface BoundingBox {
  x: number;
  y: number;
  width: number;
  height: number;
}

export interface Point2D {
  x: number;
  y: number;
}

export interface PPEStatus {
  helmet: boolean;
  vest: boolean;
  harness: boolean;
}

export interface DetectionItem {
  id: string;
  type: 'person' | 'helmet' | 'vest' | 'edge' | 'opening' | 'guardrail';
  bbox: BoundingBox;
  confidence: number;
  ppe_status?: PPEStatus;
  track_id?: number;
}

export interface HazardArea {
  id: string;
  type: 'edge' | 'opening' | 'hole';
  polygon: Point2D[];
  confidence: number;
  has_protection?: boolean;
}

export interface EvidenceLocation {
  type: string;
  bbox?: [number, number, number, number];
  polygon?: number[][];
  confidence: number;
}

// ============================================================================
// Risk Assessment Types
// ============================================================================

export interface RegulationReference {
  regulation_id: string;
  text: string;
  source: string;
  chapter?: string;
  confidence: number;
  reference_uncertain: boolean;
}

export interface RiskAssessment {
  risk_id: string;
  risk_level: RiskLevel;
  risk_level_name: string;
  risk_score: number;
  triggered_rules: string[];
  distance_to_hazard: number;
  relative_position: string;
  confidence: number;
  entities: string[];
  rule_chain: string[];
  regulation_refs: RegulationReference[];
  rectification_suggestion: string;
}

// ============================================================================
// API Request/Response Types
// ============================================================================

export interface DetectionConfig {
  confidence_threshold: number;
  risk_level_filter?: RiskLevel[];
  enable_ppe_detection: boolean;
  enable_spatial_analysis: boolean;
}

export interface DetectionResult {
  detection_id: string;
  timestamp: string;
  image_id: string;
  evidence_location: EvidenceLocation[];
  detections: DetectionItem[];
  hazards: HazardArea[];
  risk_assessments: RiskAssessment[];
  rule_chain: string[];
  rectification_suggestion: string;
  clause_references: RegulationReference[];
  confidence: number;
  processing_time_ms: number;
}

export interface SafetyReport {
  detection_id: string;
  timestamp: string;
  evidence_location: EvidenceLocation[];
  rule_chain: string[];
  risk_level: RiskLevel;
  risk_level_name: string;
  rectification_suggestion: string;
  clause_references: RegulationReference[];
  confidence: number;
  metadata: Record<string, any>;
}

export interface ExplanationRequest {
  risk_id: string;
  include_regulations: boolean;
  detail_level: 'brief' | 'standard' | 'detailed';
}

export interface ExplanationResponse {
  risk_id: string;
  explanation: string;
  regulations: RegulationReference[];
  related_cases: string[];
}

// ============================================================================
// Knowledge Base Types
// ============================================================================

export interface RegulationItem {
  id: string;
  text: string;
  source: string;
  chapter: string;
  risk_type: string;
  confidence_score: number;
  metadata: {
    page?: number;
    article?: string;
  };
}

export interface RegulationSearchRequest {
  query: string;
  risk_type?: string;
  limit?: number;
}

export interface RegulationSearchResponse {
  query: string;
  results: RegulationItem[];
}

export interface KnowledgeNode {
  id: string;
  label: string;
  category: string;
  x: number;
  y: number;
  z: number;
}

export interface KnowledgeEdge {
  source: string;
  target: string;
  weight: number;
}

// ============================================================================
// Real-time Monitoring Types
// ============================================================================

export interface CameraStream {
  id: string;
  name: string;
  url: string;
  status: 'online' | 'offline' | 'error';
  is_main: boolean;
  last_detection?: DetectionResult;
  risk_level?: RiskLevel;
}

export interface RiskEvent {
  id: string;
  timestamp: string;
  camera_id: string;
  camera_name: string;
  risk_level: RiskLevel;
  description: string;
  thumbnail?: string;
  detection_id: string;
}

export interface RealtimeStats {
  total_detections: number;
  active_alerts: number;
  compliance_rate: number;
  avg_processing_time_ms: number;
}

export type WebSocketMessage = 
  | { type: 'detection'; data: DetectionResult; camera_id: string }
  | { type: 'alert'; data: RiskEvent }
  | { type: 'stats'; data: RealtimeStats }
  | { type: 'ping' }
  | { type: 'pong' };

// ============================================================================
// Cost Analysis Types
// ============================================================================

export interface CostAnalysisInput {
  project_area: number;        // 施工面积（平方米）
  project_duration: number;    // 工期（月）
  num_workers: number;         // 工人数量
  inspector_salary: number;    // 安全员月薪（元）
  num_inspectors: number;      // 安全员数量
  ai_system_cost: number;      // AI系统一次性投入（元）
  ai_maintenance_monthly: number; // AI月维护费（元）
}

export interface CostAnalysisResult {
  manual_cost_total: number;
  ai_cost_total: number;
  savings_total: number;
  roi_percentage: number;
  payback_months: number;
  monthly_savings: number;
  risk_reduction_percentage: number;
}

export interface ModelComparisonData {
  name: string;
  accuracy: number;
  inference_cost: number;
  model_size_mb: number;
  latency_ms: number;
}

// ============================================================================
// Health Check Types
// ============================================================================

export interface HealthResponse {
  status: string;
  model_loaded: boolean;
  gpu_available: boolean;
  gpu_memory?: Record<string, number>;
  version: string;
}
