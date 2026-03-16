/**
 * Safety Report Card Component - Premium Design
 * Displays the 5-tuple safety report with Swiss minimalist aesthetic
 */

import React, { useState } from 'react';
import {
  Card,
  Steps,
  Typography,
  Collapse,
  Input,
  List,
} from 'antd';
import {
  Shield,
  Wrench,
  BookOpen,
  Edit3,
  Save,
  CheckCircle2,
  MapPin,
  Scale,
  AlertTriangle,
  Clock,
  ChevronRight,
} from 'lucide-react';
import type { DetectionResult, RegulationReference } from '../types/api';
import { RiskLevel, RiskLevelNames } from '../types/api';
import { formatRegulationId, formatConfidence, formatRelativeTime } from '../utils/format';

const { Paragraph } = Typography;
const { TextArea } = Input;
const { Panel } = Collapse;

interface SafetyReportCardProps {
  result: DetectionResult;
  onSuggestionEdit?: (detectionId: string, suggestion: string) => void;
  onRegulationClick?: (regulation: RegulationReference) => void;
}

// Risk configuration with icons
const RISK_CONFIG: Record<number, { color: string; bgColor: string; icon: any; label: string }> = {
  [RiskLevel.NONE]: {
    color: '#059669',
    bgColor: '#d1fae5',
    icon: CheckCircle2,
    label: '无风险',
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

const SafetyReportCard: React.FC<SafetyReportCardProps> = ({
  result,
  onSuggestionEdit,
  onRegulationClick,
}) => {
  const [isEditing, setIsEditing] = useState(false);
  const [editedSuggestion, setEditedSuggestion] = useState(result.rectification_suggestion);

  // Determine overall risk level
  const maxRiskLevel: RiskLevel = result.risk_assessments.length > 0
    ? (Math.max(...result.risk_assessments.map((a) => a.risk_level)) as RiskLevel)
    : RiskLevel.NONE;

  const riskConfig = RISK_CONFIG[maxRiskLevel] || RISK_CONFIG[RiskLevel.NONE];
  const RiskIcon = riskConfig.icon;

  const handleSaveSuggestion = () => {
    onSuggestionEdit?.(result.detection_id, editedSuggestion);
    setIsEditing(false);
  };

  // Rule chain steps with Lucide icons
  const ruleChainSteps = [
    {
      title: '视觉检测',
      description: '识别人员、PPE、临边/洞口',
      icon: <Shield size={16} />,
    },
    {
      title: '空间计算',
      description: '计算人员与危险区域距离',
      icon: <MapPin size={16} />,
    },
    {
      title: '规范匹配',
      description: 'RAG检索相关安全规范',
      icon: <BookOpen size={16} />,
    },
    {
      title: '风险定级',
      description: `综合评估：${RiskLevelNames[maxRiskLevel] || '未知'}`,
      icon: <Scale size={16} />,
    },
  ];

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
      {/* Header */}
      <div style={{
        display: 'flex',
        justifyContent: 'space-between',
        alignItems: 'flex-start',
        padding: 'var(--space-4)',
        background: 'var(--color-bg-secondary)',
        borderRadius: 'var(--radius-lg)',
      }}>
        <div>
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', marginBottom: 'var(--space-1)' }}>
            <Shield size={18} color="var(--color-text-primary)" />
            <h3 style={{
              fontSize: 'var(--text-lg)',
              fontWeight: 700,
              color: 'var(--color-text-primary)',
              margin: 0,
            }}>
              安全检测报告
            </h3>
          </div>
          <p style={{
            fontSize: 'var(--text-xs)',
            color: 'var(--color-text-tertiary)',
            margin: 0,
            fontFamily: 'var(--font-mono)',
          }}>
            ID: {result.detection_id} · {formatRelativeTime(result.timestamp)}
          </p>
        </div>
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: 'var(--space-2)',
          padding: 'var(--space-2) var(--space-4)',
          background: riskConfig.bgColor,
          borderRadius: 'var(--radius-md)',
        }}>
          <RiskIcon size={18} color={riskConfig.color} />
          <span style={{
            fontSize: 'var(--text-sm)',
            fontWeight: 700,
            color: riskConfig.color,
          }}>
            {RiskLevelNames[maxRiskLevel] || '未知'}
          </span>
        </div>
      </div>

      {/* 1. Evidence Location */}
      <Card
        title={
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
            <MapPin size={16} color="var(--color-text-primary)" />
            <span style={{ fontWeight: 600 }}>证据位置</span>
          </div>
        }
        size="small"
        bodyStyle={{ padding: 'var(--space-3)' }}
      >
        <List
          dataSource={result.evidence_location}
          renderItem={(item, index) => (
            <List.Item style={{ padding: 'var(--space-2) 0' }}>
              <div style={{ width: '100%' }}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', marginBottom: 'var(--space-1)' }}>
                  <span style={{
                    padding: '2px 8px',
                    background: 'var(--color-text-primary)',
                    color: 'white',
                    fontSize: 'var(--text-xs)',
                    fontWeight: 600,
                    borderRadius: 'var(--radius-sm)',
                    textTransform: 'uppercase',
                  }}>
                    {item.type}
                  </span>
                  <span style={{
                    fontSize: 'var(--text-xs)',
                    color: 'var(--color-text-tertiary)',
                  }}>
                    置信度 {formatConfidence(item.confidence)}
                  </span>
                </div>
                {item.bbox && (
                  <p style={{
                    fontSize: 'var(--text-xs)',
                    color: 'var(--color-text-tertiary)',
                    margin: 0,
                    fontFamily: 'var(--font-mono)',
                  }}>
                    位置: ({item.bbox[0].toFixed(1)}, {item.bbox[1].toFixed(1)}, {item.bbox[2].toFixed(1)}, {item.bbox[3].toFixed(1)})
                  </p>
                )}
              </div>
            </List.Item>
          )}
        />
      </Card>

      {/* 2. Rule Chain */}
      <Card
        title={
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
            <Scale size={16} color="var(--color-text-primary)" />
            <span style={{ fontWeight: 600 }}>规则链条</span>
          </div>
        }
        size="small"
        bodyStyle={{ padding: 'var(--space-4)' }}
      >
        <Steps
          size="small"
          current={3}
          items={ruleChainSteps}
          direction="horizontal"
        />
      </Card>

      {/* 3. Risk Level Details */}
      {result.risk_assessments.length > 0 && (
        <Card
          title={
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
              <AlertTriangle size={16} color="var(--color-text-primary)" />
              <span style={{ fontWeight: 600 }}>风险等级评估</span>
            </div>
          }
          size="small"
          bodyStyle={{ padding: 'var(--space-3)' }}
        >
          <List
            dataSource={result.risk_assessments}
            renderItem={(assessment) => {
              const assessmentConfig = RISK_CONFIG[assessment.risk_level];
              return (
                <List.Item style={{ padding: 'var(--space-3) 0' }}>
                  <div style={{ width: '100%' }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', marginBottom: 'var(--space-2)' }}>
                      <span style={{
                        padding: '2px 10px',
                        background: assessmentConfig.bgColor,
                        color: assessmentConfig.color,
                        fontSize: 'var(--text-xs)',
                        fontWeight: 700,
                        borderRadius: 'var(--radius-sm)',
                      }}>
                        {assessment.risk_level_name}
                      </span>
                      <span style={{
                        fontSize: 'var(--text-sm)',
                        color: 'var(--color-text-secondary)',
                      }}>
                        评分: {(assessment.risk_score * 100).toFixed(1)}
                      </span>
                    </div>
                    {assessment.distance_to_hazard < 999 && (
                      <p style={{
                        fontSize: 'var(--text-xs)',
                        color: 'var(--color-text-tertiary)',
                        margin: '0 0 var(--space-1)',
                      }}>
                        距离危险区域: {assessment.distance_to_hazard.toFixed(2)}m
                      </p>
                    )}
                    {assessment.triggered_rules.length > 0 && (
                      <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)', flexWrap: 'wrap' }}>
                        <span style={{ fontSize: 'var(--text-xs)', color: 'var(--color-text-tertiary)' }}>
                          触发规则:
                        </span>
                        {assessment.triggered_rules.map((rule) => (
                          <span key={rule} style={{
                            padding: '2px 8px',
                            background: 'var(--color-bg-tertiary)',
                            color: 'var(--color-text-secondary)',
                            fontSize: 'var(--text-xs)',
                            fontWeight: 500,
                            borderRadius: 'var(--radius-sm)',
                          }}>
                            {formatRegulationId(rule)}
                          </span>
                        ))}
                      </div>
                    )}
                  </div>
                </List.Item>
              );
            }}
          />
        </Card>
      )}

      {/* 4. Rectification Suggestion */}
      <Card
        title={
          <div style={{
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'space-between',
            width: '100%',
          }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
              <Wrench size={16} color="var(--color-text-primary)" />
              <span style={{ fontWeight: 600 }}>整改建议</span>
            </div>
            {!isEditing && (
              <button
                onClick={() => setIsEditing(true)}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 'var(--space-1)',
                  padding: 'var(--space-1) var(--space-3)',
                  borderRadius: 'var(--radius-md)',
                  border: 'none',
                  background: 'var(--color-bg-secondary)',
                  color: 'var(--color-text-secondary)',
                  fontSize: 'var(--text-xs)',
                  fontWeight: 500,
                  cursor: 'pointer',
                  transition: 'all var(--transition-fast)',
                }}
              >
                <Edit3 size={12} />
                编辑
              </button>
            )}
          </div>
        }
        size="small"
        bodyStyle={{ padding: 'var(--space-3)' }}
      >
        {isEditing ? (
          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
            <TextArea
              value={editedSuggestion}
              onChange={(e) => setEditedSuggestion(e.target.value)}
              rows={4}
              placeholder="输入整改建议..."
              style={{
                borderRadius: 'var(--radius-md)',
                border: '1px solid var(--color-bg-tertiary)',
                padding: 'var(--space-3)',
                fontSize: 'var(--text-sm)',
              }}
            />
            <div style={{ display: 'flex', gap: 'var(--space-2)' }}>
              <button
                onClick={handleSaveSuggestion}
                style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 'var(--space-1)',
                  padding: 'var(--space-2) var(--space-4)',
                  borderRadius: 'var(--radius-md)',
                  border: 'none',
                  background: 'var(--color-text-primary)',
                  color: 'white',
                  fontSize: 'var(--text-sm)',
                  fontWeight: 600,
                  cursor: 'pointer',
                }}
              >
                <Save size={14} />
                保存
              </button>
              <button
                onClick={() => {
                  setEditedSuggestion(result.rectification_suggestion);
                  setIsEditing(false);
                }}
                style={{
                  padding: 'var(--space-2) var(--space-4)',
                  borderRadius: 'var(--radius-md)',
                  border: '1px solid var(--color-bg-tertiary)',
                  background: 'var(--color-bg-elevated)',
                  color: 'var(--color-text-secondary)',
                  fontSize: 'var(--text-sm)',
                  fontWeight: 500,
                  cursor: 'pointer',
                }}
              >
                取消
              </button>
            </div>
          </div>
        ) : (
          <p style={{
            fontSize: 'var(--text-sm)',
            lineHeight: 1.7,
            color: 'var(--color-text-secondary)',
            margin: 0,
          }}>
            {result.rectification_suggestion || '暂无整改建议'}
          </p>
        )}
      </Card>

      {/* 5. Clause References */}
      <Card
        title={
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
            <BookOpen size={16} color="var(--color-text-primary)" />
            <span style={{ fontWeight: 600 }}>条文引用</span>
          </div>
        }
        size="small"
        bodyStyle={{ padding: 'var(--space-3)' }}
      >
        <Collapse
          accordion
          expandIcon={({ isActive }) => (
            <ChevronRight size={16} color="var(--color-text-tertiary)" style={{
              transform: isActive ? 'rotate(90deg)' : 'rotate(0deg)',
              transition: 'transform var(--transition-fast)',
            }} />
          )}
          style={{
            background: 'transparent',
            border: 'none',
          }}
        >
          {result.clause_references.map((regulation, index) => (
            <Panel
              header={
                <div style={{
                  display: 'flex',
                  alignItems: 'center',
                  gap: 'var(--space-2)',
                  flexWrap: 'wrap',
                }}>
                  <span style={{
                    fontSize: 'var(--text-sm)',
                    fontWeight: 600,
                    color: 'var(--color-text-primary)',
                  }}>
                    {formatRegulationId(regulation.regulation_id)}
                  </span>
                  {regulation.reference_uncertain && (
                    <span style={{
                      padding: '2px 8px',
                      background: 'var(--color-warning)',
                      color: 'white',
                      fontSize: 'var(--text-xs)',
                      fontWeight: 600,
                      borderRadius: 'var(--radius-sm)',
                    }}>
                      待确认
                    </span>
                  )}
                  <span style={{
                    padding: '2px 8px',
                    background: 'var(--color-bg-tertiary)',
                    color: 'var(--color-text-secondary)',
                    fontSize: 'var(--text-xs)',
                    fontWeight: 500,
                    borderRadius: 'var(--radius-sm)',
                  }}>
                    {formatConfidence(regulation.confidence)}
                  </span>
                </div>
              }
              key={index}
              extra={
                <span style={{
                  fontSize: 'var(--text-xs)',
                  color: 'var(--color-text-tertiary)',
                }}>
                  {regulation.source}
                </span>
              }
              style={{
                background: 'var(--color-bg-secondary)',
                borderRadius: 'var(--radius-md)',
                marginBottom: 'var(--space-2)',
                border: 'none',
              }}
            >
              <p style={{
                fontSize: 'var(--text-sm)',
                lineHeight: 1.7,
                color: 'var(--color-text-secondary)',
                margin: 0,
              }}>
                {regulation.text}
              </p>
            </Panel>
          ))}
        </Collapse>
      </Card>

      {/* Processing Info */}
      <div style={{
        display: 'flex',
        alignItems: 'center',
        gap: 'var(--space-2)',
        padding: 'var(--space-3) var(--space-4)',
        background: 'var(--color-bg-secondary)',
        borderRadius: 'var(--radius-md)',
      }}>
        <Clock size={14} color="var(--color-text-tertiary)" />
        <span style={{
          fontSize: 'var(--text-xs)',
          color: 'var(--color-text-tertiary)',
        }}>
          处理耗时: {result.processing_time_ms}ms · 综合置信度: {formatConfidence(result.confidence)}
        </span>
      </div>
    </div>
  );
};

export default SafetyReportCard;
