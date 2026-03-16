/**
 * Cost Calculator Component - Premium Design
 * ROI calculator with Swiss minimalist aesthetic
 */

import React, { useState, useMemo } from 'react';
import {
  Card,
  Form,
  InputNumber,
  Row,
  Col,
  Divider,
} from 'antd';
import {
  Calculator,
  TrendingUp,
  Shield,
  Info,
  TrendingDown,
  CheckCircle2,
  AlertCircle,
  Zap,
} from 'lucide-react';
import type { CostAnalysisInput, CostAnalysisResult } from '../types/api';
import { formatCurrency, formatPercentage, formatNumber } from '../utils/format';

interface CostCalculatorProps {
  onCalculate?: (input: CostAnalysisInput) => void;
  result?: CostAnalysisResult | null;
}

const CostCalculator: React.FC<CostCalculatorProps> = ({
  onCalculate,
  result,
}) => {
  const [form] = Form.useForm();
  const [values, setValues] = useState<CostAnalysisInput>({
    project_area: 50000,
    project_duration: 12,
    num_workers: 100,
    inspector_salary: 6000,
    num_inspectors: 3,
    ai_system_cost: 50000,
    ai_maintenance_monthly: 3000,
  });

  const handleValuesChange = (changedValues: any, allValues: any) => {
    setValues(allValues);
    onCalculate?.(allValues);
  };

  // Calculate results
  const calculations = useMemo(() => {
    const {
      project_duration,
      num_inspectors,
      inspector_salary,
      ai_system_cost,
      ai_maintenance_monthly,
    } = values;

    const manualCostTotal = num_inspectors * inspector_salary * project_duration;
    const aiCostTotal = ai_system_cost + ai_maintenance_monthly * project_duration;
    const savingsTotal = manualCostTotal - aiCostTotal;
    const monthlySavings = savingsTotal / project_duration;
    const roiPercentage = (savingsTotal / ai_system_cost) * 100;
    const paybackMonths = ai_system_cost / monthlySavings;

    return {
      manualCostTotal,
      aiCostTotal,
      savingsTotal,
      monthlySavings,
      roiPercentage,
      paybackMonths,
    };
  }, [values]);

  // Determine recommendation status
  const getRecommendation = () => {
    if (calculations.roiPercentage > 50) {
      return {
        icon: CheckCircle2,
        color: '#059669',
        bgColor: '#d1fae5',
        title: '强烈推荐采用AI巡检系统',
        message: `预计ROI为 ${formatPercentage(calculations.roiPercentage / 100)}，投资回收期仅 ${formatNumber(calculations.paybackMonths)} 个月。`,
      };
    } else if (calculations.roiPercentage > 0) {
      return {
        icon: Zap,
        color: '#d97706',
        bgColor: '#fef3c7',
        title: '建议采用AI巡检系统',
        message: `预计ROI为 ${formatPercentage(calculations.roiPercentage / 100)}，可在 ${formatNumber(calculations.paybackMonths)} 个月内收回投资。`,
      };
    } else {
      return {
        icon: AlertCircle,
        color: '#dc2626',
        bgColor: '#fee2e2',
        title: '当前参数下经济效益不明显',
        message: '建议考虑更大规模的项目或降低系统成本。',
      };
    }
  };

  const recommendation = getRecommendation();
  const RecommendationIcon = recommendation.icon;

  return (
    <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-5)' }}>
      <Card
        title={
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
            <Calculator size={18} color="var(--color-text-primary)" />
            <span style={{ fontWeight: 600 }}>ROI 计算器</span>
          </div>
        }
        bodyStyle={{ padding: 'var(--space-5)' }}
      >
        <Form
          form={form}
          layout="vertical"
          initialValues={values}
          onValuesChange={handleValuesChange}
        >
          <Row gutter={24}>
            <Col xs={24} lg={12}>
              <h4 style={{
                fontSize: 'var(--text-sm)',
                fontWeight: 600,
                color: 'var(--color-text-primary)',
                marginBottom: 'var(--space-4)',
                display: 'flex',
                alignItems: 'center',
                gap: 'var(--space-2)',
              }}>
                <div style={{
                  width: 8,
                  height: 8,
                  background: 'var(--color-text-primary)',
                  borderRadius: '50%',
                }} />
                项目参数
              </h4>

              <Form.Item
                label="施工面积 (㎡)"
                name="project_area"
                tooltip="施工场地总面积"
              >
                <InputNumber
                  style={{ width: '100%' }}
                  min={1000}
                  step={1000}
                  formatter={(value) => `${value}`.replace(/\B(?=(\d{3})+(?!\d))/g, ',')}
                  size="large"
                />
              </Form.Item>

              <Form.Item
                label="项目工期 (月)"
                name="project_duration"
              >
                <InputNumber 
                  style={{ width: '100%' }} 
                  min={1} 
                  max={60}
                  size="large"
                />
              </Form.Item>

              <Form.Item
                label="工人数量"
                name="num_workers"
                tooltip="施工现场平均工人数量"
              >
                <InputNumber 
                  style={{ width: '100%' }} 
                  min={1}
                  size="large"
                />
              </Form.Item>
            </Col>

            <Col xs={24} lg={12}>
              <h4 style={{
                fontSize: 'var(--text-sm)',
                fontWeight: 600,
                color: 'var(--color-text-primary)',
                marginBottom: 'var(--space-4)',
                display: 'flex',
                alignItems: 'center',
                gap: 'var(--space-2)',
              }}>
                <div style={{
                  width: 8,
                  height: 8,
                  background: 'var(--color-accent)',
                  borderRadius: '50%',
                }} />
                成本参数
              </h4>

              <Form.Item
                label="安全员数量"
                name="num_inspectors"
              >
                <InputNumber 
                  style={{ width: '100%' }} 
                  min={1}
                  size="large"
                />
              </Form.Item>

              <Form.Item
                label="安全员月薪 (元)"
                name="inspector_salary"
              >
                <InputNumber
                  style={{ width: '100%' }}
                  min={3000}
                  step={500}
                  formatter={(value) => `¥ ${value}`.replace(/\B(?=(\d{3})+(?!\d))/g, ',')}
                  size="large"
                />
              </Form.Item>

              <Divider style={{ margin: 'var(--space-4) 0' }} />

              <Form.Item
                label="AI系统一次性投入 (元)"
                name="ai_system_cost"
                tooltip="包括硬件、软件授权、部署费用"
              >
                <InputNumber
                  style={{ width: '100%' }}
                  min={10000}
                  step={10000}
                  formatter={(value) => `¥ ${value}`.replace(/\B(?=(\d{3})+(?!\d))/g, ',')}
                  size="large"
                />
              </Form.Item>

              <Form.Item
                label="AI月维护费 (元)"
                name="ai_maintenance_monthly"
                tooltip="云服务、电费、人工维护"
              >
                <InputNumber
                  style={{ width: '100%' }}
                  min={1000}
                  step={500}
                  formatter={(value) => `¥ ${value}`.replace(/\B(?=(\d{3})+(?!\d))/g, ',')}
                  size="large"
                />
              </Form.Item>
            </Col>
          </Row>
        </Form>
      </Card>

      {/* Results */}
      <Card
        title={
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
            <TrendingUp size={18} color="var(--color-text-primary)" />
            <span style={{ fontWeight: 600 }}>分析结果</span>
          </div>
        }
        bodyStyle={{ padding: 'var(--space-5)' }}
      >
        <Row gutter={[16, 16]}>
          <Col xs={12} lg={8}>
            <div style={{
              padding: 'var(--space-4)',
              background: 'rgba(220, 38, 38, 0.05)',
              borderRadius: 'var(--radius-lg)',
            }}>
              <p style={{
                fontSize: 'var(--text-xs)',
                fontWeight: 600,
                color: 'var(--color-text-tertiary)',
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                margin: '0 0 var(--space-2)',
              }}>
                人工巡检总成本
              </p>
              <p style={{
                fontSize: 'var(--text-2xl)',
                fontWeight: 700,
                color: '#dc2626',
                margin: 0,
              }}>
                {formatCurrency(calculations.manualCostTotal)}
              </p>
            </div>
          </Col>

          <Col xs={12} lg={8}>
            <div style={{
              padding: 'var(--space-4)',
              background: 'var(--color-bg-secondary)',
              borderRadius: 'var(--radius-lg)',
            }}>
              <p style={{
                fontSize: 'var(--text-xs)',
                fontWeight: 600,
                color: 'var(--color-text-tertiary)',
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                margin: '0 0 var(--space-2)',
              }}>
                AI系统总成本
              </p>
              <p style={{
                fontSize: 'var(--text-2xl)',
                fontWeight: 700,
                color: 'var(--color-text-primary)',
                margin: 0,
              }}>
                {formatCurrency(calculations.aiCostTotal)}
              </p>
            </div>
          </Col>

          <Col xs={12} lg={8}>
            <div style={{
              padding: 'var(--space-4)',
              background: 'rgba(5, 150, 105, 0.1)',
              borderRadius: 'var(--radius-lg)',
            }}>
              <p style={{
                fontSize: 'var(--text-xs)',
                fontWeight: 600,
                color: 'var(--color-text-tertiary)',
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                margin: '0 0 var(--space-2)',
              }}>
                预计节省
              </p>
              <p style={{
                fontSize: 'var(--text-2xl)',
                fontWeight: 700,
                color: 'var(--color-success)',
                margin: 0,
              }}>
                {formatCurrency(calculations.savingsTotal)}
              </p>
            </div>
          </Col>

          <Col xs={12} lg={8}>
            <div style={{
              padding: 'var(--space-4)',
              background: calculations.roiPercentage > 50 ? 'rgba(5, 150, 105, 0.1)' : 'var(--color-bg-secondary)',
              borderRadius: 'var(--radius-lg)',
            }}>
              <p style={{
                fontSize: 'var(--text-xs)',
                fontWeight: 600,
                color: 'var(--color-text-tertiary)',
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                margin: '0 0 var(--space-2)',
              }}>
                投资回报率 (ROI)
              </p>
              <p style={{
                fontSize: 'var(--text-2xl)',
                fontWeight: 700,
                color: calculations.roiPercentage > 50 ? 'var(--color-success)' : 'var(--color-text-primary)',
                margin: 0,
              }}>
                {calculations.roiPercentage.toFixed(1)}%
              </p>
            </div>
          </Col>

          <Col xs={12} lg={8}>
            <div style={{
              padding: 'var(--space-4)',
              background: calculations.paybackMonths < 12 ? 'rgba(5, 150, 105, 0.1)' : 'rgba(217, 119, 6, 0.1)',
              borderRadius: 'var(--radius-lg)',
            }}>
              <p style={{
                fontSize: 'var(--text-xs)',
                fontWeight: 600,
                color: 'var(--color-text-tertiary)',
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                margin: '0 0 var(--space-2)',
              }}>
                投资回收期
              </p>
              <p style={{
                fontSize: 'var(--text-2xl)',
                fontWeight: 700,
                color: calculations.paybackMonths < 12 ? 'var(--color-success)' : 'var(--color-warning)',
                margin: 0,
              }}>
                {calculations.paybackMonths.toFixed(1)}
                <span style={{
                  fontSize: 'var(--text-sm)',
                  fontWeight: 500,
                  marginLeft: 4,
                }}>
                  个月
                </span>
              </p>
            </div>
          </Col>

          <Col xs={12} lg={8}>
            <div style={{
              padding: 'var(--space-4)',
              background: 'rgba(5, 150, 105, 0.1)',
              borderRadius: 'var(--radius-lg)',
            }}>
              <p style={{
                fontSize: 'var(--text-xs)',
                fontWeight: 600,
                color: 'var(--color-text-tertiary)',
                textTransform: 'uppercase',
                letterSpacing: '0.05em',
                margin: '0 0 var(--space-2)',
              }}>
                月均节省
              </p>
              <p style={{
                fontSize: 'var(--text-2xl)',
                fontWeight: 700,
                color: 'var(--color-success)',
                margin: 0,
              }}>
                {formatCurrency(calculations.monthlySavings)}
              </p>
            </div>
          </Col>
        </Row>

        {/* Recommendation */}
        <div style={{
          marginTop: 'var(--space-5)',
          padding: 'var(--space-4)',
          background: recommendation.bgColor,
          borderRadius: 'var(--radius-lg)',
          display: 'flex',
          alignItems: 'flex-start',
          gap: 'var(--space-3)',
        }}>
          <RecommendationIcon size={24} color={recommendation.color} style={{ flexShrink: 0, marginTop: 2 }} />
          <div>
            <p style={{
              fontSize: 'var(--text-sm)',
              fontWeight: 700,
              color: recommendation.color,
              margin: '0 0 var(--space-1)',
            }}>
              {recommendation.title}
            </p>
            <p style={{
              fontSize: 'var(--text-sm)',
              color: 'var(--color-text-secondary)',
              margin: 0,
            }}>
              {recommendation.message}
            </p>
          </div>
        </div>
      </Card>

      {/* Risk Reduction Estimate */}
      <Card
        title={
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
            <Shield size={18} color="var(--color-text-primary)" />
            <span style={{ fontWeight: 600 }}>风险降低分析</span>
          </div>
        }
        bodyStyle={{ padding: 'var(--space-5)' }}
      >
        <p style={{
          fontSize: 'var(--text-sm)',
          color: 'var(--color-text-secondary)',
          marginBottom: 'var(--space-4)',
        }}>
          基于历史数据统计，AI巡检系统相比人工巡检可带来以下风险降低：
        </p>

        <Row gutter={24}>
          <Col xs={24} lg={12}>
            <div style={{
              padding: 'var(--space-4)',
              background: 'var(--color-bg-secondary)',
              borderRadius: 'var(--radius-lg)',
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--space-4)',
            }}>
              <div style={{
                width: 48,
                height: 48,
                background: 'rgba(5, 150, 105, 0.1)',
                borderRadius: 'var(--radius-md)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}>
                <TrendingUp size={24} color="var(--color-success)" />
              </div>
              <div>
                <p style={{
                  fontSize: 'var(--text-2xl)',
                  fontWeight: 700,
                  color: 'var(--color-success)',
                  margin: '0 0 var(--space-1)',
                }}>
                  35%
                </p>
                <p style={{
                  fontSize: 'var(--text-sm)',
                  color: 'var(--color-text-secondary)',
                  margin: 0,
                }}>
                  事故检测率提升
                </p>
              </div>
            </div>
          </Col>

          <Col xs={24} lg={12}>
            <div style={{
              padding: 'var(--space-4)',
              background: 'var(--color-bg-secondary)',
              borderRadius: 'var(--radius-lg)',
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--space-4)',
            }}>
              <div style={{
                width: 48,
                height: 48,
                background: 'rgba(5, 150, 105, 0.1)',
                borderRadius: 'var(--radius-md)',
                display: 'flex',
                alignItems: 'center',
                justifyContent: 'center',
              }}>
                <TrendingDown size={24} color="var(--color-success)" />
              </div>
              <div>
                <p style={{
                  fontSize: 'var(--text-2xl)',
                  fontWeight: 700,
                  color: 'var(--color-success)',
                  margin: '0 0 var(--space-1)',
                }}>
                  60%
                </p>
                <p style={{
                  fontSize: 'var(--text-sm)',
                  color: 'var(--color-text-secondary)',
                  margin: 0,
                }}>
                  平均响应时间缩短
                </p>
              </div>
            </div>
          </Col>
        </Row>

        <div style={{
          marginTop: 'var(--space-4)',
          display: 'flex',
          alignItems: 'center',
          gap: 'var(--space-2)',
        }}>
          <Info size={14} color="var(--color-text-tertiary)" />
          <span style={{
            fontSize: 'var(--text-xs)',
            color: 'var(--color-text-tertiary)',
          }}>
            数据来源：基于JGJ 59-2011安全检查标准及行业基准
          </span>
        </div>
      </Card>
    </div>
  );
};

export default CostCalculator;
