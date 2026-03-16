/**
 * Cost Analysis Page - Premium Design
 * Cost-benefit analysis with Swiss minimalist aesthetic
 */

import React, { useState, useCallback } from 'react';
import {
  Row,
  Col,
  Card,
  Table,
  Tooltip,
} from 'antd';
import {
  DollarSign,
  BarChart3,
  PieChart,
  LineChart,
  Info,
  TrendingDown,
  TrendingUp,
  Zap,
  Award,
  Clock,
  HardDrive,
  Target,
} from 'lucide-react';
import ReactECharts from 'echarts-for-react';
import CostCalculator from '../components/CostCalculator';
import type { CostAnalysisInput, CostAnalysisResult, ModelComparisonData } from '../types/api';
import { formatCurrency, formatPercentage } from '../utils/format';

// Mock model comparison data
const MODEL_COMPARISON: ModelComparisonData[] = [
  { name: 'GPT-4V', accuracy: 0.94, inference_cost: 0.05, model_size_mb: 0, latency_ms: 2000 },
  { name: 'Qwen-VL-30B', accuracy: 0.92, inference_cost: 0.03, model_size_mb: 60000, latency_ms: 800 },
  { name: 'Qwen-VL-8B (蒸馏)', accuracy: 0.90, inference_cost: 0.008, model_size_mb: 16000, latency_ms: 200 },
  { name: 'YOLOv8', accuracy: 0.78, inference_cost: 0.001, model_size_mb: 500, latency_ms: 50 },
];

const CostPage: React.FC = () => {
  const [analysisResult, setAnalysisResult] = useState<CostAnalysisResult | null>(null);
  const [isCalculating, setIsCalculating] = useState(false);

  const handleCalculate = useCallback(async (input: CostAnalysisInput) => {
    setIsCalculating(true);
    try {
      const manualCostTotal = input.num_inspectors * input.inspector_salary * input.project_duration;
      const aiCostTotal = input.ai_system_cost + input.ai_maintenance_monthly * input.project_duration;
      const savingsTotal = manualCostTotal - aiCostTotal;
      
      const result: CostAnalysisResult = {
        manual_cost_total: manualCostTotal,
        ai_cost_total: aiCostTotal,
        savings_total: savingsTotal,
        roi_percentage: (savingsTotal / input.ai_system_cost) * 100,
        payback_months: input.ai_system_cost / (savingsTotal / input.project_duration),
        monthly_savings: savingsTotal / input.project_duration,
        risk_reduction_percentage: 0.35,
      };

      setAnalysisResult(result);
    } finally {
      setIsCalculating(false);
    }
  }, []);

  // Chart options with premium styling
  const costComparisonOption = {
    title: { 
      text: '成本对比（项目周期）', 
      left: 'center',
      textStyle: {
        fontFamily: 'Inter, sans-serif',
        fontSize: 16,
        fontWeight: 600,
        color: '#1c1917',
      },
    },
    tooltip: { 
      trigger: 'axis',
      backgroundColor: 'rgba(255, 255, 255, 0.95)',
      borderColor: '#e7e5e4',
      borderWidth: 1,
      textStyle: {
        fontFamily: 'Inter, sans-serif',
        color: '#1c1917',
      },
    },
    legend: { 
      data: ['人工巡检', 'AI系统'], 
      bottom: 0,
      textStyle: {
        fontFamily: 'Inter, sans-serif',
        color: '#57534e',
      },
    },
    grid: {
      left: '3%',
      right: '4%',
      bottom: '15%',
      top: '15%',
      containLabel: true,
    },
    xAxis: { 
      type: 'category', 
      data: ['初期投入', '第3个月', '第6个月', '第9个月', '第12个月'],
      axisLine: { lineStyle: { color: '#e7e5e4' } },
      axisLabel: {
        fontFamily: 'Inter, sans-serif',
        color: '#57534e',
      },
    },
    yAxis: { 
      type: 'value', 
      name: '累计成本（元）',
      nameLocation: 'middle',
      nameGap: 50,
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { lineStyle: { color: '#f5f5f4' } },
      axisLabel: {
        fontFamily: 'Inter, sans-serif',
        color: '#57534e',
        formatter: (value: number) => `¥${(value / 1000).toFixed(0)}k`,
      },
    },
    series: [
      {
        name: '人工巡检',
        type: 'bar',
        data: analysisResult
          ? [0, analysisResult.manual_cost_total * 0.25, analysisResult.manual_cost_total * 0.5, 
             analysisResult.manual_cost_total * 0.75, analysisResult.manual_cost_total]
          : [0, 54000, 108000, 162000, 216000],
        itemStyle: { 
          color: '#dc2626',
          borderRadius: [4, 4, 0, 0],
        },
        barWidth: '30%',
      },
      {
        name: 'AI系统',
        type: 'bar',
        data: analysisResult
          ? [analysisResult.ai_cost_total * 0.6, analysisResult.ai_cost_total * 0.7,
             analysisResult.ai_cost_total * 0.8, analysisResult.ai_cost_total * 0.9,
             analysisResult.ai_cost_total]
          : [50000, 59000, 68000, 77000, 86000],
        itemStyle: { 
          color: '#1c1917',
          borderRadius: [4, 4, 0, 0],
        },
        barWidth: '30%',
      },
    ],
  };

  const costStructureOption = {
    title: { 
      text: 'AI系统成本构成', 
      left: 'center',
      textStyle: {
        fontFamily: 'Inter, sans-serif',
        fontSize: 16,
        fontWeight: 600,
        color: '#1c1917',
      },
    },
    tooltip: { 
      trigger: 'item', 
      formatter: '{b}: {c}元 ({d}%)',
      backgroundColor: 'rgba(255, 255, 255, 0.95)',
      borderColor: '#e7e5e4',
      borderWidth: 1,
      textStyle: {
        fontFamily: 'Inter, sans-serif',
        color: '#1c1917',
      },
    },
    series: [
      {
        type: 'pie',
        radius: ['45%', '72%'],
        center: ['50%', '55%'],
        data: [
          { value: 50000, name: '硬件设备', itemStyle: { color: '#1c1917' } },
          { value: 20000, name: '软件授权', itemStyle: { color: '#57534e' } },
          { value: 10000, name: '部署实施', itemStyle: { color: '#a8a29e' } },
          { value: 36000, name: '年度维护', itemStyle: { color: '#d6d3d1' } },
        ],
        emphasis: {
          itemStyle: {
            shadowBlur: 10,
            shadowOffsetX: 0,
            shadowColor: 'rgba(0, 0, 0, 0.1)',
          },
        },
        label: {
          fontFamily: 'Inter, sans-serif',
          color: '#57534e',
          formatter: '{b}\n{d}%',
        },
      },
    ],
  };

  const modelComparisonOption = {
    title: { 
      text: '模型性能与成本权衡', 
      left: 'center',
      textStyle: {
        fontFamily: 'Inter, sans-serif',
        fontSize: 16,
        fontWeight: 600,
        color: '#1c1917',
      },
    },
    tooltip: {
      trigger: 'item',
      backgroundColor: 'rgba(255, 255, 255, 0.95)',
      borderColor: '#e7e5e4',
      borderWidth: 1,
      textStyle: {
        fontFamily: 'Inter, sans-serif',
        color: '#1c1917',
      },
      formatter: (params: any) => {
        const data = params.data;
        return `<div style="font-weight:600">${data.name}</div>
                <div>准确率: ${(data.value[1] * 100).toFixed(1)}%</div>
                <div>推理成本: ¥${data.value[0]}</div>
                <div>延迟: ${data.value[2]}ms</div>`;
      },
    },
    grid: {
      left: '10%',
      right: '10%',
      bottom: '15%',
      top: '15%',
    },
    xAxis: { 
      type: 'value', 
      name: '单次推理成本（元）', 
      nameLocation: 'middle', 
      nameGap: 30,
      axisLine: { lineStyle: { color: '#e7e5e4' } },
      axisTick: { show: false },
      splitLine: { lineStyle: { color: '#f5f5f4' } },
      axisLabel: {
        fontFamily: 'Inter, sans-serif',
        color: '#57534e',
      },
    },
    yAxis: { 
      type: 'value', 
      name: '准确率', 
      min: 0.7, 
      max: 1.0,
      axisLine: { show: false },
      axisTick: { show: false },
      splitLine: { lineStyle: { color: '#f5f5f4' } },
      axisLabel: {
        fontFamily: 'Inter, sans-serif',
        color: '#57534e',
        formatter: (value: number) => `${(value * 100).toFixed(0)}%`,
      },
    },
    series: [
      {
        type: 'scatter',
        symbolSize: (data: number[]) => Math.sqrt(data[3]) / 8,
        data: MODEL_COMPARISON.map((m) => ({
          name: m.name,
          value: [m.inference_cost, m.accuracy, m.latency_ms, m.model_size_mb || 1000],
          itemStyle: {
            color: m.name.includes('8B') ? '#92400e' : '#57534e',
            shadowBlur: m.name.includes('8B') ? 10 : 0,
            shadowColor: 'rgba(146, 64, 14, 0.3)',
          },
        })),
        label: {
          show: true,
          formatter: '{b}',
          position: 'top',
          fontFamily: 'Inter, sans-serif',
          fontSize: 12,
          fontWeight: 500,
          color: '#1c1917',
        },
      },
    ],
  };

  const columns = [
    {
      title: '模型',
      dataIndex: 'name',
      key: 'name',
      render: (name: string) => (
        name.includes('8B') ? (
          <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
            <span style={{
              padding: '2px 8px',
              background: '#92400e',
              color: 'white',
              fontSize: 'var(--text-xs)',
              fontWeight: 700,
              borderRadius: 'var(--radius-sm)',
            }}>
              推荐
            </span>
            <span style={{ fontWeight: 600 }}>{name}</span>
          </div>
        ) : (
          <span style={{ color: 'var(--color-text-secondary)' }}>{name}</span>
        )
      ),
    },
    {
      title: <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}><Target size={14} /> 准确率</div>,
      dataIndex: 'accuracy',
      key: 'accuracy',
      render: (val: number) => (
        <span style={{
          fontWeight: 600,
          color: val >= 0.9 ? 'var(--color-accent)' : 'var(--color-text-primary)',
        }}>
          {formatPercentage(val)}
        </span>
      ),
    },
    {
      title: <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}><DollarSign size={14} /> 推理成本</div>,
      dataIndex: 'inference_cost',
      key: 'inference_cost',
      render: (val: number) => `¥${val.toFixed(3)}`,
    },
    {
      title: <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}><HardDrive size={14} /> 模型大小</div>,
      dataIndex: 'model_size_mb',
      key: 'model_size_mb',
      render: (val: number) => val > 0 ? `${(val / 1024).toFixed(1)}GB` : '云端API',
    },
    {
      title: <div style={{ display: 'flex', alignItems: 'center', gap: 4 }}><Clock size={14} /> 延迟</div>,
      dataIndex: 'latency_ms',
      key: 'latency_ms',
      render: (val: number) => (
        <span style={{
          fontWeight: 500,
          color: val < 300 ? 'var(--color-success)' : 'var(--color-text-secondary)',
        }}>
          {val}ms
        </span>
      ),
    },
  ];

  return (
    <div style={{ maxWidth: 1400, margin: '0 auto' }}>
      {/* Header */}
      <div style={{ marginBottom: 'var(--space-6)' }}>
        <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-3)', marginBottom: 'var(--space-2)' }}>
          <div style={{
            width: 40,
            height: 40,
            background: 'var(--color-text-primary)',
            borderRadius: 'var(--radius-md)',
            display: 'flex',
            alignItems: 'center',
            justifyContent: 'center',
          }}>
            <DollarSign size={20} color="white" />
          </div>
          <h1 style={{
            fontSize: 'var(--text-2xl)',
            fontWeight: 700,
            color: 'var(--color-text-primary)',
            margin: 0,
          }}>
            成本效益分析
          </h1>
        </div>
        <p style={{
          fontSize: 'var(--text-base)',
          color: 'var(--color-text-secondary)',
          margin: 0,
          paddingLeft: 'calc(40px + var(--space-3))',
        }}>
          基于工程造价专业方法，评估AI安全巡检系统的经济价值
        </p>
      </div>

      <Row gutter={[24, 24]}>
        {/* Calculator */}
        <Col span={24}>
          <CostCalculator
            onCalculate={handleCalculate}
            result={analysisResult}
          />
        </Col>

        {/* Results Summary */}
        {analysisResult && (
          <Col span={24}>
            <Row gutter={[16, 16]}>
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
                    }}>
                      <TrendingUp size={22} color="#dc2626" />
                    </div>
                    <div>
                      <p style={{
                        fontSize: 'var(--text-xs)',
                        fontWeight: 600,
                        color: 'var(--color-text-tertiary)',
                        textTransform: 'uppercase',
                        margin: '0 0 var(--space-1)',
                      }}>
                        人工巡检成本
                      </p>
                      <p style={{
                        fontSize: 'var(--text-xl)',
                        fontWeight: 700,
                        color: '#dc2626',
                      }}>
                        ¥{analysisResult.manual_cost_total.toLocaleString()}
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
                    }}>
                      <Zap size={22} color="var(--color-text-primary)" />
                    </div>
                    <div>
                      <p style={{
                        fontSize: 'var(--text-xs)',
                        fontWeight: 600,
                        color: 'var(--color-text-tertiary)',
                        textTransform: 'uppercase',
                        margin: '0 0 var(--space-1)',
                      }}>
                        AI系统成本
                      </p>
                      <p style={{
                        fontSize: 'var(--text-xl)',
                        fontWeight: 700,
                        color: 'var(--color-text-primary)',
                      }}>
                        ¥{analysisResult.ai_cost_total.toLocaleString()}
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
                      background: 'rgba(5, 150, 105, 0.1)',
                      borderRadius: 'var(--radius-md)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                    }}>
                      <TrendingDown size={22} color="var(--color-success)" />
                    </div>
                    <div>
                      <p style={{
                        fontSize: 'var(--text-xs)',
                        fontWeight: 600,
                        color: 'var(--color-text-tertiary)',
                        textTransform: 'uppercase',
                        margin: '0 0 var(--space-1)',
                      }}>
                        总节省
                      </p>
                      <p style={{
                        fontSize: 'var(--text-xl)',
                        fontWeight: 700,
                        color: 'var(--color-success)',
                      }}>
                        ¥{analysisResult.savings_total.toLocaleString()}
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
                      background: 'var(--color-accent-subtle)',
                      borderRadius: 'var(--radius-md)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                    }}>
                      <Award size={22} color="var(--color-accent)" />
                    </div>
                    <div>
                      <p style={{
                        fontSize: 'var(--text-xs)',
                        fontWeight: 600,
                        color: 'var(--color-text-tertiary)',
                        textTransform: 'uppercase',
                        margin: '0 0 var(--space-1)',
                      }}>
                        ROI
                      </p>
                      <p style={{
                        fontSize: 'var(--text-xl)',
                        fontWeight: 700,
                        color: 'var(--color-accent)',
                      }}>
                        {analysisResult.roi_percentage.toFixed(1)}%
                      </p>
                    </div>
                  </div>
                </Card>
              </Col>
            </Row>
          </Col>
        )}

        {/* Charts */}
        {analysisResult && (
          <>
            <Col xs={24} lg={12}>
              <Card 
                title={
                  <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                    <BarChart3 size={18} color="var(--color-text-primary)" />
                    <span style={{ fontWeight: 600 }}>成本对比分析</span>
                  </div>
                }
                bodyStyle={{ padding: 'var(--space-4)' }}
              >
                <ReactECharts option={costComparisonOption} style={{ height: 320 }} />
              </Card>
            </Col>

            <Col xs={24} lg={12}>
              <Card 
                title={
                  <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                    <PieChart size={18} color="var(--color-text-primary)" />
                    <span style={{ fontWeight: 600 }}>成本构成</span>
                  </div>
                }
                bodyStyle={{ padding: 'var(--space-4)' }}
              >
                <ReactECharts option={costStructureOption} style={{ height: 320 }} />
              </Card>
            </Col>
          </>
        )}

        {/* Model Comparison */}
        <Col span={24}>
          <Card
            title={
              <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                <LineChart size={18} color="var(--color-text-primary)" />
                <span style={{ fontWeight: 600 }}>模型性能与成本权衡分析</span>
                <Tooltip title="气泡大小代表模型参数量">
                  <Info size={16} color="var(--color-text-tertiary)" style={{ cursor: 'help' }} />
                </Tooltip>
              </div>
            }
            bodyStyle={{ padding: 'var(--space-5)' }}
          >
            <div style={{
              padding: 'var(--space-4)',
              background: 'var(--color-accent-subtle)',
              borderRadius: 'var(--radius-lg)',
              marginBottom: 'var(--space-5)',
              display: 'flex',
              alignItems: 'flex-start',
              gap: 'var(--space-3)',
            }}>
              <Award size={20} color="var(--color-accent)" style={{ flexShrink: 0, marginTop: 2 }} />
              <div>
                <p style={{
                  fontSize: 'var(--text-sm)',
                  fontWeight: 700,
                  color: 'var(--color-accent)',
                  margin: '0 0 var(--space-1)',
                }}>
                  推荐方案：Qwen-VL-8B 蒸馏模型
                </p>
                <p style={{
                  fontSize: 'var(--text-sm)',
                  color: 'var(--color-text-secondary)',
                  margin: 0,
                }}>
                  在准确率（90%）与推理成本之间取得最佳平衡，适合边缘设备部署，性价比最优。
                </p>
              </div>
            </div>

            <Row gutter={24}>
              <Col xs={24} lg={14}>
                <ReactECharts option={modelComparisonOption} style={{ height: 420 }} />
              </Col>
              <Col xs={24} lg={10}>
                <Table
                  dataSource={MODEL_COMPARISON}
                  columns={columns}
                  pagination={false}
                  size="small"
                  style={{
                    borderRadius: 'var(--radius-lg)',
                    overflow: 'hidden',
                  }}
                />
              </Col>
            </Row>
          </Card>
        </Col>
      </Row>
    </div>
  );
};

export default CostPage;
