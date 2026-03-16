/**
 * Detection Page - Premium Design
 * Single image intelligent detection with Swiss minimalist aesthetic
 */

import React, { useRef, useState } from 'react';
import {
  Row,
  Col,
  Card,
  Upload,
  Button,
  Slider,
  Empty,
  Tabs,
  message,
} from 'antd';
import type { UploadFile } from 'antd/es/upload/interface';
import html2canvas from 'html2canvas';
import jsPDF from 'jspdf';
import {
  UploadCloud,
  Camera,
  RefreshCw,
  Download,
  ZoomIn,
  ZoomOut,
  Maximize,
  FileImage,
  Scan,
  FileJson,
  FileText,
  AlertCircle,
  CheckCircle2,
} from 'lucide-react';

import DetectionCanvas, { DetectionCanvasRef } from '../components/DetectionCanvas';
import SafetyReportCard from '../components/SafetyReportCard';
import { useDetection } from '../hooks/useDetection';
import { useUIStore } from '../store/useStore';
import type { DetectionItem, HazardArea } from '../types/api';

const { TabPane } = Tabs;

// Sample images for demo
const SAMPLE_IMAGES = [
  { name: '临边作业示例', url: '/images/sample1.jpg' },
  { name: '洞口防护示例', url: '/images/sample2.jpg' },
  { name: 'PPE检测示例', url: '/images/sample3.jpg' },
];

const DetectionPage: React.FC = () => {
  const canvasRef = useRef<DetectionCanvasRef>(null);
  const reportRef = useRef<HTMLDivElement>(null);
  
  const { confidenceThreshold, setConfidenceThreshold } = useUIStore();
  const {
    isLoading,
    uploadProgress,
    previewUrl,
    currentResult,
    detect,
    setPreview,
    reset,
  } = useDetection({
    onSuccess: (result) => {
      console.log('Detection completed:', result);
    },
  });

  const [activeTab, setActiveTab] = useState('original');
  const [highlightedIds, setHighlightedIds] = useState<string[]>([]);

  // Handle file upload
  const handleUpload = async (file: File) => {
    await detect(file, { confidence_threshold: confidenceThreshold });
    return false;
  };

  // Handle sample image selection
  const handleSampleClick = async (url: string) => {
    setPreview(url);
    message.info('示例图片加载中...');
  };

  // Export to PDF
  const handleExportPDF = async () => {
    if (!reportRef.current || !currentResult) {
      message.warning('请先进行检测');
      return;
    }

    try {
      const canvas = await html2canvas(reportRef.current, {
        scale: 2,
        backgroundColor: '#FFFFFF',
      });

      const imgData = canvas.toDataURL('image/png');
      const pdf = new jsPDF('p', 'mm', 'a4');
      const imgWidth = 210;
      const imgHeight = (canvas.height * imgWidth) / canvas.width;

      pdf.addImage(imgData, 'PNG', 0, 0, imgWidth, imgHeight);
      pdf.text(`生成时间: ${new Date().toLocaleString()}`, 10, imgHeight + 10);
      pdf.text('Construction Safety VLM - AI安全检测系统', 10, imgHeight + 20);

      pdf.save(`safety-report-${currentResult.detection_id}.pdf`);
      message.success('PDF报告已导出');
    } catch (error) {
      message.error('导出失败');
      console.error(error);
    }
  };

  // Export to JSON
  const handleExportJSON = () => {
    if (!currentResult) {
      message.warning('请先进行检测');
      return;
    }

    const dataStr = JSON.stringify(currentResult, null, 2);
    const blob = new Blob([dataStr], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `detection-${currentResult.detection_id}.json`;
    a.click();
    URL.revokeObjectURL(url);
    message.success('JSON数据已导出');
  };

  return (
    <div style={{ maxWidth: 1600, margin: '0 auto' }}>
      <Row gutter={[24, 24]}>
        {/* Left Panel - Controls */}
        <Col xs={24} lg={6}>
          <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-4)' }}>
            {/* Upload Card */}
            <Card 
              title={
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                  <UploadCloud size={18} color="var(--color-text-primary)" />
                  <span style={{ fontWeight: 600 }}>图像上传</span>
                </div>
              }
              bodyStyle={{ padding: 'var(--space-4)' }}
            >
              <Upload.Dragger
                accept="image/*"
                beforeUpload={handleUpload}
                showUploadList={false}
                disabled={isLoading}
                style={{
                  background: 'var(--color-bg-secondary)',
                  border: '2px dashed var(--color-bg-tertiary)',
                  borderRadius: 'var(--radius-lg)',
                  padding: 'var(--space-6)',
                }}
              >
                <div style={{
                  display: 'flex',
                  flexDirection: 'column',
                  alignItems: 'center',
                  gap: 'var(--space-3)',
                }}>
                  <div style={{
                    width: 48,
                    height: 48,
                    background: 'var(--color-bg-elevated)',
                    borderRadius: 'var(--radius-md)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    boxShadow: 'var(--shadow-sm)',
                  }}>
                    <UploadCloud size={24} color="var(--color-text-secondary)" />
                  </div>
                  <div style={{ textAlign: 'center' }}>
                    <p style={{
                      margin: 0,
                      fontSize: 'var(--text-sm)',
                      fontWeight: 500,
                      color: 'var(--color-text-primary)',
                    }}>
                      点击或拖拽上传图像
                    </p>
                    <p style={{
                      margin: 'var(--space-1) 0 0',
                      fontSize: 'var(--text-xs)',
                      color: 'var(--color-text-tertiary)',
                    }}>
                      支持 JPG/PNG 格式，最大 20MB
                    </p>
                  </div>
                </div>
              </Upload.Dragger>

              {/* Sample Images */}
              <div style={{ marginTop: 'var(--space-4)' }}>
                <p style={{
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'var(--color-text-tertiary)',
                  textTransform: 'uppercase',
                  letterSpacing: '0.05em',
                  marginBottom: 'var(--space-3)',
                }}>
                  示例图片
                </p>
                <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-2)' }}>
                  {SAMPLE_IMAGES.map((img) => (
                    <button
                      key={img.name}
                      onClick={() => handleSampleClick(img.url)}
                      style={{
                        display: 'flex',
                        alignItems: 'center',
                        gap: 'var(--space-3)',
                        padding: 'var(--space-3)',
                        borderRadius: 'var(--radius-md)',
                        border: '1px solid var(--color-bg-tertiary)',
                        background: 'var(--color-bg-elevated)',
                        cursor: 'pointer',
                        transition: 'all var(--transition-fast)',
                        textAlign: 'left',
                        width: '100%',
                      }}
                      onMouseEnter={(e) => {
                        e.currentTarget.style.borderColor = 'var(--color-accent)';
                        e.currentTarget.style.boxShadow = 'var(--shadow-sm)';
                      }}
                      onMouseLeave={(e) => {
                        e.currentTarget.style.borderColor = 'var(--color-bg-tertiary)';
                        e.currentTarget.style.boxShadow = 'none';
                      }}
                    >
                      <FileImage size={18} color="var(--color-text-tertiary)" />
                      <span style={{
                        fontSize: 'var(--text-sm)',
                        color: 'var(--color-text-secondary)',
                        fontWeight: 500,
                      }}>
                        {img.name}
                      </span>
                    </button>
                  ))}
                </div>
              </div>
            </Card>

            {/* Detection Settings */}
            <Card
              title={
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                  <Scan size={18} color="var(--color-text-primary)" />
                  <span style={{ fontWeight: 600 }}>检测参数</span>
                </div>
              }
              bodyStyle={{ padding: 'var(--space-4)' }}
            >
              <div>
                <div style={{
                  display: 'flex',
                  justifyContent: 'space-between',
                  alignItems: 'center',
                  marginBottom: 'var(--space-3)',
                }}>
                  <span style={{
                    fontSize: 'var(--text-sm)',
                    color: 'var(--color-text-secondary)',
                  }}>
                    置信度阈值
                  </span>
                  <span style={{
                    fontSize: 'var(--text-sm)',
                    fontWeight: 600,
                    color: 'var(--color-text-primary)',
                    padding: '2px var(--space-2)',
                    background: 'var(--color-bg-secondary)',
                    borderRadius: 'var(--radius-sm)',
                  }}>
                    {confidenceThreshold}
                  </span>
                </div>
                <Slider
                  min={0.1}
                  max={0.9}
                  step={0.05}
                  value={confidenceThreshold}
                  onChange={setConfidenceThreshold}
                  trackStyle={{ background: 'var(--color-text-primary)' }}
                  handleStyle={{
                    borderColor: 'var(--color-text-primary)',
                    background: 'var(--color-bg-elevated)',
                  }}
                />
                <p style={{
                  fontSize: 'var(--text-xs)',
                  color: 'var(--color-text-tertiary)',
                  marginTop: 'var(--space-2)',
                }}>
                  较高的阈值会减少误报，但可能漏检部分目标
                </p>
              </div>
            </Card>

            {/* Actions */}
            <Card bodyStyle={{ padding: 'var(--space-4)' }}>
              <div style={{ display: 'flex', flexDirection: 'column', gap: 'var(--space-3)' }}>
                <button
                  onClick={() => {
                    if (currentResult) {
                      detect(new File([], ''), { confidence_threshold: confidenceThreshold });
                    }
                  }}
                  disabled={!previewUrl || isLoading}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: 'var(--space-2)',
                    padding: 'var(--space-3) var(--space-4)',
                    borderRadius: 'var(--radius-md)',
                    border: 'none',
                    background: isLoading ? 'var(--color-bg-tertiary)' : 'var(--color-text-primary)',
                    color: 'white',
                    fontSize: 'var(--text-sm)',
                    fontWeight: 600,
                    cursor: !previewUrl || isLoading ? 'not-allowed' : 'pointer',
                    opacity: !previewUrl || isLoading ? 0.6 : 1,
                    transition: 'all var(--transition-fast)',
                  }}
                >
                  <Camera size={18} />
                  {isLoading ? '检测中...' : '开始分析'}
                </button>

                <button
                  onClick={reset}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: 'var(--space-2)',
                    padding: 'var(--space-3) var(--space-4)',
                    borderRadius: 'var(--radius-md)',
                    border: '1px solid var(--color-bg-tertiary)',
                    background: 'var(--color-bg-elevated)',
                    color: 'var(--color-text-secondary)',
                    fontSize: 'var(--text-sm)',
                    fontWeight: 500,
                    cursor: 'pointer',
                    transition: 'all var(--transition-fast)',
                  }}
                >
                  <RefreshCw size={16} />
                  重置
                </button>

                <div style={{
                  height: 1,
                  background: 'var(--color-bg-tertiary)',
                  margin: 'var(--space-1) 0',
                }} />

                <button
                  onClick={handleExportPDF}
                  disabled={!currentResult}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: 'var(--space-2)',
                    padding: 'var(--space-3) var(--space-4)',
                    borderRadius: 'var(--radius-md)',
                    border: '1px solid var(--color-bg-tertiary)',
                    background: 'var(--color-bg-elevated)',
                    color: 'var(--color-text-secondary)',
                    fontSize: 'var(--text-sm)',
                    fontWeight: 500,
                    cursor: !currentResult ? 'not-allowed' : 'pointer',
                    opacity: !currentResult ? 0.6 : 1,
                    transition: 'all var(--transition-fast)',
                  }}
                >
                  <FileText size={16} />
                  导出PDF报告
                </button>

                <button
                  onClick={handleExportJSON}
                  disabled={!currentResult}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    gap: 'var(--space-2)',
                    padding: 'var(--space-3) var(--space-4)',
                    borderRadius: 'var(--radius-md)',
                    border: '1px solid var(--color-bg-tertiary)',
                    background: 'var(--color-bg-elevated)',
                    color: 'var(--color-text-secondary)',
                    fontSize: 'var(--text-sm)',
                    fontWeight: 500,
                    cursor: !currentResult ? 'not-allowed' : 'pointer',
                    opacity: !currentResult ? 0.6 : 1,
                    transition: 'all var(--transition-fast)',
                  }}
                >
                  <FileJson size={16} />
                  导出JSON数据
                </button>
              </div>
            </Card>
          </div>
        </Col>

        {/* Center Panel - Visualization */}
        <Col xs={24} lg={12}>
          <Card
            title={
              <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                <Scan size={18} color="var(--color-text-primary)" />
                <span style={{ fontWeight: 600 }}>检测结果可视化</span>
              </div>
            }
            extra={
              <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                <button
                  onClick={() => canvasRef.current?.zoomIn()}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    width: 32,
                    height: 32,
                    borderRadius: 'var(--radius-md)',
                    border: 'none',
                    background: 'var(--color-bg-secondary)',
                    cursor: 'pointer',
                    transition: 'all var(--transition-fast)',
                  }}
                  title="放大"
                >
                  <ZoomIn size={16} color="var(--color-text-secondary)" />
                </button>
                <button
                  onClick={() => canvasRef.current?.zoomOut()}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    width: 32,
                    height: 32,
                    borderRadius: 'var(--radius-md)',
                    border: 'none',
                    background: 'var(--color-bg-secondary)',
                    cursor: 'pointer',
                    transition: 'all var(--transition-fast)',
                  }}
                  title="缩小"
                >
                  <ZoomOut size={16} color="var(--color-text-secondary)" />
                </button>
                <button
                  onClick={() => canvasRef.current?.resetTransform()}
                  style={{
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    width: 32,
                    height: 32,
                    borderRadius: 'var(--radius-md)',
                    border: 'none',
                    background: 'var(--color-bg-secondary)',
                    cursor: 'pointer',
                    transition: 'all var(--transition-fast)',
                  }}
                  title="重置视图"
                >
                  <Maximize size={16} color="var(--color-text-secondary)" />
                </button>
              </div>
            }
            bodyStyle={{ padding: 0 }}
          >
            <Tabs
              activeKey={activeTab}
              onChange={setActiveTab}
              style={{ padding: '0 var(--space-4)' }}
            >
              <TabPane tab="原图" key="original">
                <div style={{
                  minHeight: 500,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  background: 'var(--color-bg-secondary)',
                  borderRadius: '0 0 var(--radius-lg) var(--radius-lg)',
                  padding: 'var(--space-4)',
                }}>
                  {previewUrl ? (
                    <img
                      src={previewUrl}
                      alt="Preview"
                      style={{
                        maxWidth: '100%',
                        maxHeight: 480,
                        objectFit: 'contain',
                        borderRadius: 'var(--radius-md)',
                        boxShadow: 'var(--shadow-md)',
                      }}
                    />
                  ) : (
                    <Empty
                      image={
                        <div style={{
                          width: 80,
                          height: 80,
                          background: 'var(--color-bg-tertiary)',
                          borderRadius: 'var(--radius-lg)',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          margin: '0 auto var(--space-4)',
                        }}>
                          <FileImage size={32} color="var(--color-text-muted)" />
                        </div>
                      }
                      description={
                        <span style={{ color: 'var(--color-text-tertiary)' }}>
                          请上传图像开始检测
                        </span>
                      }
                    />
                  )}
                </div>
              </TabPane>
              
              <TabPane tab="检测结果" key="result">
                <div style={{
                  minHeight: 500,
                  display: 'flex',
                  alignItems: 'center',
                  justifyContent: 'center',
                  background: 'var(--color-bg-secondary)',
                  borderRadius: '0 0 var(--radius-lg) var(--radius-lg)',
                  padding: 'var(--space-4)',
                }}>
                  {previewUrl && currentResult ? (
                    <DetectionCanvas
                      ref={canvasRef}
                      imageUrl={previewUrl}
                      detections={currentResult.detections}
                      hazards={currentResult.hazards}
                      assessments={currentResult.risk_assessments}
                      width={600}
                      height={450}
                      highlightedIds={highlightedIds}
                      onDetectionClick={(detection) => {
                        message.info(`选中: ${detection.type}`);
                        setHighlightedIds([detection.id]);
                      }}
                    />
                  ) : (
                    <Empty
                      image={
                        <div style={{
                          width: 80,
                          height: 80,
                          background: isLoading ? 'var(--color-accent-subtle)' : 'var(--color-bg-tertiary)',
                          borderRadius: 'var(--radius-lg)',
                          display: 'flex',
                          alignItems: 'center',
                          justifyContent: 'center',
                          margin: '0 auto var(--space-4)',
                          animation: isLoading ? 'pulse 2s ease-in-out infinite' : 'none',
                        }}>
                          {isLoading ? (
                            <Scan size={32} color="var(--color-accent)" />
                          ) : (
                            <AlertCircle size={32} color="var(--color-text-muted)" />
                          )}
                        </div>
                      }
                      description={
                        <span style={{ color: 'var(--color-text-tertiary)' }}>
                          {isLoading ? 'AI正在分析图像...' : '请先上传图像'}
                        </span>
                      }
                    />
                  )}
                </div>
              </TabPane>
            </Tabs>
          </Card>
        </Col>

        {/* Right Panel - Results */}
        <Col xs={24} lg={6}>
          <div ref={reportRef}>
            {currentResult ? (
              <SafetyReportCard
                result={currentResult}
                onSuggestionEdit={(id, suggestion) => {
                  message.success('整改建议已保存');
                }}
                onRegulationClick={(reg) => {
                  message.info(`查看规范: ${reg.regulation_id}`);
                }}
              />
            ) : (
              <Card bodyStyle={{ padding: 'var(--space-8)' }}>
                <Empty
                  image={
                    <div style={{
                      width: 64,
                      height: 64,
                      background: 'var(--color-bg-secondary)',
                      borderRadius: 'var(--radius-lg)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      margin: '0 auto var(--space-4)',
                    }}>
                      <CheckCircle2 size={28} color="var(--color-text-muted)" />
                    </div>
                  }
                  description={
                    <div style={{ textAlign: 'center' }}>
                      <p style={{
                        fontSize: 'var(--text-sm)',
                        fontWeight: 600,
                        color: 'var(--color-text-secondary)',
                        margin: '0 0 var(--space-1)',
                      }}>
                        等待检测
                      </p>
                      <p style={{
                        fontSize: 'var(--text-xs)',
                        color: 'var(--color-text-tertiary)',
                        margin: 0,
                      }}>
                        上传图像后将在此显示详细报告
                      </p>
                    </div>
                  }
                />
              </Card>
            )}
          </div>
        </Col>
      </Row>
    </div>
  );
};

export default DetectionPage;
