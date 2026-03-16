/**
 * Knowledge Base Page - Premium Design
 * 3D visualization with Swiss minimalist aesthetic
 */

import React, { useState, useEffect, useCallback } from 'react';
import {
  Row,
  Col,
  Card,
  Input,
  Select,
  List,
  Empty,
  Spin,
} from 'antd';
import {
  Search,
  BookOpen,
  FileText,
  Share2,
  HelpCircle,
  Filter,
  ChevronRight,
  Target,
  Scale,
  AlertCircle,
  Zap,
  Building,
} from 'lucide-react';
import KnowledgeGraph3D from '../components/KnowledgeGraph3D';
import { apiService } from '../services/api';
import type { RegulationItem, KnowledgeNode, KnowledgeEdge } from '../types/api';
import { truncateText } from '../utils/format';

const { Search: SearchInput } = Input;
const { Option } = Select;

// Risk types for filter
const RISK_TYPES = [
  { value: '', label: '全部类型', icon: Filter },
  { value: '高处坠落', label: '高处坠落', icon: Target },
  { value: '物体打击', label: '物体打击', icon: AlertCircle },
  { value: '机械伤害', label: '机械伤害', icon: Zap },
  { value: '触电', label: '触电', icon: Zap },
  { value: '坍塌', label: '坍塌', icon: Building },
];

// Source colors
const SOURCE_COLORS: Record<string, string> = {
  'JGJ 80-2016': '#92400e',
  'JGJ 59-2011': '#0369a1',
  'GB 50656': '#059669',
};

const KnowledgePage: React.FC = () => {
  const [searchQuery, setSearchQuery] = useState('');
  const [selectedRiskType, setSelectedRiskType] = useState('');
  const [regulations, setRegulations] = useState<RegulationItem[]>([]);
  const [filteredRegulations, setFilteredRegulations] = useState<RegulationItem[]>([]);
  const [selectedRegulation, setSelectedRegulation] = useState<RegulationItem | null>(null);
  const [highlightedNodes, setHighlightedNodes] = useState<string[]>([]);
  const [isLoading, setIsLoading] = useState(false);
  const [nodes, setNodes] = useState<KnowledgeNode[]>([]);
  const [edges, setEdges] = useState<KnowledgeEdge[]>([]);

  // Generate mock 3D graph data
  useEffect(() => {
    const generateMockGraph = () => {
      const newNodes: KnowledgeNode[] = [];
      const newEdges: KnowledgeEdge[] = [];

      regulations.forEach((reg, index) => {
        const angle = (index / regulations.length) * Math.PI * 2;
        const radius = 20 + Math.random() * 10;
        const x = Math.cos(angle) * radius;
        const y = Math.sin(angle) * radius;
        const z = (Math.random() - 0.5) * 20;

        newNodes.push({
          id: reg.id,
          label: reg.id,
          category: reg.source,
          x,
          y,
          z,
        });
      });

      for (let i = 0; i < newNodes.length; i++) {
        for (let j = i + 1; j < newNodes.length; j++) {
          if (Math.random() > 0.7) {
            newEdges.push({
              source: newNodes[i].id,
              target: newNodes[j].id,
              weight: Math.random(),
            });
          }
        }
      }

      setNodes(newNodes);
      setEdges(newEdges);
    };

    if (regulations.length > 0) {
      generateMockGraph();
    }
  }, [regulations]);

  // Load regulations on mount
  useEffect(() => {
    loadRegulations();
  }, []);

  const loadRegulations = async () => {
    setIsLoading(true);
    try {
      const mockRegulations: RegulationItem[] = [
        {
          id: 'JGJ80-2016-4.1.1',
          text: '临边作业应设置防护栏杆，防护栏杆应由横杆、立杆及挡脚板组成，防护栏杆应符合下列规定：1 防护栏杆应为两道横杆，上杆距地面高度应为1.2m，下杆应在上杆和挡脚板中间设置。',
          source: 'JGJ 80-2016',
          chapter: '4.1 临边作业',
          risk_type: '高处坠落',
          confidence_score: 0.95,
          metadata: { page: 12, article: '4.1.1' },
        },
        {
          id: 'JGJ80-2016-4.2.1',
          text: '洞口作业应设置防护栏杆或盖板，并应符合下列规定：1 当洞口短边边长为25mm～500mm时，应采用承载力满足使用要求的盖板覆盖。',
          source: 'JGJ 80-2016',
          chapter: '4.2 洞口作业',
          risk_type: '高处坠落',
          confidence_score: 0.92,
          metadata: { page: 14, article: '4.2.1' },
        },
        {
          id: 'JGJ80-2016-5.1.1',
          text: '高处作业人员应正确佩戴符合GB 2811要求的安全帽。',
          source: 'JGJ 80-2016',
          chapter: '5.1 个人防护',
          risk_type: '物体打击',
          confidence_score: 0.88,
          metadata: { page: 20, article: '5.1.1' },
        },
        {
          id: 'JGJ59-2011-3.2.1',
          text: '施工现场应设置明显的安全警示标志，安全警示标志应符合GB 2894的规定。',
          source: 'JGJ 59-2011',
          chapter: '3.2 文明施工',
          risk_type: '综合安全',
          confidence_score: 0.85,
          metadata: { page: 8, article: '3.2.1' },
        },
      ];

      setRegulations(mockRegulations);
      setFilteredRegulations(mockRegulations);
    } finally {
      setIsLoading(false);
    }
  };

  // Handle search
  const handleSearch = useCallback(async () => {
    setIsLoading(true);
    try {
      let filtered = regulations;
      
      if (searchQuery) {
        filtered = filtered.filter(
          (r) =>
            r.text.includes(searchQuery) ||
            r.id.includes(searchQuery) ||
            r.risk_type.includes(searchQuery)
        );
      }

      if (selectedRiskType) {
        filtered = filtered.filter((r) => r.risk_type === selectedRiskType);
      }

      setFilteredRegulations(filtered);

      const topIds = filtered.slice(0, 3).map((r) => r.id);
      setHighlightedNodes(topIds);
    } catch (error) {
      console.error('Search failed:', error);
    } finally {
      setIsLoading(false);
    }
  }, [searchQuery, selectedRiskType, regulations]);

  // Handle regulation selection
  const handleSelectRegulation = (reg: RegulationItem) => {
    setSelectedRegulation(reg);
    setHighlightedNodes([reg.id]);
  };

  // Handle 3D node click
  const handleNodeClick = (node: KnowledgeNode) => {
    const reg = regulations.find((r) => r.id === node.id);
    if (reg) {
      setSelectedRegulation(reg);
    }
  };

  return (
    <div style={{ maxWidth: 1600, margin: '0 auto' }}>
      {/* Search Bar */}
      <Card 
        bodyStyle={{ padding: 'var(--space-5)' }}
        style={{ marginBottom: 'var(--space-5)' }}
      >
        <div style={{
          display: 'flex',
          alignItems: 'center',
          gap: 'var(--space-4)',
          flexWrap: 'wrap',
        }}>
          <div style={{ position: 'relative', flex: 1, minWidth: 300 }}>
            <SearchInput
              placeholder="输入自然语言查询，如：工人靠近临边作业未佩戴安全帽"
              value={searchQuery}
              onChange={(e) => setSearchQuery(e.target.value)}
              onSearch={handleSearch}
              size="large"
              style={{ 
                borderRadius: 'var(--radius-lg)',
              }}
              prefix={
                <Search size={18} color="var(--color-text-tertiary)" />
              }
            />
          </div>
          
          <Select
            placeholder="风险类型"
            value={selectedRiskType}
            onChange={setSelectedRiskType}
            style={{ width: 180 }}
            size="large"
            allowClear
            suffixIcon={<Filter size={16} color="var(--color-text-tertiary)" />}
          >
            {RISK_TYPES.map((type) => (
              <Option key={type.value} value={type.value}>
                <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                  <type.icon size={14} />
                  {type.label}
                </div>
              </Option>
            ))}
          </Select>
          
          <button
            onClick={handleSearch}
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--space-2)',
              padding: 'var(--space-3) var(--space-5)',
              borderRadius: 'var(--radius-md)',
              border: 'none',
              background: 'var(--color-text-primary)',
              color: 'white',
              fontSize: 'var(--text-sm)',
              fontWeight: 600,
              cursor: 'pointer',
              transition: 'all var(--transition-fast)',
            }}
          >
            <Search size={18} />
            检索
          </button>

          <div 
            style={{
              display: 'flex',
              alignItems: 'center',
              gap: 'var(--space-1)',
              padding: 'var(--space-2) var(--space-3)',
              background: 'var(--color-bg-secondary)',
              borderRadius: 'var(--radius-md)',
            }}
            title="RAG语义检索演示：输入自然语言描述，系统将自动匹配相关规范条款"
          >
            <HelpCircle size={16} color="var(--color-text-tertiary)" />
          </div>
        </div>
      </Card>

      {/* Main Content */}
      <Row gutter={[24, 24]}>
        {/* Regulation List */}
        <Col xs={24} lg={8}>
          <Card
            title={
              <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                <BookOpen size={18} color="var(--color-text-primary)" />
                <span style={{ fontWeight: 600 }}>规范条款列表</span>
                <span style={{
                  padding: '2px 10px',
                  background: 'var(--color-bg-secondary)',
                  borderRadius: 'var(--radius-full)',
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                  color: 'var(--color-text-tertiary)',
                }}>
                  {filteredRegulations.length}
                </span>
              </div>
            }
            bodyStyle={{ 
              padding: 0,
              maxHeight: 680,
              overflowY: 'auto',
            }}
          >
            {isLoading ? (
              <div style={{
                display: 'flex',
                flexDirection: 'column',
                alignItems: 'center',
                justifyContent: 'center',
                padding: 'var(--space-12)',
                gap: 'var(--space-3)',
              }}>
                <Spin size="large" />
                <span style={{ color: 'var(--color-text-tertiary)' }}>加载中...</span>
              </div>
            ) : filteredRegulations.length === 0 ? (
              <Empty
                image={
                  <div style={{
                    width: 80,
                    height: 80,
                    background: 'var(--color-bg-secondary)',
                    borderRadius: 'var(--radius-lg)',
                    display: 'flex',
                    alignItems: 'center',
                    justifyContent: 'center',
                    margin: '0 auto var(--space-4)',
                  }}>
                    <BookOpen size={32} color="var(--color-text-muted)" />
                  </div>
                }
                description={
                  <span style={{ color: 'var(--color-text-tertiary)' }}>
                    暂无匹配结果
                  </span>
                }
              />
            ) : (
              <List
                dataSource={filteredRegulations}
                renderItem={(item) => (
                  <List.Item
                    style={{
                      cursor: 'pointer',
                      background: selectedRegulation?.id === item.id 
                        ? 'var(--color-bg-secondary)' 
                        : 'transparent',
                      borderLeft: selectedRegulation?.id === item.id 
                        ? '3px solid var(--color-accent)' 
                        : '3px solid transparent',
                      padding: 'var(--space-4)',
                      transition: 'all var(--transition-fast)',
                      borderBottom: '1px solid var(--color-bg-tertiary)',
                    }}
                    onClick={() => handleSelectRegulation(item)}
                  >
                    <List.Item.Meta
                      title={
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
                            {item.id}
                          </span>
                          <span style={{
                            padding: '2px 8px',
                            background: SOURCE_COLORS[item.source] || 'var(--color-bg-tertiary)',
                            color: 'white',
                            fontSize: 'var(--text-xs)',
                            fontWeight: 600,
                            borderRadius: 'var(--radius-sm)',
                          }}>
                            {item.source}
                          </span>
                        </div>
                      }
                      description={
                        <div style={{ marginTop: 'var(--space-2)' }}>
                          <p style={{
                            fontSize: 'var(--text-sm)',
                            color: 'var(--color-text-secondary)',
                            margin: '0 0 var(--space-2)',
                            lineHeight: 1.6,
                            display: '-webkit-box',
                            WebkitLineClamp: 2,
                            WebkitBoxOrient: 'vertical',
                            overflow: 'hidden',
                          }}>
                            {truncateText(item.text, 100)}
                          </p>
                          <div style={{
                            display: 'flex',
                            alignItems: 'center',
                            gap: 'var(--space-3)',
                          }}>
                            <span style={{
                              fontSize: 'var(--text-xs)',
                              color: 'var(--color-text-tertiary)',
                              fontWeight: 500,
                            }}>
                              {item.chapter}
                            </span>
                            <span style={{
                              padding: '2px 8px',
                              background: 'var(--color-accent-subtle)',
                              color: 'var(--color-accent)',
                              fontSize: 'var(--text-xs)',
                              fontWeight: 600,
                              borderRadius: 'var(--radius-sm)',
                            }}>
                              相似度 {(item.confidence_score * 100).toFixed(1)}%
                            </span>
                          </div>
                        </div>
                      }
                    />
                  </List.Item>
                )}
              />
            )}
          </Card>
        </Col>

        {/* 3D Knowledge Graph */}
        <Col xs={24} lg={16}>
          <Card
            title={
              <div style={{ display: 'flex', alignItems: 'center', gap: 'var(--space-2)' }}>
                <Share2 size={18} color="var(--color-text-primary)" />
                <span style={{ fontWeight: 600 }}>规范知识图谱</span>
                <span style={{
                  padding: '2px 10px',
                  background: 'var(--color-accent-subtle)',
                  color: 'var(--color-accent)',
                  borderRadius: 'var(--radius-full)',
                  fontSize: 'var(--text-xs)',
                  fontWeight: 600,
                }}>
                  3D可视化
                </span>
              </div>
            }
            bodyStyle={{ padding: 'var(--space-4)' }}
          >
            <Row gutter={[24, 24]}>
              <Col span={16}>
                <div style={{
                  background: 'var(--color-bg-secondary)',
                  borderRadius: 'var(--radius-lg)',
                  overflow: 'hidden',
                }}>
                  <KnowledgeGraph3D
                    nodes={nodes}
                    edges={edges}
                    highlightedNodes={highlightedNodes}
                    onNodeClick={handleNodeClick}
                    width={600}
                    height={500}
                  />
                </div>
              </Col>
              
              <Col span={8}>
                {selectedRegulation ? (
                  <div style={{
                    background: 'var(--color-bg-secondary)',
                    borderRadius: 'var(--radius-lg)',
                    padding: 'var(--space-5)',
                    height: '100%',
                  }}>
                    <div style={{
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'space-between',
                      marginBottom: 'var(--space-4)',
                    }}>
                      <h3 style={{
                        fontSize: 'var(--text-lg)',
                        fontWeight: 700,
                        color: 'var(--color-text-primary)',
                        margin: 0,
                      }}>
                        {selectedRegulation.id}
                      </h3>
                      <span style={{
                        padding: '4px 12px',
                        background: SOURCE_COLORS[selectedRegulation.source] || 'var(--color-bg-tertiary)',
                        color: 'white',
                        fontSize: 'var(--text-xs)',
                        fontWeight: 600,
                        borderRadius: 'var(--radius-md)',
                      }}>
                        {selectedRegulation.source}
                      </span>
                    </div>

                    <div style={{
                      display: 'flex',
                      flexDirection: 'column',
                      gap: 'var(--space-3)',
                      marginBottom: 'var(--space-4)',
                    }}>
                      <span style={{
                        padding: 'var(--space-2) var(--space-3)',
                        background: 'var(--color-bg-elevated)',
                        borderRadius: 'var(--radius-md)',
                        fontSize: 'var(--text-sm)',
                        color: 'var(--color-text-secondary)',
                        display: 'flex',
                        alignItems: 'center',
                        gap: 'var(--space-2)',
                      }}>
                        <FileText size={14} color="var(--color-text-tertiary)" />
                        {selectedRegulation.chapter}
                      </span>
                      <span style={{
                        padding: 'var(--space-2) var(--space-3)',
                        background: 'var(--color-accent-subtle)',
                        borderRadius: 'var(--radius-md)',
                        fontSize: 'var(--text-sm)',
                        color: 'var(--color-accent)',
                        fontWeight: 600,
                        display: 'flex',
                        alignItems: 'center',
                        gap: 'var(--space-2)',
                      }}>
                        <AlertCircle size={14} />
                        {selectedRegulation.risk_type}
                      </span>
                    </div>

                    <p style={{
                      fontSize: 'var(--text-base)',
                      lineHeight: 1.8,
                      color: 'var(--color-text-primary)',
                      marginBottom: 'var(--space-4)',
                    }}>
                      {selectedRegulation.text}
                    </p>

                    {selectedRegulation.metadata && (
                      <div style={{
                        padding: 'var(--space-3)',
                        background: 'var(--color-bg-elevated)',
                        borderRadius: 'var(--radius-md)',
                        display: 'flex',
                        alignItems: 'center',
                        gap: 'var(--space-2)',
                      }}>
                        <Scale size={14} color="var(--color-text-tertiary)" />
                        <span style={{
                          fontSize: 'var(--text-xs)',
                          color: 'var(--color-text-tertiary)',
                        }}>
                          第{selectedRegulation.metadata.page}页 · {selectedRegulation.metadata.article}
                        </span>
                      </div>
                    )}

                    <div style={{
                      marginTop: 'var(--space-4)',
                      paddingTop: 'var(--space-4)',
                      borderTop: '1px solid var(--color-bg-tertiary)',
                    }}>
                      <button
                        style={{
                          display: 'flex',
                          alignItems: 'center',
                          gap: 'var(--space-2)',
                          padding: 'var(--space-3) var(--space-4)',
                          borderRadius: 'var(--radius-md)',
                          border: '1px solid var(--color-bg-tertiary)',
                          background: 'var(--color-bg-elevated)',
                          color: 'var(--color-text-secondary)',
                          fontSize: 'var(--text-sm)',
                          fontWeight: 500,
                          cursor: 'pointer',
                          width: '100%',
                          transition: 'all var(--transition-fast)',
                        }}
                      >
                        查看完整条文
                        <ChevronRight size={16} />
                      </button>
                    </div>
                  </div>
                ) : (
                  <div style={{
                    background: 'var(--color-bg-secondary)',
                    borderRadius: 'var(--radius-lg)',
                    padding: 'var(--space-8)',
                    height: '100%',
                    display: 'flex',
                    flexDirection: 'column',
                    alignItems: 'center',
                    justifyContent: 'center',
                    textAlign: 'center',
                  }}>
                    <div style={{
                      width: 80,
                      height: 80,
                      background: 'var(--color-bg-elevated)',
                      borderRadius: 'var(--radius-lg)',
                      display: 'flex',
                      alignItems: 'center',
                      justifyContent: 'center',
                      marginBottom: 'var(--space-4)',
                      boxShadow: 'var(--shadow-sm)',
                    }}>
                      <Target size={32} color="var(--color-text-muted)" />
                    </div>
                    <p style={{
                      fontSize: 'var(--text-base)',
                      fontWeight: 600,
                      color: 'var(--color-text-secondary)',
                      margin: '0 0 var(--space-1)',
                    }}>
                      点击节点查看详情
                    </p>
                    <p style={{
                      fontSize: 'var(--text-sm)',
                      color: 'var(--color-text-tertiary)',
                      margin: 0,
                    }}>
                      在左侧列表或3D图谱中选择规范条款
                    </p>
                  </div>
                )}
              </Col>
            </Row>
          </Card>
        </Col>
      </Row>
    </div>
  );
};

export default KnowledgePage;
