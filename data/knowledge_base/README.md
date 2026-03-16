# 知识库目录

本目录包含施工安全规范知识库，用于RAG（检索增强生成）模块。

## 目录结构

```
knowledge_base/
├── regulations/          # 规范文档（Markdown格式）
│   ├── JGJ_80_2016.md   # 高处作业安全技术规范
│   ├── JGJ_59_2011.md   # 建筑施工安全检查标准
│   ├── GB_50656_2011.md # 施工企业安全生产管理规范
│   └── OSHA_1926_Construction.md # 美国OSHA标准（参考）
└── vector_index/         # 向量索引（自动生成）
    └── regulation_index.faiss
```

## 规范文档格式

规范文档采用Markdown格式，便于检索和向量化：

```markdown
### 4.1.1 临边作业防护

**关键要求**:
- 防护栏杆高度1.2m
- 设置上下两道横杆

**风险等级**: ⚠️ 高

**触发条件**:
- 人员距离临边 < 1.2m
- 临边无防护栏杆

**整改建议**:
1. 立即设置防护栏杆
2. 栏杆高度不低于1.2m
```

## 构建向量索引

首次使用或规范更新后，需要重建向量索引：

```python
from src.core.rag_system.retriever import SafetyRegulationRetriever

retriever = SafetyRegulationRetriever(
    knowledge_base_dir="data/knowledge_base/regulations"
)
retriever.build_index(output_path="data/knowledge_base/vector_index/regulation_index.faiss")
```

## 规范检索示例

```python
from src.core.rag_system.retriever import SafetyRegulationRetriever

retriever = SafetyRegulationRetriever(
    index_path="data/knowledge_base/vector_index/regulation_index.faiss"
)

# 检索相关规范
results = retriever.retrieve(
    scene_description="工人未戴安全帽在临边作业",
    risk_type="high",
    top_k=3
)

for r in results:
    print(f"{r.standard_code}: {r.content}")
```

## 规范更新流程

1. 编辑 `regulations/` 目录下的Markdown文件
2. 运行 `src/core/rag_system/build_index.py` 重建索引
3. 验证检索效果
4. 提交版本控制

## 引用规范

- **JGJ 80-2016**: 建筑施工高处作业安全技术规范
- **JGJ 59-2011**: 建筑施工安全检查标准
- **GB 50656-2011**: 施工企业安全生产管理规范
- **OSHA 1926**: 美国职业安全与健康管理局建筑业标准
