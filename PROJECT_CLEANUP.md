  ┌─────────────────────────────────────────────────────────────────────┐
  │                         完整数据流程                                  │
  ├─────────────────────────────────────────────────────────────────────┤
  │                                                                     │
  │  1. 环境检查                                                        │
  │     bash scripts/setup/check_env.sh                                 │
  │                                                                     │
  │  2. 自动标注                                                        │
  │     bash scripts/data/auto_label.sh                                 │
  │     ↓ 输出: data/annotations/auto_labeled/*.json                    │
  │                                                                     │
  │  3. 知识库构建                                                      │
  │     bash scripts/deployment/build_kb.sh                             │
  │     ↓ 输出: data/knowledge_base/vector_index/index.faiss            │
  │                                                                     │
  │  4. 蒸馏数据准备 ⭐新增                                              │
  │     python scripts/data/prepare_distillation.py                     │
  │     ↓ 输入: 自动标注结果 + 知识库                                   │
  │     ↓ 处理: 调用30B教师API + RAG检索                                │
  │     ↓ 输出: data/processed/distillation_train.json                  │
  │                                                                     │
  │  5. 蒸馏训练                                                        │
  │     bash scripts/training/distill_train.sh                          │
  │     ↓ 输出: models/student/final/                                   │
  │                                                                     │
  │  6. 部署                                                            │
  │     bash scripts/deployment/deploy.sh                               │
  │                                                                     │
  └─────────────────────────────────────────────────────────────────────┘