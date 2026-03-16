# 施工安全VLM系统 - 快速启动指南

本指南帮助您从0到1完整运行整个项目。

## 系统要求

### 最低配置
- Python 3.9+
- 8GB RAM
- 20GB 磁盘空间

### 推荐配置
- Python 3.10+
- CUDA 11.8+ (GPU)
- 32GB RAM
- 50GB SSD

## 1. 环境准备

### 1.1 安装Python依赖

```bash
cd Construction-Safety-VLM

# 创建虚拟环境
python3 -m venv venv
source venv/bin/activate  # Linux/Mac
# 或: venv\Scripts\activate  # Windows

# 升级pip
pip install --upgrade pip setuptools wheel

# 安装核心依赖（必需）
pip install torch torchvision numpy

# 安装完整依赖（推荐）
pip install -r requirements.txt

# 安装项目本身
pip install -e .
```

### 1.2 验证Python安装

```bash
python3 -c "
import sys
sys.path.insert(0, '.')
from src.utils.seed import set_seed
set_seed(42)
print('✓ Python环境验证通过')
"
```

### 1.3 安装前端依赖

```bash
cd frontend

# 使用legacy-peer-deps解决依赖冲突
npm install --legacy-peer-deps


```

## 2. 数据准备

### 2.1 下载数据集（演示模式）

由于实际数据集需要授权，系统会自动生成演示数据：

```bash
# 运行数据下载脚本（会生成演示数据）
bash scripts/01_download_data.sh

# 数据目录结构
# data/
# ├── raw/           # 原始数据
# └── processed/     # 处理后数据
```

### 2.2 数据预处理

```bash
bash scripts/02_preprocess.sh
```

这将：
- 生成合成演示数据
- 创建train/val/test分割
- 生成数据报告

## 3. 启动后端服务

### 3.1 启动FastAPI服务

```bash
# 方法1: 使用部署脚本
bash deployment/start_server.sh

# 方法2: 直接启动
cd src
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

### 3.2 验证后端服务

访问 http://localhost:8000/health

预期响应：
```json
{
  "status": "healthy",
  "model_loaded": true,
  "gpu_available": false,
  "version": "1.0.0"
}
```

## 4. 启动前端

```bash
cd frontend

# 开发模式
npm start

# 访问 http://localhost:3000
```

## 5. 完整功能测试

### 5.1 单图检测测试

1. 打开 http://localhost:3000/detection
2. 上传一张施工现场图片（或选择示例）
3. 点击"开始分析"
4. 查看检测结果和五元组报告

### 5.2 实时监控测试

1. 打开 http://localhost:3000/realtime
2. 查看多摄像头画面
3. 观察风险事件时间轴

### 5.3 知识库测试

1. 打开 http://localhost:3000/knowledge
2. 输入自然语言查询，如："工人站在洞口边没戴安全帽"
3. 查看3D知识图谱和检索结果

### 5.4 成本分析测试

1. 打开 http://localhost:3000/cost-analysis
2. 输入项目参数
3. 查看ROI计算结果和图表

## 6. 模型训练（可选）

```bash
# 快速训练演示（1个epoch）
bash scripts/03_train.sh

# 完整训练
# 修改 configs/config.yaml 中的 max_epochs
# 然后重新运行训练脚本
```

## 7. 模型评估

```bash
bash scripts/04_evaluate.sh
```

## 8. 一键复现

```bash
# 运行完整流程
bash reproduce.sh
```

这将执行：
1. 环境检查
2. 数据下载
3. 数据预处理
4. 知识库构建
5. 模型训练
6. 模型评估

## 常见问题

### Q1: 导入错误 `No module named 'omegaconf'`

A: 安装可选依赖：
```bash
pip install omegaconf hydra-core
```

或仅使用核心功能（无需omegaconf）

### Q2: CUDA out of memory

A: 修改配置文件：
```yaml
# configs/config.yaml
data:
  batch_size: 8  # 减小批次大小
training:
  use_amp: true  # 启用混合精度
```

### Q3: 前端安装失败

A: 使用legacy-peer-deps：
```bash
cd frontend
npm install --legacy-peer-deps
```

### Q4: WebSocket连接失败

A: 检查后端服务是否运行：
```bash
curl http://localhost:8000/health
```

### Q5: 数据下载失败

A: 系统会自动生成演示数据，无需实际下载

## 项目结构

```
Construction-Safety-VLM/
├── src/                    # Python后端代码
│   ├── api/               # FastAPI接口
│   ├── core/              # 核心业务逻辑
│   ├── data/              # 数据流水线
│   ├── evaluation/        # 评估指标
│   ├── models/            # 模型定义
│   ├── training/          # 训练引擎
│   ├── utils/             # 工具函数
│   └── web/               # Streamlit界面
├── frontend/              # React前端
├── scripts/               # Bash脚本
├── configs/               # YAML配置
├── docs/                  # 文档
└── deployment/            # 部署配置
```

## 验证清单

- [ ] Python环境配置完成
- [ ] 前端依赖安装完成
- [ ] 后端服务启动成功
- [ ] 前端服务启动成功
- [ ] 单图检测功能正常
- [ ] 实时监控功能正常
- [ ] 知识库检索正常
- [ ] 成本分析计算正常

## 技术支持

如有问题，请检查：
1. 日志文件：`logs/`目录
2. 后端API文档：http://localhost:8000/docs
3. 项目文档：`docs/`目录
