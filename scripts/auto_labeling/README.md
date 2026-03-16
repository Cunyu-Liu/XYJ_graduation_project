# Qwen3-VL 自动标注工具

使用阿里云 `qwen3-vl-235b-a22b-thinking` 模型进行高处作业安全数据集的自动标注。

## 环境准备

### 1. 安装依赖

```bash
pip install dashscope pyyaml opencv-python pillow tqdm
```

### 2. 配置 API Key

获取 DashScope API Key 并设置环境变量：

```bash
# 临时设置（仅当前终端有效）
export DASHSCOPE_API_KEY="your_api_key_here"

# 永久设置（添加到 ~/.bashrc 或 ~/.zshrc）
echo 'export DASHSCOPE_API_KEY="your_api_key_here"' >> ~/.bashrc
source ~/.bashrc
```

### 3. 验证配置

```bash
python -c "import os; print('API Key:', os.environ.get('DASHSCOPE_API_KEY', '未设置'))"
```

## 使用方法

### 基本使用

```bash
cd scripts/auto_labeling

# 使用默认配置
python qwen3vl_auto_label.py

# 指定配置文件
python qwen3vl_auto_label.py --config config.yaml

# 覆盖输入/输出目录
python qwen3vl_auto_label.py \
    --image-dir ../../data/public_datasets/work_at_height_safety/images/test \
    --output-dir ../../data/auto_annotations/results
```

### 配置文件说明

`config.yaml` 包含以下主要配置：

- **model**: 模型配置（名称、API端点等）
- **task**: 标注任务配置（类别、格式等）
- **input**: 输入配置（图片目录、格式等）
- **output**: 输出配置（输出目录、可视化等）
- **prompt**: 提示词配置（系统提示、用户提示等）
- **post_process**: 后处理配置（置信度阈值、NMS等）

### 类别定义

当前配置支持6个类别，与 Work at Height Safety Dataset 对应：

| ID | 类别 | 说明 |
|----|------|------|
| 0 | mewp | 高空作业平台 |
| 1 | person | 作业人员 |
| 2 | harness | 安全带 |
| 3 | helmet | 安全帽 |
| 4 | scaffolding | 脚手架 |
| 5 | ladder | 梯子 |

## 输出格式

### COCO 格式 (默认)

输出文件：`annotations.json`

```json
{
  "images": [...],
  "annotations": [...],
  "categories": [...]
}
```

### YOLO 格式

输出目录：`labels/`

每张图片对应一个 `.txt` 文件，格式为：
```
class_id center_x center_y width height
```

## 可视化结果

如果启用 `save_visualization`，会在输出目录生成 `visualizations/` 文件夹，包含标注框可视化图片。

## 注意事项

1. **API 调用频率**: Qwen3-VL API 有调用频率限制，脚本中已添加适当延迟
2. **费用**: API 调用会产生费用，请根据预算调整批量大小
3. **标注质量**: 建议对自动标注结果进行人工校验
4. **错误处理**: 单张图片处理失败不会中断整个流程

## 故障排查

### API Key 未设置
```
ValueError: 未设置 DASHSCOPE_API_KEY 环境变量
```
解决方法：按照"配置 API Key"部分设置环境变量

### 模型名称错误
```
Error: Invalid model name
```
解决方法：确认模型名称为 `qwen3-vl-235b-a22b-thinking`

### 网络问题
```
Error: Connection timeout
```
解决方法：检查网络连接，或稍后重试

## 参考链接

- [DashScope 文档](https://help.aliyun.com/document_detail/2587494.html)
- [Qwen3-VL 模型介绍](https://modelscope.cn/models/qwen/qwen3-vl-235b-a22b-thinking)
