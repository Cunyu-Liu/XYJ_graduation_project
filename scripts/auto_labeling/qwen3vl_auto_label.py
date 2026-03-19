#!/usr/bin/env python3
"""
Qwen3-VL 自动标注脚本
用于高处作业安全数据集的自动标注，支持目标检测和安全隐患分析

使用前需要配置环境变量:
    export DASHSCOPE_API_KEY="your_api_key_here"

使用方法:
    python qwen3vl_auto_label.py --config config.yaml
"""

import os
import sys
import json
import yaml
import time
import argparse
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict, field
from datetime import datetime
import logging

try:
    import cv2
    import numpy as np
    from PIL import Image
    from tqdm import tqdm
except ImportError as e:
    print(f"请先安装依赖: pip install opencv-python numpy Pillow tqdm")
    raise

# 添加项目根目录到路径
PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))


@dataclass
class Annotation:
    """标注结果数据类"""
    category: str
    bbox: List[float]  # [x1, y1, x2, y2] 绝对像素坐标
    confidence: float
    category_id: Optional[int] = None
    reasoning: Optional[str] = None  # 思维链内容，用于蒸馏
    attributes: Optional[Dict] = None  # 额外属性（颜色、佩戴状态等）
    
    def to_coco(self, image_id: int, annotation_id: int) -> Dict:
        """转换为COCO格式"""
        x1, y1, x2, y2 = self.bbox
        width = x2 - x1
        height = y2 - y1
        result = {
            "id": annotation_id,
            "image_id": image_id,
            "category_id": self.category_id,
            "bbox": [x1, y1, width, height],
            "area": width * height,
            "iscrowd": 0,
            "score": self.confidence
        }
        if self.attributes:
            result["attributes"] = self.attributes
        return result
    
    def to_yolo(self, img_width: int, img_height: int) -> str:
        """转换为YOLO格式字符串"""
        x1, y1, x2, y2 = self.bbox
        cx = (x1 + x2) / 2 / img_width
        cy = (y1 + y2) / 2 / img_height
        w = (x2 - x1) / img_width
        h = (y2 - y1) / img_height
        return f"{self.category_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


@dataclass
class SafetyAnalysis:
    """安全隐患分析结果"""
    scene_type: str = ""
    person_count: int = 0
    risk_level: str = "低"
    ppe_compliance: Dict = field(default_factory=dict)
    identified_hazards: List[Dict] = field(default_factory=list)
    violated_regulations: List[str] = field(default_factory=list)
    rectification_suggestions: List[str] = field(default_factory=list)
    
    def to_dict(self) -> Dict:
        return asdict(self)


class Qwen3VLAnnotator:
    """Qwen3-VL 自动标注器"""
    
    def __init__(self, config: Dict):
        self.config = config
        self.model_config = config['model']
        self.task_config = config['task']
        self.input_config = config['input']
        self.output_config = config['output']
        self.prompt_config = config['prompt']
        self.post_process_config = config['post_process']
        
        # 初始化类别映射
        self.classes = {cls['name']: cls for cls in self.task_config['classes']}
        self.class_to_id = {cls['name']: cls['id'] for cls in self.task_config['classes']}
        
        # 设置日志（先初始化日志，因为 _init_client 中需要使用）
        self._setup_logging()
        
        # 初始化API客户端
        self._init_client()
        
        # 创建输出目录
        self.output_dir = Path(self.output_config['output_dir'])
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 初始化结果存储
        self.annotations = []
        self.images = []
        self.annotation_id = 1
        self.image_id = 1
        
        # 存储思维链数据用于蒸馏
        self.reasoning_data = {}  # {image_name: reasoning_content}
        
        # 安全隐患分析结果
        self.safety_analyses = {}  # {image_name: SafetyAnalysis}
        
    def _init_client(self):
        """初始化 DashScope API 客户端"""
        # 从环境变量获取API Key
        api_key = os.environ.get('DASHSCOPE_API_KEY')
        if not api_key:
            api_key = self.model_config.get('api_key', '')
        
        if not api_key:
            raise ValueError(
                "未设置 DASHSCOPE_API_KEY 环境变量。\n"
                "请在 ~/.bashrc 或 ~/.zshrc 中添加:\n"
                "export DASHSCOPE_API_KEY='your_api_key_here'"
            )
        
        # 导入 dashscope SDK (需要安装)
        try:
            import dashscope
            dashscope.api_key = api_key
            self.client = dashscope.MultiModalConversation()
            self.logger.info(f"DashScope 客户端初始化成功")
            self.logger.info(f"使用模型: {self.model_config['name']}")
        except ImportError:
            self.logger.error("请先安装 dashscope: pip install dashscope")
            raise
        
    def _setup_logging(self):
        """设置日志"""
        log_config = self.config.get('logging', {})
        log_level = getattr(logging, log_config.get('level', 'INFO'))
        
        # 创建日志目录
        log_file = log_config.get('log_file')
        if log_file:
            log_path = Path(log_file)
            log_path.parent.mkdir(parents=True, exist_ok=True)
        
        # 配置日志
        handlers = [logging.StreamHandler()]
        if log_file:
            handlers.append(logging.FileHandler(log_file, encoding='utf-8'))
        
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=handlers
        )
        self.logger = logging.getLogger('Qwen3VLAnnotator')
        
    def load_image(self, image_path: Path) -> np.ndarray:
        """加载图片"""
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"无法加载图片: {image_path}")
        return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    
    def _save_raw_response(self, image_name: str, raw_response: str, img_width: int, img_height: int):
        """保存原始响应用于调试"""
        try:
            debug_dir = self.output_dir / "raw_responses"
            debug_dir.mkdir(exist_ok=True)
            
            # 提取响应中的所有数字用于分析
            import re
            numbers = [float(n) for n in re.findall(r'\d+\.?\d*', raw_response)[:30]]
            
            with open(debug_dir / f"{Path(image_name).stem}_raw.txt", "w", encoding='utf-8') as f:
                f.write(f"图片: {image_name}\n")
                f.write(f"图片尺寸: {img_width}x{img_height}\n")
                f.write(f"提取的数字(前30): {numbers}\n")
                if numbers:
                    f.write(f"最大数字: {max(numbers)}\n")
                    if all(n <= 1000 for n in numbers if n > 10):
                        f.write("警告: 所有坐标<=1000，可能是0-1000归一化格式!\n")
                f.write("\n" + "="*60 + "\n")
                f.write("原始响应:\n")
                f.write(raw_response)
        except Exception as e:
            self.logger.debug(f"保存原始响应失败: {e}")
    
    def _validate_and_fix_bbox(self, bbox: List[float], img_width: int, img_height: int, category: str) -> List[float]:
        """
        验证并修正边界框坐标 - 修复版
        """
        x1, y1, x2, y2 = bbox
        original = [x1, y1, x2, y2]
        fixed = False
        
        # 1. 检查坐标是否为负数 - 取绝对值
        if any(v < 0 for v in [x1, y1, x2, y2]):
            self.logger.warning(f"    [{category}] 检测到负坐标: {original}")
            x1, y1, x2, y2 = abs(x1), abs(y1), abs(x2), abs(y2)
            fixed = True
        
        # 2. 确保 x1 < x2，如果是XYWH格式需要转换
        # 注意：这里假设输入已经是XYXY格式，只是可能需要交换
        if x1 > x2:
            x1, x2 = x2, x1
            fixed = True
            self.logger.debug(f"    [{category}] x1>x2，已交换")
        
        if y1 > y2:
            y1, y2 = y2, y1
            fixed = True
            self.logger.debug(f"    [{category}] y1>y2，已交换")
        
        # 3. 如果框太小了（小于1像素），可能是归一化坐标未识别
        if (x2 - x1) < 1 or (y2 - y1) < 1:
            if max(x1, y1, x2, y2) <= 1.0:
                self.logger.warning(f"    [{category}] 框太小且坐标<=1，可能是0-1归一化")
                # 这里不直接转换，让上层调用 _convert_bbox 处理
        
        # 4. 如果x2==x1或y2==y1（零宽度/高度），扩展一点点
        if x2 <= x1:
            x2 = x1 + 5
            fixed = True
        if y2 <= y1:
            y2 = y1 + 5
            fixed = True
        
        result = [x1, y1, x2, y2]
        if fixed:
            self.logger.info(f"    [{category}] 坐标修正: {original} -> {[round(v, 1) for v in result]}")
        
        return result
    
    def _convert_bbox(self, bbox: List[float], img_width: int, img_height: int) -> List[float]:
        """
        智能坐标转换：基于坐标分布统计判断格式，而非单一最大值
        """
        if not bbox or len(bbox) != 4:
            return [0, 0, 0, 0]
        
        x1, y1, x2, y2 = bbox
        original = [x1, y1, x2, y2]
        
        # 先提取这一批所有坐标值的统计特征（从原始字符串分析，但这里只能用当前bbox）
        # 我们分析当前bbox内的相对关系
        coords = [x1, y1, x2, y2]
        max_coord = max(abs(v) for v in coords)
        min_coord = min(abs(v) for v in coords)
        avg_coord = sum(abs(v) for v in coords) / 4
        
        self.logger.info(f"    [坐标转换] 原始bbox={original}, 范围[{min_coord:.1f}-{max_coord:.1f}], 图片={img_width}x{img_height}")
        
        # 策略1：明显的0-1归一化（所有值都<1）
        if max_coord <= 1.0:
            result = [x1 * img_width, y1 * img_height, x2 * img_width, y2 * img_height]
            self.logger.info(f"    [坐标转换] 0-1归一化 -> 绝对坐标: {[round(v,1) for v in result]}")
            return result
        
        # 策略2：智能判断是绝对坐标还是0-1000归一化
        max_img = max(img_width, img_height)
        
        # 指标A：坐标是否在图片尺寸附近（绝对坐标的特征）
        # 如果80%的坐标在图片尺寸的0.1-1.5倍范围内，认为是绝对坐标
        in_image_range = sum(1 for c in coords if max_img * 0.05 < c <= max_img * 1.5)
        ratio_in_range = in_image_range / 4
        
        # 指标B：坐标是否在100-1000范围内且与图片尺寸无关（0-1000归一化的特征）
        # 如果坐标在100-1000之间，但明显大于图片尺寸（>0.8*max_img），则可能是0-1000
        in_1000_range = all(10 <= c <= 1000 for c in coords)
        significantly_larger = min_coord > max_img * 0.6  # 最小坐标都大于图片60%
        
        # 指标C：检查是否可能是0-1000（典型值如>700对于640图来说不合理作为绝对坐标）
        likely_1000_normalized = (
            in_1000_range and 
            (max_coord > max_img * 0.9 or significantly_larger) and
            avg_coord > 200  # 平均值不能太小，避免小图的绝对坐标误判
        )
        
        self.logger.debug(f"    [坐标分析] 在图范围内比例: {ratio_in_range:.0%}, "
                        f"疑似0-1000: {likely_1000_normalized}, "
                        f"最小/最大: {min_coord:.1f}/{max_coord:.1f}")
        
        # 决策：优先判断为绝对坐标（如果大部分值在合理范围内）
        if ratio_in_range >= 0.75 and not likely_1000_normalized:
            self.logger.info(f"    [坐标转换] 识别为绝对像素坐标(分布匹配0-{max_img})，直接使用")
            return original
        
        # 决策：0-1000归一化（只有当坐标明显大于图片尺寸或呈现100-1000分布）
        if likely_1000_normalized or (in_1000_range and max_coord > 800 and max_img <= 640):
            scale_x = img_width / 1000.0
            scale_y = img_height / 1000.0
            result = [x1 * scale_x, y1 * scale_y, x2 * scale_x, y2 * scale_y]
            self.logger.info(f"    [坐标转换] 0-1000归一化(统计判断) -> 绝对坐标: {[round(v,1) for v in result]}")
            return result
        
        # 策略3：处理异常值（如2016这种噪声）
        # 如果最大值异常大但其他值正常，可能是混合噪声，尝试修复
        if max_coord > max_img * 2 and min_coord < max_img * 1.2:
            # 过滤掉明显异常的坐标，用中位数或图片尺寸裁剪
            self.logger.warning(f"    [坐标转换] 检测到异常大值{max_coord:.1f}，尝试修复")
            # 裁剪到合理范围
            clamped = [min(c, max_img * 1.2) for c in coords]
            return clamped
        
        # 兜底：优先认为是绝对坐标（对于640图，0-640是最可能的）
        self.logger.info(f"    [坐标转换] 默认作为绝对坐标处理")
        return original
    
    def call_qwen3vl(self, image_path: Path) -> tuple[List[Annotation], str, Optional[SafetyAnalysis]]:
        """
        调用 Qwen3-VL API 进行标注
        
        Returns:
            (annotations, reasoning_content, safety_analysis): 标注列表、思维链内容和安全分析
        """
        try:
            # 获取图片尺寸
            from PIL import Image
            with Image.open(image_path) as img:
                img_width, img_height = img.size
            
            # 构建提示词
            classes_str = ", ".join([cls['name'] for cls in self.task_config['classes']])
            user_prompt = self.prompt_config['user_prompt_template'].format(
                classes=classes_str,
                img_width=img_width,
                img_height=img_height
            )
            
            # 读取图片并转换为base64
            import base64
            with open(image_path, 'rb') as f:
                image_base64 = base64.b64encode(f.read()).decode('utf-8')
            
            # 构建消息
            messages = [
                {
                    "role": "system",
                    "content": [{"text": self.prompt_config['system_prompt']}]
                },
                {
                    "role": "user",
                    "content": [
                        {"image": f"data:image/jpeg;base64,{image_base64}"},
                        {"text": user_prompt}
                    ]
                }
            ]
            
            # 调用API - 开启思维链
            self.logger.info(f"  调用模型: {self.model_config['name']}")
            response = self.client.call(
                model=self.model_config['name'],
                messages=messages,
                enable_thinking=True  # 开启思维链
            )
            
            # 解析响应
            if response.status_code == 200:
                message = response.output.choices[0].message
                content = message.content
                
                # 获取思维链内容
                reasoning_content = ""
                if hasattr(message, 'reasoning_content') and message.reasoning_content:
                    reasoning_content = message.reasoning_content
                    self.logger.info(f"  获取到思维链内容，长度: {len(reasoning_content)}")
                
                # DashScope 返回的 content 是列表格式，需要提取文本
                if isinstance(content, list):
                    text_parts = [item.get('text', '') for item in content if isinstance(item, dict) and item.get('text')]
                    result = '\n'.join(text_parts)
                else:
                    result = content
                
                # 保存原始响应用于调试
                self._save_raw_response(image_path.name, result, img_width, img_height)
                
                self.logger.debug(f"API返回结果: {result[:500]}...")
                annotations, safety_analysis = self.parse_result(result, img_width, img_height)
                
                # 为每个标注添加思维链
                for ann in annotations:
                    ann.reasoning = reasoning_content
                
                return annotations, reasoning_content, safety_analysis
            else:
                self.logger.error(f"API调用失败: {response.message}")
                return [], "", None
                
        except Exception as e:
            self.logger.error(f"调用Qwen3-VL时出错: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
            return [], "", None
    
    def parse_result(self, result: str, img_width: int = None, img_height: int = None) -> tuple[List[Annotation], Optional[SafetyAnalysis]]:
        """解析模型返回的结果
        
        Args:
            result: API返回的结果字符串
            img_width: 图片宽度（用于转换归一化坐标）
            img_height: 图片高度（用于转换归一化坐标）
            
        Returns:
            (annotations, safety_analysis): 标注列表和安全分析结果
        """
        annotations = []
        safety_analysis = None
        
        # 紧急诊断：打印模型原始返回和坐标分析
        if img_width and img_height and isinstance(result, str):
            import re
            self.logger.info(f"  [诊断] 图片尺寸: {img_width}x{img_height}")
            self.logger.info(f"  [诊断] 模型原始返回片段: {str(result)[:150]}...")
            
            # 提取坐标相关数字（10-2000范围）
            numbers = [float(n) for n in re.findall(r'\d+\.?\d*', result) if 10 < float(n) < 2000][:8]
            if numbers:
                self.logger.info(f"  [诊断] 提取的坐标相关数字: {numbers}")
                
                # 检测典型Qwen格式（100-1000范围）
                coord_nums = [n for n in numbers if 100 <= n <= 1000]
                if len(coord_nums) >= 4:  # 至少有4个坐标值
                    self.logger.warning(f"  [诊断] ⚠️ 检测到典型Qwen格式(100-1000范围)，将按0-1000归一化处理")
                    self.logger.info(f"  [诊断] 建议缩放比例: 1/1000 = {img_width/1000:.2f}")
        
        try:
            self.logger.debug(f"解析结果，原始内容: {result[:1000]}")
            
            # 尝试解析JSON
            if isinstance(result, str):
                result = result.strip()
                # 提取JSON部分（支持数组和对象）
                start_obj = result.find('{')
                start_arr = result.find('[')
                
                if start_obj != -1 and (start_arr == -1 or start_obj < start_arr):
                    # 对象格式
                    end = result.rfind('}')
                    if start_obj != -1 and end != -1:
                        result = json.loads(result[start_obj:end+1])
                elif start_arr != -1:
                    # 数组格式
                    end = result.rfind(']')
                    if end != -1:
                        result = json.loads(result[start_arr:end+1])
                    else:
                        result = json.loads(result)
                else:
                    result = json.loads(result)
            
            # 解析标注列表
            if isinstance(result, dict):
                ann_list = result.get('annotations', [])
                # 解析安全隐患分析
                safety_dict = result.get('safety_analysis', {})
                if safety_dict:
                    safety_analysis = SafetyAnalysis(
                        scene_type=safety_dict.get('scene_type', ''),
                        person_count=safety_dict.get('person_count', 0),
                        ppe_compliance=safety_dict.get('ppe_compliance', {}),
                        identified_hazards=safety_dict.get('identified_hazards', []),
                        risk_level=safety_dict.get('risk_level', '低'),
                        violated_regulations=safety_dict.get('violated_regulations', []),
                        rectification_suggestions=safety_dict.get('rectification_suggestions', [])
                    )
            elif isinstance(result, list):
                ann_list = result
            else:
                ann_list = []
            
            self.logger.info(f"  解析到 {len(ann_list)} 个原始标注")
            
            # 提取标注
            helmet_count = 0
            for ann in ann_list:
                if not isinstance(ann, dict):
                    continue
                category = ann.get('category', '').lower()
                
                # 映射到标准类别名
                if category not in self.classes:
                    # 尝试模糊匹配
                    for cls_name in self.classes.keys():
                        if cls_name in category or category in cls_name:
                            category = cls_name
                            break
                    else:
                        self.logger.warning(f"    跳过未知类别: {category}")
                        continue
                
                bbox = ann.get('bbox', [0, 0, 0, 0])
                
                # 详细调试日志 - 显示模型返回的原始数据
                self.logger.info(f"    [{category}] 模型返回bbox: {bbox}")
                
                # 统计头盔
                if category == 'helmet':
                    helmet_count += 1
                
                # 检查并转换坐标格式
                if img_width and img_height:
                    bbox_converted = self._convert_bbox(bbox, img_width, img_height)
                    bbox = bbox_converted
                
                # 坐标验证和修正
                coord_config = self.post_process_config.get('coord_validation', {})
                if coord_config.get('enabled', True):
                    bbox = self._validate_and_fix_bbox(bbox, img_width, img_height, category)
                
                # 确保坐标不越界
                bbox_clamped = [
                    max(0, min(bbox[0], img_width)),
                    max(0, min(bbox[1], img_height)),
                    max(0, min(bbox[2], img_width)),
                    max(0, min(bbox[3], img_height))
                ]
                
                if bbox_clamped != bbox:
                    self.logger.info(f"    [{category}] 越界修复: {[round(v, 1) for v in bbox]} → {[round(v, 1) for v in bbox_clamped]}")
                    bbox = bbox_clamped
                
                # 确保 x2 > x1, y2 > y1
                if bbox[2] <= bbox[0]:
                    self.logger.warning(f"    [{category}] x2 <= x1，修正中")
                    bbox[2] = bbox[0] + 10
                if bbox[3] <= bbox[1]:
                    self.logger.warning(f"    [{category}] y2 <= y1，修正中")
                    bbox[3] = bbox[1] + 10
                
                # 计算宽高用于验证
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                
                # 过滤过小或过大的框
                min_size = coord_config.get('min_box_size', 10)
                max_ratio = coord_config.get('max_box_ratio', 0.9)
                
                if w < min_size or h < min_size:
                    self.logger.warning(f"    [{category}] 框太小({w:.1f}x{h:.1f})，跳过")
                    continue
                if w > img_width * max_ratio or h > img_height * max_ratio:
                    self.logger.warning(f"    [{category}] 框太大({w:.1f}x{h:.1f})，跳过")
                    continue
                
                self.logger.info(f"    [{category}] 最终bbox: {[round(v, 1) for v in bbox]}, 宽={w:.1f}, 高={h:.1f}")
                
                confidence = ann.get('confidence', 0.5)
                attributes = ann.get('attributes', {})
                
                # 过滤低置信度
                if confidence < self.post_process_config['conf_threshold']:
                    self.logger.info(f"    [{category}] 置信度{confidence:.2f}低于阈值，跳过")
                    continue
                
                # 头盔的宽高比检查（仅作为警告）
                if category == 'helmet':
                    aspect_ratio = w / h if h > 0 else 0
                    ratio_min = self.post_process_config.get('helmet_aspect_ratio_min', 0.6)
                    ratio_max = self.post_process_config.get('helmet_aspect_ratio_max', 1.5)
                    if aspect_ratio < ratio_min or aspect_ratio > ratio_max:
                        self.logger.warning(f"    [helmet] 宽高比异常({aspect_ratio:.2f})，请检查标注是否准确")
                
                annotation = Annotation(
                    category=category,
                    bbox=bbox,
                    confidence=confidence,
                    category_id=self.class_to_id.get(category, -1),
                    attributes=attributes if attributes else None
                )
                annotations.append(annotation)
            
            self.logger.info(f"  头盔检测数量: {helmet_count}")
            
        except Exception as e:
            self.logger.error(f"解析结果时出错: {e}")
            import traceback
            self.logger.debug(traceback.format_exc())
        
        return annotations, safety_analysis
    
    def apply_nms(self, annotations: List[Annotation]) -> List[Annotation]:
        """应用非极大值抑制 (NMS)"""
        if not self.post_process_config['nms']['enabled'] or len(annotations) <= 1:
            return annotations
        
        # 按类别分组进行NMS
        iou_threshold = self.post_process_config['nms']['iou_threshold']
        result = []
        
        for class_id in set(ann.category_id for ann in annotations):
            class_anns = [ann for ann in annotations if ann.category_id == class_id]
            
            # 提取边界框和分数
            boxes = np.array([ann.bbox for ann in class_anns])
            scores = np.array([ann.confidence for ann in class_anns])
            
            # 转换为 xyxy 格式进行 NMS
            indices = cv2.dnn.NMSBoxes(
                boxes.tolist(),
                scores.tolist(),
                self.post_process_config['conf_threshold'],
                iou_threshold
            )
            
            if len(indices) > 0:
                for idx in indices.flatten():
                    result.append(class_anns[idx])
        
        return result
    
    def visualize(self, image: np.ndarray, annotations: List[Annotation], 
                  output_path: Path, img_width: int = None, img_height: int = None):
        """可视化标注结果
        
        Args:
            image: RGB格式图片
            annotations: 标注列表
            output_path: 输出路径
            img_width: 图片宽度（用于调试显示）
            img_height: 图片高度（用于调试显示）
        """
        import cv2
        import numpy as np
        
        img_vis = image.copy()
        h, w = img_vis.shape[:2]
        
        # 在左上角显示图片信息
        info_text = f"Image: {w}x{h}"
        if img_width and img_height:
            info_text += f" (orig: {img_width}x{img_height})"
        cv2.putText(img_vis, info_text, (10, 30),
                   cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
        
        for idx, ann in enumerate(annotations):
            x1, y1, x2, y2 = map(int, ann.bbox)
            
            # 获取类别颜色
            color_str = self.classes.get(ann.category, {}).get('color', '#00FF00')
            color = tuple(int(color_str.lstrip('#')[i:i+2], 16) 
                         for i in (4, 2, 0))  # BGR格式
            
            # 绘制边界框
            cv2.rectangle(img_vis, (x1, y1), (x2, y2), color, 2)
            
            # 绘制标签
            label = f"{ann.category}: {ann.confidence:.2f}"
            (text_w, text_h), _ = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1
            )
            
            # 标签背景
            cv2.rectangle(img_vis, (x1, y1-text_h-8), (x1+text_w+10, y1), color, -1)
            # 类别和置信度
            cv2.putText(img_vis, label, (x1+5, y1-5),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
            
            # 绘制角点标记
            cv2.circle(img_vis, (x1, y1), 4, (0, 0, 255), -1)  # 左上角红色
            cv2.circle(img_vis, (x2, y2), 4, (255, 0, 0), -1)  # 右下角蓝色
        
        # 保存为BGR格式
        cv2.imwrite(str(output_path), cv2.cvtColor(img_vis, cv2.COLOR_RGB2BGR))
        self.logger.info(f"   可视化结果已保存: {output_path}")
    
    def process_image(self, image_path: Path) -> tuple[List[Annotation], Optional[SafetyAnalysis]]:
        """处理单张图片"""
        self.logger.info(f"处理图片: {image_path.name}")
        
        # 调用模型，获取标注、思维链和安全分析
        annotations, reasoning, safety_analysis = self.call_qwen3vl(image_path)
        
        # 保存思维链
        if reasoning:
            self.reasoning_data[image_path.name] = reasoning
        
        # 保存安全隐患分析
        if safety_analysis:
            self.safety_analyses[image_path.name] = safety_analysis
        
        # 应用NMS
        annotations = self.apply_nms(annotations)
        
        self.logger.info(f"  图片 {image_path.name} 检测到 {len(annotations)} 个目标")
        
        return annotations, safety_analysis
    
    def process_batch(self, image_paths: List[Path]):
        """批量处理图片"""
        for image_path in tqdm(image_paths, desc="标注进度"):
            try:
                # 加载图片
                image = self.load_image(image_path)
                height, width = image.shape[:2]
                
                # 处理图片
                annotations, safety_analysis = self.process_image(image_path)
                
                # 添加到结果
                self.images.append({
                    "id": self.image_id,
                    "file_name": image_path.name,
                    "width": width,
                    "height": height
                })
                
                for ann in annotations:
                    self.annotations.append(
                        ann.to_coco(self.image_id, self.annotation_id)
                    )
                    self.annotation_id += 1
                
                # 保存可视化结果
                if self.output_config['save_visualization']:
                    vis_dir = self.output_dir / "visualizations"
                    vis_dir.mkdir(exist_ok=True)
                    self.visualize(image, annotations, vis_dir / image_path.name, width, height)
                
                # 保存中间结果（包含思维链和安全分析）
                if self.output_config.get('save_intermediate', False):
                    self._save_intermediate_result(image_path.name, annotations, 
                                                   width, height, safety_analysis)
                
                self.image_id += 1
                
                # 避免API限流
                time.sleep(0.5)
                
            except Exception as e:
                self.logger.error(f"处理 {image_path.name} 时出错: {e}")
                import traceback
                self.logger.debug(traceback.format_exc())
                continue
    
    def _save_intermediate_result(self, image_name: str, annotations: List[Annotation], 
                                  width: int, height: int, 
                                  safety_analysis: SafetyAnalysis = None):
        """保存中间结果（用于调试）"""
        intermediate_dir = self.output_dir / "intermediate"
        intermediate_dir.mkdir(exist_ok=True)
        
        result = {
            "image_name": image_name,
            "width": width,
            "height": height,
            "annotations": [
                {
                    "category": ann.category,
                    "bbox": ann.bbox,
                    "confidence": ann.confidence,
                    "category_id": ann.category_id,
                    "attributes": ann.attributes
                }
                for ann in annotations
            ]
        }
        
        if safety_analysis:
            result["safety_analysis"] = safety_analysis.to_dict()
        
        output_path = intermediate_dir / f"{Path(image_name).stem}_result.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(result, f, indent=2, ensure_ascii=False)
    
    def _save_reasoning_for_distillation(self):
        """保存思维链数据用于知识蒸馏"""
        reasoning_dir = self.output_dir / "distillation_data"
        reasoning_dir.mkdir(exist_ok=True)
        
        # 构建蒸馏数据
        distillation_data = {}
        for img_info in self.images:
            img_name = img_info['file_name']
            if img_name in self.reasoning_data:
                # 获取该图片的标注
                img_annotations = [
                    ann for ann in self.annotations 
                    if ann['image_id'] == img_info['id']
                ]
                
                # 获取安全分析
                safety = self.safety_analyses.get(img_name)
                
                distillation_data[img_name] = {
                    "reasoning": self.reasoning_data[img_name],
                    "annotations": img_annotations,
                    "image_info": img_info,
                    "safety_analysis": safety.to_dict() if safety else {}
                }
        
        # 保存为JSON
        output_path = reasoning_dir / "reasoning_data.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(distillation_data, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"思维链数据已保存到: {output_path}")
        self.logger.info(f"共 {len(distillation_data)} 条记录可用于蒸馏")
        
        # 同时保存为简化格式（图像-问答对）
        qa_pairs = []
        for img_name, data in distillation_data.items():
            qa_pairs.append({
                "image": img_name,
                "question": "请检测图片中的高处作业安全相关目标，并分析安全隐患",
                "reasoning": data["reasoning"],
                "answer": {
                    "annotations": data["annotations"],
                    "safety_analysis": data.get("safety_analysis", {})
                }
            })
        
        qa_path = reasoning_dir / "qa_pairs.json"
        with open(qa_path, 'w', encoding='utf-8') as f:
            json.dump(qa_pairs, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"QA对已保存到: {qa_path}")
    
    def _save_safety_analysis_report(self):
        """保存安全隐患分析报告"""
        if not self.safety_analyses:
            self.logger.info("没有安全隐患分析数据需要保存")
            return
        
        report_dir = self.output_dir / "safety_reports"
        report_dir.mkdir(exist_ok=True)
        
        # 汇总统计
        total_images = len(self.safety_analyses)
        risk_distribution = {}
        total_hazards = 0
        all_violations = []
        
        for img_name, analysis in self.safety_analyses.items():
            risk_level = analysis.risk_level
            risk_distribution[risk_level] = risk_distribution.get(risk_level, 0) + 1
            total_hazards += len(analysis.identified_hazards)
            all_violations.extend(analysis.violated_regulations)
        
        summary = {
            "generated_at": datetime.now().isoformat(),
            "total_images_analyzed": total_images,
            "risk_distribution": risk_distribution,
            "total_hazards_identified": total_hazards,
            "common_violations": list(set(all_violations)),
            "image_analyses": {img_name: analysis.to_dict() 
                              for img_name, analysis in self.safety_analyses.items()}
        }
        
        report_path = report_dir / "safety_analysis_report.json"
        with open(report_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"安全隐患分析报告已保存: {report_path}")
        self.logger.info(f"  风险分布: {risk_distribution}")
        self.logger.info(f"  总隐患数: {total_hazards}")
    
    def _save_auto_labels_for_distillation(self):
        """保存与 prepare_distillation.py 兼容的自动标注格式"""
        auto_labels = []
        
        # 从思维链中提取场景描述和风险评估
        for img_info in self.images:
            img_name = img_info['file_name']
            img_id = Path(img_name).stem
            
            # 获取该图片的标注
            img_annotations = [
                ann for ann in self.annotations 
                if ann['image_id'] == img_info['id']
            ]
            
            # 转换为 DetectionResult 格式 (x1,y1,x2,y2)
            detections = []
            for ann in img_annotations:
                x, y, w, h = ann['bbox']  # COCO格式: xywh
                detection = {
                    "category": self._get_category_name(ann['category_id']),
                    "bbox": {
                        "x1": x,
                        "y1": y,
                        "x2": x + w,
                        "y2": y + h
                    },
                    "confidence": ann.get('score', 0.5)
                }
                if 'attributes' in ann:
                    detection["attributes"] = ann['attributes']
                detections.append(detection)
            
            # 获取思维链内容
            reasoning = self.reasoning_data.get(img_name, "")
            
            # 获取安全分析
            safety = self.safety_analyses.get(img_name)
            
            # 从思维链中提取场景描述
            scene_description = self._extract_scene_description(reasoning, detections)
            
            # 从安全分析中获取风险评估
            if safety:
                risk_assessment = f"风险等级: {safety.risk_level}\n"
                if safety.identified_hazards:
                    risk_assessment += "识别隐患:\n"
                    for hazard in safety.identified_hazards:
                        risk_assessment += f"- [{hazard.get('severity', '未知')}] {hazard.get('description', '')}\n"
                if safety.rectification_suggestions:
                    risk_assessment += "整改建议:\n"
                    for sugg in safety.rectification_suggestions:
                        risk_assessment += f"- {sugg}\n"
            else:
                risk_assessment = self._extract_risk_assessment(reasoning, detections)
            
            label_data = {
                "image_path": str(Path(self.input_config['image_dir']) / img_name),
                "image_id": img_id,
                "detections": detections,
                "scene_description": scene_description,
                "risk_assessment": risk_assessment,
                "confidence": sum(d['confidence'] for d in detections) / max(len(detections), 1),
                "reasoning": reasoning
            }
            
            # 添加安全分析详情
            if safety:
                label_data["safety_analysis"] = safety.to_dict()
            
            auto_labels.append(label_data)
        
        # 保存为 auto_labels_all.json
        output_path = self.output_dir / "auto_labels_all.json"
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(auto_labels, f, ensure_ascii=False, indent=2)
        
        self.logger.info(f"自动标注数据(蒸馏格式)已保存到: {output_path}")
        self.logger.info(f"共 {len(auto_labels)} 个样本")
    
    def _get_category_name(self, category_id: int) -> str:
        """通过category_id获取类别名称"""
        for cls in self.task_config['classes']:
            if cls['id'] == category_id:
                return cls['name']
        return "unknown"
    
    def _extract_scene_description(self, reasoning: str, detections: List[Dict]) -> str:
        """从思维链中提取场景描述"""
        if not reasoning:
            categories = [d['category'] for d in detections]
            if categories:
                return f"检测到: {', '.join(set(categories))}"
            return "未检测到目标"
        
        lines = reasoning.strip().split('\n')
        description = []
        for line in lines:
            if len('\n'.join(description)) > 300:
                break
            description.append(line)
        return '\n'.join(description) if description else reasoning[:300]
    
    def _extract_risk_assessment(self, reasoning: str, detections: List[Dict]) -> str:
        """从思维链中提取风险评估"""
        if not reasoning:
            return "待评估"
        
        risk_keywords = ['风险', '危险', '安全', '违规', '隐患', 'risk', 'danger', 'safety']
        lines = reasoning.split('\n')
        
        risk_lines = []
        for line in lines:
            if any(kw in line.lower() for kw in risk_keywords):
                risk_lines.append(line)
        
        if risk_lines:
            return '\n'.join(risk_lines[:5])
        
        return reasoning[-300:] if len(reasoning) > 300 else reasoning
    
    def save_results(self):
        """保存标注结果"""
        # COCO格式
        if self.task_config['output_format'] == 'coco':
            coco_output = {
                "info": {
                    "description": self.task_config['description'],
                    "version": "1.0",
                    "year": datetime.now().year,
                    "date_created": datetime.now().isoformat()
                },
                "images": self.images,
                "annotations": self.annotations,
                "categories": [
                    {
                        "id": cls['id'],
                        "name": cls['name'],
                        "supercategory": "object"
                    }
                    for cls in self.task_config['classes']
                ]
            }
            
            output_path = self.output_dir / "annotations.json"
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(coco_output, f, indent=2, ensure_ascii=False)
            self.logger.info(f"COCO格式标注已保存: {output_path}")
        
        # YOLO格式
        elif self.task_config['output_format'] == 'yolo':
            labels_dir = self.output_dir / "labels"
            labels_dir.mkdir(exist_ok=True)
            
            # 按图片分组
            img_to_anns = {}
            for img in self.images:
                img_to_anns[img['id']] = []
            
            for ann in self.annotations:
                img_to_anns[ann['image_id']].append(ann)
            
            # 保存为YOLO格式
            for img in self.images:
                lines = []
                for ann in img_to_anns[img['id']]:
                    x, y, w, h = ann['bbox']
                    cx = (x + w/2) / img['width']
                    cy = (y + h/2) / img['height']
                    nw = w / img['width']
                    nh = h / img['height']
                    lines.append(f"{ann['category_id']} {cx:.6f} {cy:.6f} {nw:.6f} {nh:.6f}")
                
                label_path = labels_dir / f"{Path(img['file_name']).stem}.txt"
                with open(label_path, 'w', encoding='utf-8') as f:
                    f.write('\n'.join(lines))
            
            self.logger.info(f"YOLO格式标注已保存: {labels_dir}")
    
    def run(self):
        """运行自动标注"""
        self.logger.info("=" * 60)
        self.logger.info("Qwen3-VL 自动标注开始")
        self.logger.info("=" * 60)
        self.logger.info(f"输出目录: {self.output_dir}")
        
        # 获取图片列表
        image_dir = Path(self.input_config['image_dir'])
        extensions = self.input_config.get('image_extensions', ['.jpg', '.jpeg', '.png'])
        
        image_paths = []
        for ext in extensions:
            image_paths.extend(image_dir.glob(f"*{ext}"))
        
        self.logger.info(f"找到 {len(image_paths)} 张待标注图片")
        
        # 批量处理
        batch_size = self.input_config.get('batch_size', 1)
        max_images = self.input_config.get('max_images', None)
        
        if max_images:
            image_paths = image_paths[:max_images]
            self.logger.info(f"根据 max_images 限制，将处理 {len(image_paths)} 张图片")
        
        for i in range(0, len(image_paths), batch_size):
            batch = image_paths[i:i+batch_size]
            self.process_batch(batch)
        
        # 保存结果
        self.save_results()
        
        # 保存思维链数据用于蒸馏
        if self.reasoning_data:
            self._save_reasoning_for_distillation()
        
        # 保存安全隐患分析报告
        if self.safety_analyses:
            self._save_safety_analysis_report()
        
        self.logger.info("=" * 60)
        self.logger.info("自动标注完成")
        self.logger.info(f"标注图片数: {len(self.images)}")
        self.logger.info(f"标注框总数: {len(self.annotations)}")
        if self.safety_analyses:
            self.logger.info(f"安全分析数: {len(self.safety_analyses)}")
        self.logger.info("=" * 60)


def main():
    parser = argparse.ArgumentParser(description='Qwen3-VL 自动标注脚本')
    parser.add_argument('--config', type=str, default=None,
                       help='配置文件路径')
    parser.add_argument('--image-dir', type=str, default=None,
                       help='待标注图片目录（覆盖配置文件）')
    parser.add_argument('--output-dir', type=str, default=None,
                       help='输出目录（覆盖配置文件）')
    parser.add_argument('--model', type=str, default=None,
                       help='模型名称（覆盖配置文件）')
    parser.add_argument('--limit', type=int, default=None,
                       help='限制处理的最大图片数量')
    
    args = parser.parse_args()
    
    # 加载配置或创建默认配置
    if args.config and os.path.exists(args.config):
        with open(args.config, 'r', encoding='utf-8') as f:
            config = yaml.safe_load(f)
    else:
        # 创建默认配置
        config = {
            'model': {
                'name': args.model or 'qwen3-vl-235b-a22b-thinking',
                'temperature': 0.7
            },
            'task': {
                'type': 'object_detection',
                'classes': [
                    {'id': 1, 'name': 'person', 'description': '施工人员', 'color': '#FF6B6B'},
                    {'id': 2, 'name': 'helmet', 'description': '安全帽', 'color': '#4ECDC4'},
                    {'id': 3, 'name': 'harness', 'description': '安全带', 'color': '#45B7D1'},
                    {'id': 4, 'name': 'guardrail', 'description': '防护栏杆', 'color': '#96CEB4'},
                    {'id': 5, 'name': 'edge', 'description': '临边', 'color': '#FFEAA7'}
                ]
            },
            'input': {
                'image_dir': args.image_dir or 'data/raw/unlabeled',
                'file_pattern': '*.jpg',
                'limit': args.limit
            },
            'output': {
                'output_dir': args.output_dir or 'data/annotations/auto_labeled',
                'formats': ['coco', 'json'],
                'save_visualization': True,
                'save_intermediate': True
            },
            'prompt': {
                'system_prompt': '你是施工安全专家。请检测图片中的安全相关目标，并分析安全隐患。输出JSON格式。',
                'user_prompt_template': '请检测图片中的施工人员、安全帽、安全带、防护栏杆、临边等目标。图片尺寸: {img_width}x{img_height}。以JSON格式返回检测结果。'
            },
            'post_process': {
                'conf_threshold': 0.5,
                'nms': {'enabled': True, 'iou_threshold': 0.5},
                'coord_validation': {'enabled': True, 'min_box_size': 10, 'max_box_ratio': 0.9}
            },
            'logging': {
                'level': 'INFO'
            }
        }
    
    # 命令行参数覆盖
    if args.image_dir:
        config['input']['image_dir'] = args.image_dir
    if args.output_dir:
        config['output']['output_dir'] = args.output_dir
    if args.model:
        config['model']['name'] = args.model
    if args.limit:
        config['input']['limit'] = args.limit
    
    # 运行标注
    annotator = Qwen3VLAnnotator(config)
    annotator.run()


if __name__ == '__main__':
    main()
