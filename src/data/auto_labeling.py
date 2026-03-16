#!/usr/bin/env python3
"""
自动标注系统 - API方式
支持阿里云DashScope、OpenRouter等API服务
无需本地30B显存，低成本快速生成标注

使用流程：
1. 准备未标注图片
2. 运行自动标注（API方式）
3. 人工审核
4. 转换为训练格式
"""

import os
import sys
import json
import time
import base64
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Generator
from dataclasses import dataclass, field, asdict
from datetime import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
import argparse

# 配置日志
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class AutoLabelResult:
    """自动标注结果"""
    image_id: str
    image_path: str
    
    # 检测结果
    detections: List[Dict] = field(default_factory=list)
    
    # 空间关系
    spatial_relations: List[Dict] = field(default_factory=list)
    
    # 风险评估（五元组输出）
    risk_level: int = 0
    risk_level_name: str = "低"
    violated_rules: List[str] = field(default_factory=list)
    rectification_suggestions: List[str] = field(default_factory=list)
    
    # CoT推理过程
    cot_reasoning: str = ""
    
    # 元数据
    confidence: float = 0.0
    model_name: str = ""
    api_provider: str = ""
    latency_ms: float = 0.0
    cost_estimate: float = 0.0  # 估算成本（元）
    timestamp: str = ""
    
    # 审核状态
    verified: bool = False
    verified_by: str = ""
    verified_at: str = ""
    is_correct: bool = True
    corrections: Dict = field(default_factory=dict)


class VLMAPIClient:
    """VLM API客户端（支持多厂商）"""
    
    def __init__(self, provider: str = "dashscope"):
        """
        初始化API客户端
        
        Args:
            provider: API提供商 (dashscope/openrouter/openai)
        """
        self.provider = provider
        self.api_key = self._get_api_key()
        
        if not self.api_key:
            raise ValueError(f"未设置{provider}的API密钥")
        
        logger.info(f"✓ 初始化API客户端: {provider}")
    
    def _get_api_key(self) -> Optional[str]:
        """获取API密钥"""
        env_vars = {
            "dashscope": ["DASHSCOPE_API_KEY", "DASHSCOPE_KEY"],
            "openrouter": ["OPENROUTER_API_KEY", "OPENROUTER_KEY"],
            "openai": ["OPENAI_API_KEY"],
        }
        
        for var in env_vars.get(self.provider, []):
            key = os.getenv(var)
            if key:
                return key
        return None
    
    def _encode_image(self, image_path: str) -> str:
        """将图片编码为base64"""
        with open(image_path, "rb") as f:
            return base64.b64encode(f.read()).decode("utf-8")
    
    def _build_prompt(self) -> str:
        """构建提示词"""
        return """你是一个施工安全专家。请分析这张施工现场图片，按以下步骤进行推理：

## 步骤1: 观察
识别图片中的：
- 人员数量、位置、姿态
- PPE佩戴情况（安全帽、安全带、反光背心）
- 危险源（临边、洞口、脚手架等）

## 步骤2: 空间关系分析  
分析人员与危险源的距离关系

## 步骤3: 规范匹配
根据JGJ 80-2016、JGJ 59-2011判断是否存在违规

## 步骤4: 风险评估
判定风险等级（0=低, 1=中, 2=高, 3=极高）

## 步骤5: 整改建议
给出具体的整改措施

请按以下JSON格式输出：
```json
{
    "detections": [
        {"category": "person", "bbox": [x, y, w, h], "attributes": {"helmet": true, "harness": false}}
    ],
    "spatial_relations": [
        {"subject_id": 1, "object_id": 2, "distance_meters": 0.8, "risk_trigger": true}
    ],
    "risk_level": 2,
    "risk_level_name": "高",
    "violated_rules": ["JGJ_80_2016_4.1.1"],
    "rectification_suggestions": ["立即设置防护栏杆"],
    "reasoning": "思考过程...",
    "confidence": 0.92
}
```
"""
    
    def call(self, image_path: str) -> Dict:
        """
        调用API进行标注
        
        Args:
            image_path: 图片路径
            
        Returns:
            API响应结果
        """
        start_time = time.time()
        
        if self.provider == "dashscope":
            result = self._call_dashscope(image_path)
        elif self.provider == "openrouter":
            result = self._call_openrouter(image_path)
        elif self.provider == "openai":
            result = self._call_openai(image_path)
        else:
            raise ValueError(f"不支持的API提供商: {self.provider}")
        
        latency = (time.time() - start_time) * 1000
        result["latency_ms"] = latency
        
        return result
    
    def _call_dashscope(self, image_path: str) -> Dict:
        """调用阿里云DashScope API"""
        try:
            import dashscope
            dashscope.api_key = self.api_key
            
            # 读取图片
            image_base64 = self._encode_image(image_path)
            
            # 构建消息
            messages = [
                {
                    "role": "user",
                    "content": [
                        {"image": f"data:image/jpeg;base64,{image_base64}"},
                        {"text": self._build_prompt()}
                    ]
                }
            ]
            
            # 调用API
            response = dashscope.MultiModalConversation.call(
                model="qwen-vl-plus",  # 或 qwen-vl-max
                messages=messages
            )
            
            if response.status_code == 200:
                content = response.output.choices[0].message.content
                # 提取JSON
                return self._extract_json(content)
            else:
                return {"error": f"API错误: {response.message}", "raw": str(response)}
                
        except Exception as e:
            return {"error": str(e)}
    
    def _call_openrouter(self, image_path: str) -> Dict:
        """调用OpenRouter API"""
        try:
            import requests
            
            image_base64 = self._encode_image(image_path)
            
            headers = {
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json"
            }
            
            payload = {
                "model": "qwen/qwen-2-vl-72b-instruct",  # 或其他视觉模型
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}},
                            {"type": "text", "text": self._build_prompt()}
                        ]
                    }
                ],
                "temperature": 0.3,
                "max_tokens": 2000
            }
            
            response = requests.post(
                "https://openrouter.ai/api/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=60
            )
            
            if response.status_code == 200:
                data = response.json()
                content = data["choices"][0]["message"]["content"]
                return self._extract_json(content)
            else:
                return {"error": f"API错误: {response.status_code}", "raw": response.text}
                
        except Exception as e:
            return {"error": str(e)}
    
    def _call_openai(self, image_path: str) -> Dict:
        """调用OpenAI API（GPT-4V）"""
        try:
            from openai import OpenAI
            
            client = OpenAI(api_key=self.api_key)
            
            image_base64 = self._encode_image(image_path)
            
            response = client.chat.completions.create(
                model="gpt-4o",  # 或 gpt-4-turbo
                messages=[
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": self._build_prompt()},
                            {
                                "type": "image_url",
                                "image_url": {"url": f"data:image/jpeg;base64,{image_base64}"}
                            }
                        ]
                    }
                ],
                temperature=0.3,
                max_tokens=2000
            )
            
            content = response.choices[0].message.content
            return self._extract_json(content)
            
        except Exception as e:
            return {"error": str(e)}
    
    def _extract_json(self, text: str) -> Dict:
        """从响应文本中提取JSON"""
        import re
        
        # 尝试提取代码块中的JSON
        json_match = re.search(r'```(?:json)?\s*([\s\S]*?)```', text)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        
        # 尝试提取任何JSON对象
        json_match = re.search(r'\{[\s\S]*\}', text)
        if json_match:
            try:
                return json.loads(json_match.group())
            except:
                pass
        
        # 返回原始文本
        return {"raw_text": text, "parse_error": True}


class AutoLabelingPipeline:
    """自动标注流程"""
    
    def __init__(
        self,
        api_provider: str = "dashscope",
        output_dir: str = "./data/auto_annotations",
    ):
        """
        初始化自动标注流程
        
        Args:
            api_provider: API提供商
            output_dir: 输出目录
        """
        self.api_client = VLMAPIClient(api_provider)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        self.results: List[AutoLabelResult] = []
        
        # API成本估算（元/千张）
        self.cost_per_1k = {
            "dashscope": 20,      # DashScope: ~0.02元/张
            "openrouter": 50,     # OpenRouter: ~0.05元/张
            "openai": 150,        # GPT-4V: ~0.15元/张
        }
    
    def label_single(self, image_path: str) -> AutoLabelResult:
        """
        标注单张图片
        
        Args:
            image_path: 图片路径
            
        Returns:
            AutoLabelResult
        """
        image_id = Path(image_path).stem
        
        logger.info(f"标注: {image_path}")
        
        # 调用API
        api_result = self.api_client.call(image_path)
        
        # 解析结果
        if "error" in api_result:
            logger.error(f"标注失败 {image_id}: {api_result['error']}")
            return AutoLabelResult(
                image_id=image_id,
                image_path=image_path,
                confidence=0.0,
                timestamp=datetime.now().isoformat(),
                api_provider=self.api_client.provider,
            )
        
        # 提取信息
        result = AutoLabelResult(
            image_id=image_id,
            image_path=image_path,
            detections=api_result.get("detections", []),
            spatial_relations=api_result.get("spatial_relations", []),
            risk_level=api_result.get("risk_level", 0),
            risk_level_name=api_result.get("risk_level_name", "低"),
            violated_rules=api_result.get("violated_rules", []),
            rectification_suggestions=api_result.get("rectification_suggestions", []),
            cot_reasoning=api_result.get("reasoning", ""),
            confidence=api_result.get("confidence", 0.5),
            model_name=api_result.get("model", "unknown"),
            api_provider=self.api_client.provider,
            latency_ms=api_result.get("latency_ms", 0),
            cost_estimate=self.cost_per_1k.get(self.api_client.provider, 50) / 1000,
            timestamp=datetime.now().isoformat(),
        )
        
        return result
    
    def label_batch(
        self,
        input_dir: str,
        limit: Optional[int] = None,
        conf_threshold: float = 0.0,
        max_workers: int = 4,
    ) -> List[AutoLabelResult]:
        """
        批量标注
        
        Args:
            input_dir: 输入图片目录
            limit: 最大处理数量
            conf_threshold: 置信度阈值（只保留高于阈值的）
            max_workers: 并发数
            
        Returns:
            标注结果列表
        """
        input_dir = Path(input_dir)
        
        # 获取图片列表
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
        image_paths = [
            p for p in input_dir.iterdir()
            if p.suffix.lower() in image_extensions
        ]
        
        if limit:
            image_paths = image_paths[:limit]
        
        logger.info(f"批量标注: {len(image_paths)}张图片")
        logger.info(f"置信度阈值: {conf_threshold}")
        logger.info(f"并发数: {max_workers}")
        
        # 批量处理
        results = []
        success_count = 0
        fail_count = 0
        high_conf_count = 0
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # 提交任务
            future_to_path = {
                executor.submit(self.label_single, str(path)): path
                for path in image_paths
            }
            
            # 收集结果
            for i, future in enumerate(as_completed(future_to_path)):
                path = future_to_path[future]
                try:
                    result = future.result()
                    results.append(result)
                    
                    if result.confidence > 0:
                        success_count += 1
                        if result.confidence >= conf_threshold:
                            high_conf_count += 1
                    else:
                        fail_count += 1
                    
                    # 每10张保存一次
                    if (i + 1) % 10 == 0:
                        self._save_intermediate(results)
                        logger.info(f"进度: {i+1}/{len(image_paths)}")
                        
                except Exception as e:
                    logger.error(f"处理失败 {path}: {e}")
                    fail_count += 1
        
        # 筛选高置信度结果
        if conf_threshold > 0:
            results = [r for r in results if r.confidence >= conf_threshold]
        
        # 保存最终结果
        self.results = results
        self._save_final(results)
        self._generate_report(results, len(image_paths))
        
        logger.info(f"\n✓ 批量标注完成")
        logger.info(f"  成功: {success_count}")
        logger.info(f"  失败: {fail_count}")
        logger.info(f"  高置信度(≥{conf_threshold}): {high_conf_count}")
        
        return results
    
    def _save_intermediate(self, results: List[AutoLabelResult]):
        """保存中间结果"""
        temp_file = self.output_dir / "_temp_results.json"
        with open(temp_file, 'w', encoding='utf-8') as f:
            json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
    
    def _save_final(self, results: List[AutoLabelResult]):
        """保存最终结果"""
        # 保存全部结果
        all_file = self.output_dir / "auto_labels_all.json"
        with open(all_file, 'w', encoding='utf-8') as f:
            json.dump([asdict(r) for r in results], f, ensure_ascii=False, indent=2)
        
        # 分离需要审核的（中等置信度）
        need_review = [r for r in results if 0.6 <= r.confidence < 0.85]
        review_file = self.output_dir / "auto_labels_need_review.json"
        with open(review_file, 'w', encoding='utf-8') as f:
            json.dump([asdict(r) for r in need_review], f, ensure_ascii=False, indent=2)
        
        # 自动通过的（高置信度）
        auto_pass = [r for r in results if r.confidence >= 0.85]
        pass_file = self.output_dir / "auto_labels_auto_pass.json"
        with open(pass_file, 'w', encoding='utf-8') as f:
            json.dump([asdict(r) for r in auto_pass], f, ensure_ascii=False, indent=2)
        
        logger.info(f"\n结果已保存到: {self.output_dir}")
        logger.info(f"  全部结果: {len(results)}张")
        logger.info(f"  自动通过: {len(auto_pass)}张")
        logger.info(f"  需要审核: {len(need_review)}张")
    
    def _generate_report(self, results: List[AutoLabelResult], total: int):
        """生成标注报告"""
        if not results:
            return
        
        # 统计
        success_count = sum(1 for r in results if r.confidence > 0)
        avg_confidence = sum(r.confidence for r in results) / len(results)
        avg_latency = sum(r.latency_ms for r in results) / len(results)
        total_cost = sum(r.cost_estimate for r in results)
        
        # 风险分布
        risk_dist = {}
        for r in results:
            level = r.risk_level
            risk_dist[level] = risk_dist.get(level, 0) + 1
        
        report = {
            "generated_at": datetime.now().isoformat(),
            "total_images": total,
            "success_count": success_count,
            "fail_count": total - success_count,
            "avg_confidence": round(avg_confidence, 3),
            "avg_latency_ms": round(avg_latency, 1),
            "total_cost_rmb": round(total_cost, 2),
            "api_provider": self.api_client.provider,
            "risk_distribution": risk_dist,
        }
        
        report_file = self.output_dir / "auto_label_report.json"
        with open(report_file, 'w', encoding='utf-8') as f:
            json.dump(report, f, ensure_ascii=False, indent=2)
        
        logger.info("\n" + "="*60)
        logger.info("标注报告")
        logger.info("="*60)
        logger.info(f"总计: {total}张")
        logger.info(f"成功: {success_count}张")
        logger.info(f"平均置信度: {avg_confidence:.3f}")
        logger.info(f"平均延迟: {avg_latency:.0f}ms")
        logger.info(f"总成本: ¥{total_cost:.2f}")
        logger.info("="*60)
    
    def launch_review_interface(self, review_dir: Optional[str] = None):
        """
        启动审核界面（命令行版本）
        
        Args:
            review_dir: 审核数据目录，默认为output_dir
        """
        if review_dir is None:
            review_dir = self.output_dir
        
        review_dir = Path(review_dir)
        review_file = review_dir / "auto_labels_need_review.json"
        
        if not review_file.exists():
            logger.error(f"未找到审核文件: {review_file}")
            logger.info("请先运行自动标注: --label")
            return
        
        # 加载需要审核的数据
        with open(review_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        results = [AutoLabelResult(**d) for d in data]
        
        logger.info(f"\n启动审核界面，共{len(results)}张图片待审核")
        logger.info("提示: 输入 y=正确, n=需要修正, s=跳过, q=退出\n")
        
        verified_results = []
        
        for i, result in enumerate(results):
            print(f"\n[{i+1}/{len(results)}] 图片: {result.image_id}")
            print(f"置信度: {result.confidence:.3f}")
            print(f"风险等级: {result.risk_level_name}")
            print(f"\nCoT推理:\n{result.cot_reasoning[:500]}...")
            print(f"\n违规条款: {result.violated_rules}")
            print(f"整改建议: {result.rectification_suggestions}")
            
            while True:
                choice = input("\n审核结果 [y/n/s/q]: ").strip().lower()
                
                if choice == 'y':
                    result.verified = True
                    result.is_correct = True
                    result.verified_by = "human_reviewer"
                    result.verified_at = datetime.now().isoformat()
                    verified_results.append(result)
                    print("✓ 标记为正确")
                    break
                    
                elif choice == 'n':
                    result.verified = True
                    result.is_correct = False
                    result.verified_by = "human_reviewer"
                    result.verified_at = datetime.now().isoformat()
                    
                    # 简单修正
                    new_risk = input("修正风险等级 [0/1/2/3] (回车跳过): ").strip()
                    if new_risk in ['0', '1', '2', '3']:
                        result.corrections["risk_level"] = int(new_risk)
                    
                    verified_results.append(result)
                    print("✓ 已记录修正")
                    break
                    
                elif choice == 's':
                    print("- 跳过")
                    break
                    
                elif choice == 'q':
                    print("退出审核")
                    # 保存已审核的结果
                    self._save_verified(verified_results, review_dir)
                    return
                    
                else:
                    print("无效输入，请输入 y/n/s/q")
        
        # 保存所有审核结果
        self._save_verified(verified_results, review_dir)
        logger.info(f"\n✓ 审核完成，已保存{len(verified_results)}条结果")
    
    def _save_verified(self, results: List[AutoLabelResult], review_dir: Path):
        """保存审核结果"""
        verified_file = review_dir / "auto_labels_verified.json"
        
        # 读取已有的审核结果
        existing = []
        if verified_file.exists():
            with open(verified_file, 'r', encoding='utf-8') as f:
                existing = [AutoLabelResult(**d) for d in json.load(f)]
        
        # 合并
        all_results = existing + results
        
        with open(verified_file, 'w', encoding='utf-8') as f:
            json.dump([asdict(r) for r in all_results], f, ensure_ascii=False, indent=2)
        
        logger.info(f"✓ 审核结果已保存: {verified_file}")
    
    def convert_to_training_format(
        self,
        verified_dir: Optional[str] = None,
        output_file: str = "./data/processed/distillation_train.json",
    ):
        """
        转换为蒸馏训练格式
        
        Args:
            verified_dir: 审核数据目录
            output_file: 输出文件路径
        """
        if verified_dir is None:
            verified_dir = self.output_dir
        
        verified_dir = Path(verified_dir)
        
        # 加载所有可用的标注数据
        all_results = []
        
        # 高置信度自动通过的
        auto_pass_file = verified_dir / "auto_labels_auto_pass.json"
        if auto_pass_file.exists():
            with open(auto_pass_file, 'r', encoding='utf-8') as f:
                all_results.extend([AutoLabelResult(**d) for d in json.load(f)])
        
        # 人工审核确认的
        verified_file = verified_dir / "auto_labels_verified.json"
        if verified_file.exists():
            with open(verified_file, 'r', encoding='utf-8') as f:
                verified = [AutoLabelResult(**d) for d in json.load(f)]
                # 只取审核正确的
                all_results.extend([r for r in verified if r.is_correct])
        
        if not all_results:
            logger.error("未找到可用的标注数据")
            return
        
        logger.info(f"转换训练格式: {len(all_results)}条数据")
        
        # 转换为训练格式
        training_data = []
        for result in all_results:
            # 软标签（教师输出）
            soft_label = {
                "risk_level_probs": self._risk_to_probs(result.risk_level, result.confidence),
                "cot_reasoning": result.cot_reasoning,
            }
            
            # 硬标签（人工修正后的或高置信度）
            hard_label = {
                "risk_level": result.corrections.get("risk_level", result.risk_level),
                "risk_level_name": result.risk_level_name,
                "violated_rules": result.violated_rules,
                "rectification_suggestions": result.rectification_suggestions,
            }
            
            training_data.append({
                "image_id": result.image_id,
                "image_path": result.image_path,
                "input_prompt": self._build_training_prompt(),
                "soft_labels": soft_label,
                "hard_labels": hard_label,
                "confidence": result.confidence,
                "verified": result.verified,
            })
        
        # 保存
        output_file = Path(output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(training_data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"✓ 训练数据已保存: {output_file}")
        
        # 统计
        verified_count = sum(1 for d in training_data if d["verified"])
        logger.info(f"  总计: {len(training_data)}条")
        logger.info(f"  人工审核: {verified_count}条")
        logger.info(f"  自动通过: {len(training_data) - verified_count}条")
    
    def _risk_to_probs(self, risk_level: int, confidence: float) -> List[float]:
        """将风险等级转换为概率分布"""
        probs = [0.0, 0.0, 0.0, 0.0]
        
        # 主要概率
        probs[risk_level] = confidence
        
        # 剩余概率均匀分配
        remaining = (1 - confidence) / 3
        for i in range(4):
            if i != risk_level:
                probs[i] = remaining
        
        return probs
    
    def _build_training_prompt(self) -> str:
        """构建训练提示词"""
        return "分析施工现场图片，进行安全风险评估："


def main():
    """命令行入口"""
    parser = argparse.ArgumentParser(
        description="自动标注系统 - API方式",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # Step 1: 批量标注
  python auto_labeling.py --label \\
      --input_dir data/raw/unlabeled \\
      --limit 1000 \\
      --conf_threshold 0.85
  
  # Step 2: 人工审核
  python auto_labeling.py --verify
  
  # Step 3: 转换为训练格式
  python auto_labeling.py --convert
        """
    )
    
    parser.add_argument("--label", action="store_true", help="运行自动标注")
    parser.add_argument("--verify", action="store_true", help="启动审核界面")
    parser.add_argument("--convert", action="store_true", help="转换为训练格式")
    
    parser.add_argument("--input_dir", default="./data/raw/unlabeled", help="输入图片目录")
    parser.add_argument("--output_dir", default="./data/auto_annotations", help="输出目录")
    parser.add_argument("--provider", default="dashscope", choices=["dashscope", "openrouter", "openai"],
                       help="API提供商")
    parser.add_argument("--limit", type=int, help="最大处理数量")
    parser.add_argument("--conf_threshold", type=float, default=0.0, help="置信度阈值")
    parser.add_argument("--workers", type=int, default=4, help="并发数")
    
    args = parser.parse_args()
    
    # 创建pipeline
    pipeline = AutoLabelingPipeline(
        api_provider=args.provider,
        output_dir=args.output_dir,
    )
    
    if args.label:
        # 批量标注
        pipeline.label_batch(
            input_dir=args.input_dir,
            limit=args.limit,
            conf_threshold=args.conf_threshold,
            max_workers=args.workers,
        )
    
    elif args.verify:
        # 审核界面
        pipeline.launch_review_interface(args.output_dir)
    
    elif args.convert:
        # 转换格式
        pipeline.convert_to_training_format(args.output_dir)
    
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
