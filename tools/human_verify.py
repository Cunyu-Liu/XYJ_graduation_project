#!/usr/bin/env python3
"""
人工审核工具 - Gradio界面

功能：
1. 左侧显示图片+AI标注可视化
2. 右侧可编辑五元组
3. 支持批量审核和导出

使用：
    python tools/human_verify.py \
        --input_dir data/annotations/auto_labeled \
        --output_dir data/annotations/verified
"""

import os
import sys
import json
import argparse
from pathlib import Path
from typing import List, Dict, Optional
from dataclasses import dataclass, asdict
from datetime import datetime

# 尝试导入Gradio
try:
    import gradio as gr
    GRADIO_AVAILABLE = True
except ImportError:
    GRADIO_AVAILABLE = False
    print("警告: 未安装gradio，请运行: pip install gradio")

try:
    from PIL import Image, ImageDraw, ImageFont
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False


@dataclass
class VerificationResult:
    """审核结果"""
    image_id: str
    original_label: Dict
    verifier_id: str
    verified_at: str
    
    # 审核结论
    is_correct: bool = True
    corrections: Dict = None
    review_comment: str = ""
    
    def __post_init__(self):
        if self.corrections is None:
            self.corrections = {}


class HumanVerificationInterface:
    """人工审核界面"""
    
    def __init__(self, input_dir: str, output_dir: str):
        self.input_dir = Path(input_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # 加载待审核数据
        self.pending_items = self._load_pending_items()
        self.current_index = 0
        self.verification_results = []
        
        print(f"✅ 加载待审核数据: {len(self.pending_items)}条")
    
    def _load_pending_items(self) -> List[Dict]:
        """加载待审核数据"""
        items = []
        
        # 优先加载需要审核的文件
        review_file = self.input_dir / "auto_labels_review.json"
        if review_file.exists():
            with open(review_file, 'r', encoding='utf-8') as f:
                items = json.load(f)
        else:
            # 否则加载全部
            all_file = self.input_dir / "auto_labels_all.json"
            if all_file.exists():
                with open(all_file, 'r', encoding='utf-8') as f:
                    items = json.load(f)
        
        return items
    
    def _visualize_detection(self, image_path: str, detections: List[Dict], 
                            relations: List[Dict]) -> Image.Image:
        """可视化检测结果"""
        if not PIL_AVAILABLE:
            return None
        
        try:
            img = Image.open(image_path).convert("RGB")
            draw = ImageDraw.Draw(img)
            
            # 获取图片尺寸
            w, h = img.size
            
            # 颜色定义
            colors = {
                "person": (0, 255, 0),      # 绿色
                "edge": (255, 0, 0),        # 红色
                "opening": (255, 128, 0),   # 橙色
                "scaffold": (128, 0, 255),  # 紫色
            }
            
            # 绘制检测框
            for det in detections:
                det_type = det.get("type", "unknown")
                bbox = det.get("bbox", [0, 0, 0, 0])
                color = colors.get(det_type, (128, 128, 128))
                
                # 绘制矩形框
                x, y, bw, bh = bbox
                draw.rectangle([x, y, x+bw, y+bh], outline=color, width=3)
                
                # 绘制标签
                label = f"{det_type}"
                if "attributes" in det and "ppe" in det["attributes"]:
                    ppe = det["attributes"]["ppe"]
                    missing = [k for k, v in ppe.items() if not v]
                    if missing:
                        label += f" (缺:{','.join(missing)})"
                
                draw.text((x, y-15), label, fill=color)
            
            # 绘制空间关系线
            for rel in relations:
                if rel.get("risk_trigger", False):
                    # 找到subject和object的bbox
                    subj_id = rel.get("subject", "")
                    obj_id = rel.get("object", "")
                    
                    subj_bbox = None
                    obj_bbox = None
                    
                    for det in detections:
                        if det.get("id") == subj_id:
                            subj_bbox = det.get("bbox")
                        if det.get("id") == obj_id:
                            obj_bbox = det.get("bbox")
                    
                    if subj_bbox and obj_bbox:
                        # 计算中心点
                        sx = subj_bbox[0] + subj_bbox[2] / 2
                        sy = subj_bbox[1] + subj_bbox[3] / 2
                        ox = obj_bbox[0] + obj_bbox[2] / 2
                        oy = obj_bbox[1] + obj_bbox[3] / 2
                        
                        # 绘制虚线（风险触发）
                        draw.line([(sx, sy), (ox, oy)], fill=(255, 0, 0), width=2)
                        
                        # 标注距离
                        dist = rel.get("distance_meters", 0)
                        mid_x, mid_y = (sx + ox) / 2, (sy + oy) / 2
                        draw.text((mid_x, mid_y), f"{dist}m", fill=(255, 0, 0))
            
            return img
            
        except Exception as e:
            print(f"可视化失败: {e}")
            return None
    
    def _get_current_item(self) -> Optional[Dict]:
        """获取当前审核项"""
        if self.current_index < len(self.pending_items):
            return self.pending_items[self.current_index]
        return None
    
    def _next_item(self):
        """下一个"""
        self.current_index = min(self.current_index + 1, len(self.pending_items))
        return self._get_current_state()
    
    def _prev_item(self):
        """上一个"""
        self.current_index = max(self.current_index - 1, 0)
        return self._get_current_state()
    
    def _save_verification(self, is_correct: bool, risk_level: int, 
                          comment: str, corrected_rules: str):
        """保存审核结果"""
        item = self._get_current_item()
        if not item:
            return "没有更多数据"
        
        corrections = {}
        if not is_correct:
            corrections["risk_level"] = risk_level
            if corrected_rules:
                corrections["violated_rules"] = [r.strip() for r in corrected_rules.split(",")]
        
        result = VerificationResult(
            image_id=item.get("image_id"),
            original_label=item,
            verifier_id=os.getenv("USER", "anonymous"),
            verified_at=datetime.now().isoformat(),
            is_correct=is_correct,
            corrections=corrections,
            review_comment=comment,
        )
        
        self.verification_results.append(asdict(result))
        
        # 保存进度
        self._save_progress()
        
        # 自动下一个
        return self._next_item()
    
    def _save_progress(self):
        """保存审核进度"""
        progress_file = self.output_dir / "verification_progress.json"
        with open(progress_file, 'w', encoding='utf-8') as f:
            json.dump(self.verification_results, f, ensure_ascii=False, indent=2)
    
    def _get_current_state(self):
        """获取当前状态用于Gradio更新"""
        item = self._get_current_item()
        if not item:
            return None, "审核完成！", "", "", "", "", "", "", ""
        
        # 加载图片
        image_path = item.get("image_path", "")
        if not Path(image_path).exists():
            # 尝试相对路径
            image_path = self.input_dir / item.get("image_id", "") + ".jpg"
        
        # 可视化
        detections = item.get("detections", [])
        relations = item.get("spatial_relations", [])
        vis_image = self._visualize_detection(str(image_path), detections, relations)
        
        # 统计信息
        progress = f"[{self.current_index + 1}/{len(self.pending_items)}] {item.get('image_id', '')}"
        
        # CoT推理
        cot = item.get("cot_reasoning", "")[:500] + "..."
        
        # 风险信息
        risk_level = item.get("risk_level", 0)
        confidence = item.get("confidence", 0)
        
        # 规范引用
        regulations = item.get("regulations", [])
        reg_text = "\n".join([f"- {r.get('standard')}-{r.get('clause')}: {r.get('content', '')[:50]}..." 
                              for r in regulations])
        
        # 整改建议
        suggestions = item.get("rectification_suggestions", [])
        sug_text = "\n".join([f"- {s}" for s in suggestions])
        
        return (
            vis_image or image_path,  # 如果可视化失败，返回原图路径
            progress,
            cot,
            str(risk_level),
            f"{confidence:.2f}",
            reg_text,
            sug_text,
            "",
            ""
        )
    
    def create_interface(self):
        """创建Gradio界面"""
        if not GRADIO_AVAILABLE:
            print("错误: 未安装gradio")
            return
        
        with gr.Blocks(title="施工安全标注审核工具") as demo:
            gr.Markdown("# 🔍 施工安全AI标注审核系统")
            gr.Markdown("审核AI生成的安全检测标注，确保数据质量")
            
            with gr.Row():
                # 左侧：图片和可视化
                with gr.Column(scale=1):
                    gr.Markdown("### 图片与AI标注")
                    image_display = gr.Image(label="检测结果可视化")
                    progress_text = gr.Textbox(label="进度", interactive=False)
                    
                    with gr.Row():
                        prev_btn = gr.Button("⬅️ 上一个")
                        next_btn = gr.Button("➡️ 下一个")
                
                # 右侧：五元组编辑
                with gr.Column(scale=1):
                    gr.Markdown("### AI推理过程")
                    cot_display = gr.Textbox(
                        label="思维链 (CoT)", 
                        lines=8,
                        interactive=False
                    )
                    
                    gr.Markdown("### 五元组输出")
                    
                    with gr.Row():
                        risk_display = gr.Textbox(label="风险等级", interactive=False)
                        conf_display = gr.Textbox(label="置信度", interactive=False)
                    
                    reg_display = gr.Textbox(
                        label="规范引用", 
                        lines=3,
                        interactive=False
                    )
                    sug_display = gr.Textbox(
                        label="整改建议", 
                        lines=3,
                        interactive=False
                    )
            
            with gr.Row():
                # 审核操作区
                with gr.Column():
                    gr.Markdown("### 审核操作")
                    
                    is_correct = gr.Radio(
                        choices=[("✅ 正确", True), ("❌ 需要修正", False)],
                        value=True,
                        label="审核结论"
                    )
                    
                    corrected_risk = gr.Dropdown(
                        choices=[("")],
                        value="",
                        label="修正风险等级（如需要）"
                    )
                    
                    corrected_rules = gr.Textbox(
                        label="修正规范引用（逗号分隔）",
                        placeholder="如: JGJ80-2016-4.1.1, JGJ59-2011-3.1.3"
                    )
                    
                    comment = gr.Textbox(
                        label="审核意见",
                        lines=2,
                        placeholder="记录修改原因或其他备注..."
                    )
                    
                    save_btn = gr.Button("💾 保存并下一个", variant="primary")
                    status = gr.Textbox(label="状态", interactive=False)
            
            # 事件绑定
            prev_btn.click(self._prev_item, outputs=[
                image_display, progress_text, cot_display,
                risk_display, conf_display, reg_display, sug_display,
                corrected_risk, corrected_rules
            ])
            
            next_btn.click(self._next_item, outputs=[
                image_display, progress_text, cot_display,
                risk_display, conf_display, reg_display, sug_display,
                corrected_risk, corrected_rules
            ])
            
            save_btn.click(
                self._save_verification,
                inputs=[is_correct, corrected_risk, comment, corrected_rules],
                outputs=[image_display, progress_text, cot_display,
                        risk_display, conf_display, reg_display, sug_display,
                        corrected_risk, corrected_rules]
            )
            
            # 初始化
            demo.load(self._get_current_state, outputs=[
                image_display, progress_text, cot_display,
                risk_display, conf_display, reg_display, sug_display,
                corrected_risk, corrected_rules
            ])
        
        return demo
    
    def launch(self, share: bool = False, port: int = 7860):
        """启动界面"""
        if not GRADIO_AVAILABLE:
            print("请先安装gradio: pip install gradio")
            return
        
        demo = self.create_interface()
        demo.launch(share=share, server_port=port)


def main():
    parser = argparse.ArgumentParser(description="人工审核工具")
    parser.add_argument("--input_dir", required=True, help="输入目录（AI标注结果）")
    parser.add_argument("--output_dir", required=True, help="输出目录（审核结果）")
    parser.add_argument("--port", type=int, default=7860, help="端口")
    parser.add_argument("--share", action="store_true", help="创建公共链接")
    
    args = parser.parse_args()
    
    interface = HumanVerificationInterface(args.input_dir, args.output_dir)
    interface.launch(share=args.share, port=args.port)


if __name__ == "__main__":
    main()
