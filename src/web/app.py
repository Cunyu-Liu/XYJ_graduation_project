#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Streamlit web interface for Construction Safety VLM.

This module provides an interactive web interface for:
- Image upload and hazard detection
- Real-time webcam monitoring
- Safety report visualization
- ROI calculation for AI vs manual inspection
"""

import io
import logging
from pathlib import Path
from typing import Optional, Dict, Any, List
from datetime import datetime

import streamlit as st

try:
    import requests
    REQUESTS_AVAILABLE = True
except ImportError:
    REQUESTS_AVAILABLE = False

try:
    from PIL import Image
    PIL_AVAILABLE = True
except ImportError:
    PIL_AVAILABLE = False

# Setup logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Construction Safety VLM",
    page_icon="🏗️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Risk level colors
RISK_COLORS = {
    0: "#28a745",  # Green - None
    1: "#17a2b8",  # Cyan - Low
    2: "#ffc107",  # Yellow - Medium
    3: "#fd7e14",  # Orange - High
    4: "#dc3545",  # Red - Critical
}

RISK_NAMES = {
    0: "安全 (None)",
    1: "低风险 (Low)",
    2: "中风险 (Medium)",
    3: "高风险 (High)",
    4: "极高风险 (Critical)",
}


# =============================================================================
# Session State Management
# =============================================================================

def init_session_state():
    """Initialize Streamlit session state."""
    if "api_url" not in st.session_state:
        st.session_state.api_url = "http://localhost:8000"
    if "connected" not in st.session_state:
        st.session_state.connected = False
    if "detection_history" not in st.session_state:
        st.session_state.detection_history = []


# =============================================================================
# Sidebar
# =============================================================================

def render_sidebar():
    """Render the sidebar with navigation and settings."""
    with st.sidebar:
        st.title("🏗️ 施工安全 VLM")
        st.markdown("---")
        
        # Navigation
        page = st.radio(
            "导航",
            ["图像检测", "实时监测", "成本效益分析", "关于"],
            index=0,
        )
        
        st.markdown("---")
        
        # API Settings
        st.subheader("API 设置")
        api_url = st.text_input(
            "API 地址",
            value=st.session_state.api_url,
            help="后端 API 服务器地址",
        )
        st.session_state.api_url = api_url
        
        # Test connection
        if st.button("测试连接"):
            test_api_connection()
        
        if st.session_state.connected:
            st.success("✓ 已连接")
        else:
            st.error("✗ 未连接")
        
        st.markdown("---")
        
        # About
        st.markdown("**版本:** 1.0.0")
        st.markdown("**作者:** Academic Research Team")
    
    return page


def test_api_connection():
    """Test connection to API server."""
    if not REQUESTS_AVAILABLE:
        st.error("requests 库未安装")
        return
    
    try:
        response = requests.get(f"{st.session_state.api_url}/health", timeout=5)
        if response.status_code == 200:
            st.session_state.connected = True
            st.success("API 连接成功！")
        else:
            st.session_state.connected = False
            st.error(f"API 返回错误: {response.status_code}")
    except Exception as e:
        st.session_state.connected = False
        st.error(f"连接失败: {e}")


# =============================================================================
# Image Detection Page
# =============================================================================

def render_image_detection():
    """Render the image detection page."""
    st.title("🔍 施工场景安全检测")
    st.markdown("上传施工现场图像，AI 将自动识别安全隐患并生成风险评估报告。")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📤 上传图像")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "选择图像文件",
            type=["jpg", "jpeg", "png"],
            help="支持 JPG 和 PNG 格式",
        )
        
        # Example images
        st.markdown("**示例图像：**")
        example_cols = st.columns(3)
        example_images = ["示例1", "示例2", "示例3"]
        for i, col in enumerate(example_cols):
            with col:
                if st.button(example_images[i], key=f"example_{i}"):
                    st.info("示例图像功能待实现")
        
        # Display uploaded image
        if uploaded_file and PIL_AVAILABLE:
            image = Image.open(uploaded_file)
            st.image(image, caption="上传的图像", use_container_width=True)
        
        # Detect button
        detect_button = st.button(
            "🔍 开始检测",
            type="primary",
            disabled=not uploaded_file,
            use_container_width=True,
        )
    
    with col2:
        st.subheader("📊 检测结果")
        
        if detect_button and uploaded_file:
            with st.spinner("正在分析图像..."):
                result = detect_image(uploaded_file)
                
                if result:
                    display_detection_result(result)
                    # Save to history
                    st.session_state.detection_history.append({
                        "timestamp": datetime.now().isoformat(),
                        "result": result,
                    })
                else:
                    st.error("检测失败，请检查 API 连接")
        else:
            st.info("上传图像后点击开始检测按钮")


def detect_image(uploaded_file) -> Optional[Dict[str, Any]]:
    """Send image to API for detection."""
    if not REQUESTS_AVAILABLE:
        st.error("requests 库未安装")
        return None
    
    try:
        files = {"file": (uploaded_file.name, uploaded_file.getvalue(), uploaded_file.type)}
        response = requests.post(
            f"{st.session_state.api_url}/api/v1/detect",
            files=files,
            timeout=30,
        )
        
        if response.status_code == 200:
            return response.json()
        else:
            st.error(f"API 错误: {response.status_code} - {response.text}")
            return None
            
    except Exception as e:
        logger.error(f"Detection request failed: {e}")
        st.error(f"请求失败: {e}")
        return None


def display_detection_result(result: Dict[str, Any]):
    """Display detection result with visualization."""
    risk_level = result.get("risk_level", 0)
    risk_color = RISK_COLORS.get(risk_level, "#6c757d")
    risk_name = RISK_NAMES.get(risk_level, "未知")
    
    # Risk level indicator
    st.markdown(
        f"""
        <div style="
            background-color: {risk_color};
            color: white;
            padding: 15px;
            border-radius: 10px;
            text-align: center;
            margin-bottom: 20px;
        ">
            <h2 style="margin: 0;">{risk_name}</h2>
            <p style="margin: 5px 0 0 0;">风险评分: {result.get('confidence', 0):.2f}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )
    
    # Evidence locations
    st.markdown("**📍 证据位置：**")
    evidence = result.get("evidence_location", [])
    for i, item in enumerate(evidence):
        with st.expander(f"{item.get('type', 'Unknown')} #{i+1} (置信度: {item.get('confidence', 0):.2f})"):
            st.json(item)
    
    # Triggered rules
    st.markdown("**⚠️ 触发规则：**")
    rules = result.get("rule_chain", [])
    for rule in rules:
        st.markdown(f"- `{rule}`")
    
    # Rectification suggestion
    st.markdown("**🔧 整改建议：**")
    st.info(result.get("rectification_suggestion", "暂无建议"))
    
    # Regulation references
    st.markdown("**📖 条文引用：**")
    refs = result.get("clause_references", [])
    for ref in refs:
        with st.expander(f"{ref.get('regulation_id')} (置信度: {ref.get('confidence', 0):.2f})"):
            st.write(ref.get("text", ""))
            st.caption(f"来源: {ref.get('source', '')}")
            if ref.get("reference_uncertain"):
                st.warning("⚠️ 引用置信度较低，请人工核实")


# =============================================================================
# Real-time Monitoring Page
# =============================================================================

def render_realtime_monitoring():
    """Render the real-time monitoring page."""
    st.title("📹 实时安全监测")
    st.markdown("连接摄像头进行实时安全监测（实验性功能）")
    
    # Camera input (Streamlit native)
    camera_image = st.camera_input("拍摄照片")
    
    if camera_image:
        st.image(camera_image, caption="拍摄的图像")
        
        if st.button("分析此图像"):
            with st.spinner("分析中..."):
                result = detect_image(camera_image)
                if result:
                    display_detection_result(result)


# =============================================================================
# ROI Analysis Page
# =============================================================================

def render_roi_analysis():
    """Render the ROI calculation page."""
    st.title("💰 成本效益分析")
    st.markdown("计算 AI 替代人工巡检的投资回报率（ROI）")
    
    st.info("""
    此分析工具帮助您评估采用 AI 安全巡检系统的经济效益。
    基于工程造价专业方法，综合考虑设备投入、人力成本、风险降低收益等因素。
    """)
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("📊 输入参数")
        
        # Project parameters
        st.markdown("**项目参数**")
        project_duration = st.number_input(
            "项目工期 (月)",
            min_value=1,
            max_value=60,
            value=12,
        )
        site_area = st.number_input(
            "施工面积 (平方米)",
            min_value=100,
            value=50000,
        )
        
        # Cost parameters
        st.markdown("**成本参数**")
        col_a, col_b = st.columns(2)
        with col_a:
            manual_inspector_cost = st.number_input(
                "人工巡检员月薪 (元)",
                min_value=3000,
                value=6000,
            )
            num_inspectors = st.number_input(
                "所需巡检员数量",
                min_value=1,
                value=3,
            )
        with col_b:
            ai_system_cost = st.number_input(
                "AI 系统一次性投入 (元)",
                min_value=10000,
                value=50000,
            )
            ai_maintenance_monthly = st.number_input(
                "AI 系统月维护费 (元)",
                min_value=1000,
                value=3000,
            )
        
        # Risk parameters
        st.markdown("**风险参数**")
        accident_probability_manual = st.slider(
            "人工巡检事故概率 (%/年)",
            min_value=0.0,
            max_value=10.0,
            value=2.0,
        ) / 100
        accident_probability_ai = st.slider(
            "AI 辅助巡检事故概率 (%/年)",
            min_value=0.0,
            max_value=5.0,
            value=0.5,
        ) / 100
        average_accident_cost = st.number_input(
            "平均事故损失 (元)",
            min_value=10000,
            value=500000,
        )
    
    with col2:
        st.subheader("📈 分析结果")
        
        # Calculate costs
        total_manual_cost = (
            manual_inspector_cost * num_inspectors * project_duration
        )
        total_ai_cost = (
            ai_system_cost +
            ai_maintenance_monthly * project_duration
        )
        
        # Calculate risk costs
        expected_accidents_manual = accident_probability_manual * (project_duration / 12)
        expected_accidents_ai = accident_probability_ai * (project_duration / 12)
        
        risk_cost_manual = expected_accidents_manual * average_accident_cost
        risk_cost_ai = expected_accidents_ai * average_accident_cost
        
        # Total costs
        total_cost_manual = total_manual_cost + risk_cost_manual
        total_cost_ai = total_ai_cost + risk_cost_ai
        
        # Savings
        total_savings = total_cost_manual - total_cost_ai
        roi = (total_savings / total_ai_cost * 100) if total_ai_cost > 0 else 0
        payback_months = (
            ai_system_cost / (total_savings / project_duration)
            if total_savings > 0 else float('inf')
        )
        
        # Display results
        st.markdown("**成本对比**")
        
        result_cols = st.columns(2)
        with result_cols[0]:
            st.metric(
                "人工巡检总成本",
                f"¥{total_cost_manual:,.0f}",
            )
        with result_cols[1]:
            st.metric(
                "AI 巡检总成本",
                f"¥{total_cost_ai:,.0f}",
                delta=f"-¥{total_savings:,.0f}",
            )
        
        st.markdown("**投资回报**")
        
        metric_cols = st.columns(3)
        with metric_cols[0]:
            st.metric(
                "ROI",
                f"{roi:.1f}%",
            )
        with metric_cols[1]:
            st.metric(
                "投资回收期",
                f"{payback_months:.1f} 月",
            )
        with metric_cols[2]:
            st.metric(
                "月节约成本",
                f"¥{total_savings / project_duration:,.0f}",
            )
        
        # Visualization
        st.markdown("**成本构成**")
        
        import pandas as pd
        
        cost_data = pd.DataFrame({
            "成本类型": ["人力成本", "风险成本", "系统投入", "维护费用"],
            "人工巡检": [
                total_manual_cost,
                risk_cost_manual,
                0,
                0,
            ],
            "AI 巡检": [
                0,
                risk_cost_ai,
                ai_system_cost,
                ai_maintenance_monthly * project_duration,
            ],
        })
        
        st.bar_chart(
            cost_data.set_index("成本类型"),
            use_container_width=True,
        )
        
        # Recommendation
        st.markdown("**💡 建议**")
        if roi > 50:
            st.success(f"强烈推荐采用 AI 巡检系统！预计 ROI 为 {roi:.1f}%，投资回收期仅 {payback_months:.1f} 个月。")
        elif roi > 0:
            st.info(f"建议采用 AI 巡检系统。预计 ROI 为 {roi:.1f}%，可在 {payback_months:.1f} 个月内收回投资。")
        else:
            st.warning("当前参数下，AI 巡检系统的经济效益不明显。建议考虑更大规模的项目或降低系统成本。")


# =============================================================================
# About Page
# =============================================================================

def render_about():
    """Render the about page."""
    st.title("ℹ️ 关于")
    
    st.markdown("""
    ## 施工安全视觉-语言模型 (Construction Safety VLM)
    
    ### 项目简介
    
    本项目是重庆交通大学本科毕业设计研究成果，旨在利用深度学习技术提升施工现场安全管理水平。
    
    ### 技术特点
    
    - **时空图神经网络**: 建模施工人员与环境的复杂交互关系
    - **RAG 规范检索**: 基于向量化检索的安全规范引用
    - **知识蒸馏**: 大模型到边缘设备的轻量化部署
    - **可解释 AI**: 提供明确的风险判定依据和规范引用
    
    ### 技术栈
    
    - PyTorch / PyTorch Geometric
    - Transformers (Hugging Face)
    - FastAPI / Streamlit
    - Faiss (向量检索)
    
    ### 参考文献
    
    1. Guo et al., "Deep Learning for Construction Safety", 2024
    2. JGJ 80-2016: 建筑施工高处作业安全技术规范
    3. JGJ 59-2011: 建筑施工安全检查标准
    
    ### 联系方式
    
    - 作者: Academic Research Team
    - 学校: 重庆交通大学
    - 邮箱: research@example.edu
    
    ### 版本信息
    
    - 当前版本: 1.0.0
    - 最后更新: 2026-03-10
    """)


# =============================================================================
# Main
# =============================================================================

def main():
    """Main entry point for the Streamlit app."""
    init_session_state()
    page = render_sidebar()
    
    if page == "图像检测":
        render_image_detection()
    elif page == "实时监测":
        render_realtime_monitoring()
    elif page == "成本效益分析":
        render_roi_analysis()
    elif page == "关于":
        render_about()


if __name__ == "__main__":
    main()
