#!/usr/bin/env python3
"""
施工安全规范文档解析器
从Markdown格式的规范文档中提取结构化数据
"""

import re
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class RegulationClause:
    """规范条款"""
    id: str                    # 唯一ID，如 "JGJ80-2016-4.1.1"
    standard: str              # 规范名称，如 "JGJ 80-2016"
    chapter: str               # 章节，如 "4.1 临边作业"
    article: str               # 条款号，如 "4.1.1"
    text: str                  # 完整条文内容
    risk_type: str             # 风险类型
    keywords: List[str]        # 关键词
    metadata: Dict             # 额外元数据


class RegulationParser:
    """
    规范文档解析器
    
    支持解析以下格式的Markdown规范文档：
    - JGJ 80-2016 建筑施工高处作业安全技术规范
    - JGJ 59-2011 建筑施工安全检查标准
    - GB 50656-2011 建筑施工企业安全生产管理规范
    """
    
    def __init__(self):
        self.clauses: List[RegulationClause] = []
        
        # 风险类型映射
        self.risk_keywords = {
            "高处坠落": ["临边", "洞口", "高处", "坠落", "悬空", "攀登", "作业平台"],
            "物体打击": ["落物", "飞溅", "打击", "防护棚", "安全帽", "立体交叉"],
            "机械伤害": ["机械", "设备", "防护罩", "操作规程", "持证上岗"],
            "触电": ["用电", "配电", "电缆", "接地", "绝缘", "漏电保护"],
            "坍塌": ["模板", "脚手架", "支撑", "基坑", "边坡", "稳定性"],
            "火灾": ["消防", "动火", "易燃", "灭火器", "消防栓"],
        }
    
    def parse_markdown(self, file_path: Path, standard_name: Optional[str] = None) -> List[RegulationClause]:
        """
        解析Markdown规范文档
        
        Args:
            file_path: Markdown文件路径
            standard_name: 规范名称（如未提供则从文件名推断）
        
        Returns:
            解析出的条款列表
        """
        if not file_path.exists():
            raise FileNotFoundError(f"File not found: {file_path}")
        
        # 推断规范名称
        if standard_name is None:
            standard_name = self._infer_standard_name(file_path)
        
        # 读取文件
        with open(file_path, 'r', encoding='utf-8') as f:
            content = f.read()
        
        logger.info(f"Parsing {standard_name} from {file_path}")
        
        # 解析条款
        clauses = self._extract_clauses(content, standard_name)
        
        logger.info(f"Extracted {len(clauses)} clauses from {standard_name}")
        
        return clauses
    
    def _infer_standard_name(self, file_path: Path) -> str:
        """从文件名推断规范名称"""
        name = file_path.stem
        
        # 替换下划线为空格
        name = name.replace('_', ' ')
        
        # 尝试匹配标准格式
        patterns = [
            r'(JGJ\s*\d+-\d{4})',
            r'(GB\s*\d+-\d{4})',
            r'(GB/T\s*\d+-\d{4})',
            r'(OSHA\s*\d+)',
        ]
        
        for pattern in patterns:
            match = re.search(pattern, name, re.IGNORECASE)
            if match:
                return match.group(1).upper()
        
        return name
    
    def _extract_clauses(self, content: str, standard_name: str) -> List[RegulationClause]:
        """提取所有条款"""
        clauses = []
        
        # 分割成行
        lines = content.split('\n')
        
        current_chapter = ""
        current_section = ""
        
        for i, line in enumerate(lines):
            # 检测章节标题
            chapter_match = re.match(r'^#{1,3}\s*(\d+[.\d]*)\s*(.+)$', line)
            if chapter_match:
                chapter_num = chapter_match.group(1)
                chapter_title = chapter_match.group(2).strip()
                current_chapter = f"{chapter_num} {chapter_title}"
                current_section = chapter_num
                continue
            
            # 检测条款（格式：数字.数字.数字 内容）
            # 支持多种格式：
            # 4.1.1 临边作业应设置防护栏杆
            # 4.1.1 临边作业应设置防护栏杆。防护栏杆应符合下列规定
            clause_match = re.match(r'^(\d+\.\d+\.\d+)\s+(.+)$', line.strip())
            if clause_match:
                article = clause_match.group(1)
                text = clause_match.group(2)
                
                # 收集多行文本（如果下一行不是新条款或章节）
                j = i + 1
                while j < len(lines):
                    next_line = lines[j].strip()
                    # 检查是否是新条款
                    if re.match(r'^\d+\.\d+\.\d+\s+', next_line):
                        break
                    # 检查是否是章节标题
                    if re.match(r'^#{1,3}\s', next_line):
                        break
                    # 检查是否是空行
                    if next_line == '':
                        j += 1
                        continue
                    # 添加到当前条款
                    text += ' ' + next_line
                    j += 1
                
                # 清理文本
                text = self._clean_text(text)
                
                # 确定风险类型
                risk_type = self._determine_risk_type(text, current_chapter)
                
                # 提取关键词
                keywords = self._extract_keywords(text)
                
                # 创建条款ID
                clause_id = f"{standard_name.replace(' ', '')}-{article}"
                
                clause = RegulationClause(
                    id=clause_id,
                    standard=standard_name,
                    chapter=current_chapter,
                    article=article,
                    text=text,
                    risk_type=risk_type,
                    keywords=keywords,
                    metadata={
                        "line_number": i + 1,
                        "section": current_section
                    }
                )
                
                clauses.append(clause)
        
        return clauses
    
    def _clean_text(self, text: str) -> str:
        """清理文本"""
        # 移除多余的空白
        text = ' '.join(text.split())
        # 移除Markdown标记
        text = re.sub(r'\*\*', '', text)  # 粗体
        text = re.sub(r'`', '', text)     # 代码
        return text.strip()
    
    def _determine_risk_type(self, text: str, chapter: str) -> str:
        """确定风险类型"""
        text_lower = text.lower()
        chapter_lower = chapter.lower()
        
        # 统计各风险类型的关键词匹配数
        risk_scores = {}
        for risk_type, keywords in self.risk_keywords.items():
            score = 0
            for keyword in keywords:
                if keyword in text_lower or keyword in chapter_lower:
                    score += 1
            if score > 0:
                risk_scores[risk_type] = score
        
        # 返回得分最高的风险类型
        if risk_scores:
            return max(risk_scores, key=risk_scores.get)
        
        return "综合安全"
    
    def _extract_keywords(self, text: str) -> List[str]:
        """提取关键词"""
        keywords = []
        
        # 安全相关关键词
        safety_terms = [
            "防护栏杆", "安全网", "安全带", "安全帽", "临边", "洞口",
            "脚手架", "模板", "支撑", "用电", "消防", "警示标志",
            "持证上岗", "培训", "检查", "验收", "方案", "交底"
        ]
        
        for term in safety_terms:
            if term in text:
                keywords.append(term)
        
        return keywords
    
    def to_json(self, output_path: Path):
        """保存为JSON格式"""
        data = []
        for clause in self.clauses:
            data.append({
                "id": clause.id,
                "standard": clause.standard,
                "chapter": clause.chapter,
                "article": clause.article,
                "text": clause.text,
                "risk_type": clause.risk_type,
                "keywords": clause.keywords,
                "metadata": clause.metadata
            })
        
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        
        logger.info(f"Saved {len(data)} clauses to {output_path}")
    
    def build_faiss_index(self, output_dir: Path, device: str = "cpu"):
        """
        构建FAISS索引
        
        Args:
            output_dir: 输出目录
            device: 计算设备
        """
        from src.core.rag_system.retriever import SafetyRegulationRetriever
        
        # 转换为retriever需要的格式
        regulations = []
        for clause in self.clauses:
            regulations.append({
                "id": clause.id,
                "text": clause.text,
                "source": clause.standard,
                "chapter": clause.chapter,
                "risk_type": clause.risk_type,
                "metadata": {
                    "article": clause.article,
                    "keywords": clause.keywords
                }
            })
        
        # 创建retriever并构建索引
        retriever = SafetyRegulationRetriever(
            kb_path=output_dir,
            device=device
        )
        
        retriever.build_index(
            regulations=regulations,
            use_ivf=len(regulations) > 100  # 大数据集使用IVF
        )
        
        logger.info(f"FAISS index built at {output_dir}")


def parse_all_regulations(input_dir: Path, output_dir: Path):
    """
    解析所有规范文档并构建索引
    
    Args:
        input_dir: 规范Markdown文件目录
        output_dir: 索引输出目录
    """
    parser = RegulationParser()
    
    # 查找所有Markdown文件
    md_files = list(input_dir.glob("*.md"))
    
    logger.info(f"Found {len(md_files)} regulation files")
    
    all_clauses = []
    
    for md_file in md_files:
        try:
            clauses = parser.parse_markdown(md_file)
            all_clauses.extend(clauses)
            logger.info(f"  ✓ {md_file.name}: {len(clauses)} clauses")
        except Exception as e:
            logger.error(f"  ✗ {md_file.name}: {e}")
    
    # 保存到parser
    parser.clauses = all_clauses
    
    # 保存JSON
    output_dir.mkdir(parents=True, exist_ok=True)
    parser.to_json(output_dir / "regulations.json")
    
    # 构建FAISS索引
    try:
        parser.build_faiss_index(output_dir)
    except Exception as e:
        logger.error(f"Failed to build FAISS index: {e}")
        logger.info("Please ensure faiss is installed: pip install faiss-cpu")
    
    logger.info(f"\nTotal: {len(all_clauses)} clauses from {len(md_files)} files")


if __name__ == "__main__":
    import sys
    
    logging.basicConfig(level=logging.INFO)
    
    # 默认路径
    input_dir = Path("data/knowledge_base/regulations")
    output_dir = Path("data/knowledge_base/vector_index")
    
    if len(sys.argv) > 1:
        input_dir = Path(sys.argv[1])
    if len(sys.argv) > 2:
        output_dir = Path(sys.argv[2])
    
    parse_all_regulations(input_dir, output_dir)
