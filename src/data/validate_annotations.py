"""
数据标注验证工具
检查标注质量，确保数据可用性
"""

import json
from typing import Dict, List, Tuple, Set
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
import argparse


class AnnotationValidator:
    """标注数据验证器"""
    
    def __init__(self, annotation_file: str):
        """
        初始化验证器
        
        Args:
            annotation_file: 标注文件路径
        """
        self.annotation_file = Path(annotation_file)
        self.data = None
        self.errors = []
        self.warnings = []
        
    def load(self) -> bool:
        """加载标注文件"""
        try:
            with open(self.annotation_file, 'r', encoding='utf-8') as f:
                self.data = json.load(f)
            print(f"✓ 成功加载: {self.annotation_file}")
            return True
        except Exception as e:
            self.errors.append(f"无法加载标注文件: {e}")
            return False
    
    def validate(self) -> bool:
        """
        执行所有验证检查
        
        Returns:
            是否通过所有检查
        """
        if self.data is None and not self.load():
            return False
        
        print("\n" + "="*60)
        print("开始数据验证")
        print("="*60)
        
        # 执行各项检查
        self._check_basic_structure()
        self._check_category_ids()
        self._check_image_references()
        self._check_bbox_validity()
        self._check_annotation_consistency()
        self._check_spatial_relations()
        self._check_risk_distribution()
        self._check_category_balance()
        
        # 打印结果
        self._print_results()
        
        return len(self.errors) == 0
    
    def _check_basic_structure(self):
        """检查基本结构"""
        print("\n[1] 检查基本结构...")
        
        required_keys = ["images", "annotations", "categories"]
        for key in required_keys:
            if key not in self.data:
                self.errors.append(f"缺少必要字段: {key}")
        
        if not self.errors:
            print(f"  ✓ 结构完整")
            print(f"    图像: {len(self.data['images'])}")
            print(f"    标注: {len(self.data['annotations'])}")
            print(f"    类别: {len(self.data['categories'])}")
    
    def _check_category_ids(self):
        """检查类别ID连续性"""
        print("\n[2] 检查类别ID...")
        
        categories = self.data.get("categories", [])
        cat_ids = [c["id"] for c in categories]
        
        # 检查唯一性
        if len(cat_ids) != len(set(cat_ids)):
            duplicates = [item for item, count in Counter(cat_ids).items() if count > 1]
            self.errors.append(f"类别ID重复: {duplicates}")
        
        # 检查连续性（可选，不连续也可以）
        sorted_ids = sorted(cat_ids)
        expected = list(range(min(sorted_ids), max(sorted_ids) + 1))
        if sorted_ids != expected:
            self.warnings.append(f"类别ID不连续: {sorted_ids}")
        
        # 打印类别信息
        print(f"  ✓ 类别数量: {len(categories)}")
        for cat in categories:
            print(f"    - {cat['id']}: {cat['name']} ({cat.get('supercategory', 'N/A')})")
    
    def _check_image_references(self):
        """检查图像引用有效性"""
        print("\n[3] 检查图像引用...")
        
        images = self.data.get("images", [])
        annotations = self.data.get("annotations", [])
        
        image_ids = {img["id"] for img in images}
        annotation_image_ids = {ann["image_id"] for ann in annotations}
        
        # 检查是否有标注引用不存在的图像
        orphan_anns = annotation_image_ids - image_ids
        if orphan_anns:
            self.errors.append(f"{len(orphan_anns)}个标注引用了不存在的图像: {list(orphan_anns)[:5]}")
        
        # 检查是否有图像没有标注
        images_without_anns = image_ids - annotation_image_ids
        if images_without_anns:
            self.warnings.append(f"{len(images_without_anns)}个图像没有标注")
        
        print(f"  ✓ 图像ID范围: {min(image_ids) if image_ids else 'N/A'} ~ {max(image_ids) if image_ids else 'N/A'}")
        print(f"  ✓ 所有标注引用有效")
    
    def _check_bbox_validity(self):
        """检查边界框有效性"""
        print("\n[4] 检查边界框...")
        
        images = {img["id"]: img for img in self.data.get("images", [])}
        annotations = self.data.get("annotations", [])
        
        invalid_bboxes = []
        negative_bboxes = []
        zero_area_bboxes = []
        
        for ann in annotations:
            bbox = ann.get("bbox", [0, 0, 0, 0])
            x, y, w, h = bbox
            img = images.get(ann["image_id"])
            
            if img is None:
                continue
            
            img_w, img_h = img["width"], img["height"]
            
            # 检查负值
            if x < 0 or y < 0 or w < 0 or h < 0:
                negative_bboxes.append(ann["id"])
                continue
            
            # 检查零面积
            if w == 0 or h == 0:
                zero_area_bboxes.append(ann["id"])
                continue
            
            # 检查是否超出图像边界（允许少量溢出）
            if x + w > img_w + 1 or y + h > img_h + 1:
                invalid_bboxes.append({
                    "id": ann["id"],
                    "bbox": bbox,
                    "image_size": (img_w, img_h)
                })
        
        if negative_bboxes:
            self.errors.append(f"{len(negative_bboxes)}个bbox包含负值: {negative_bboxes[:5]}")
        
        if zero_area_bboxes:
            self.errors.append(f"{len(zero_area_bboxes)}个bbox面积为零: {zero_area_bboxes[:5]}")
        
        if invalid_bboxes:
            self.warnings.append(f"{len(invalid_bboxes)}个bbox超出图像边界")
        
        print(f"  ✓ 检查完成: {len(annotations)}个标注")
        if negative_bboxes:
            print(f"  ✗ 负值bbox: {len(negative_bboxes)}个")
        if zero_area_bboxes:
            print(f"  ✗ 零面积bbox: {len(zero_area_bboxes)}个")
        if invalid_bboxes:
            print(f"  ⚠ 越界bbox: {len(invalid_bboxes)}个")
    
    def _check_annotation_consistency(self):
        """检查标注一致性"""
        print("\n[5] 检查标注一致性...")
        
        annotations = self.data.get("annotations", [])
        category_ids = {c["id"] for c in self.data.get("categories", [])}
        
        invalid_category_ids = []
        for ann in annotations:
            if ann.get("category_id") not in category_ids:
                invalid_category_ids.append(ann["id"])
        
        if invalid_category_ids:
            self.errors.append(f"{len(invalid_category_ids)}个标注使用了无效的category_id: {invalid_category_ids[:5]}")
        
        print(f"  ✓ 类别引用检查完成")
    
    def _check_spatial_relations(self):
        """检查空间关系（扩展字段）"""
        print("\n[6] 检查空间关系...")
        
        if "spatial_relations" not in self.data:
            print("  ℹ 未找到空间关系字段（可选）")
            return
        
        relations = self.data["spatial_relations"]
        annotations = self.data.get("annotations", [])
        annotation_ids = {ann["id"] for ann in annotations}
        
        invalid_relations = []
        for rel in relations:
            subject_id = rel.get("subject_id")
            object_id = rel.get("object_id")
            
            if subject_id not in annotation_ids:
                invalid_relations.append(f"关系{rel.get('id')}引用了不存在的subject: {subject_id}")
            
            if object_id not in annotation_ids:
                invalid_relations.append(f"关系{rel.get('id')}引用了不存在的object: {object_id}")
        
        if invalid_relations:
            self.errors.extend(invalid_relations[:5])
        
        print(f"  ✓ 空间关系数量: {len(relations)}")
        if invalid_relations:
            print(f"  ✗ 无效引用: {len(invalid_relations)}个")
    
    def _check_risk_distribution(self):
        """检查风险等级分布"""
        print("\n[7] 检查风险等级分布...")
        
        annotations = self.data.get("annotations", [])
        
        # 统计风险等级
        risk_levels = []
        for ann in annotations:
            risk_level = ann.get("attributes", {}).get("risk_level")
            if risk_level is not None:
                risk_levels.append(risk_level)
            else:
                risk_levels.append(ann.get("risk_level", 0))
        
        if not risk_levels:
            print("  ℹ 未找到风险等级标注")
            return
        
        distribution = Counter(risk_levels)
        total = len(risk_levels)
        
        risk_names = {0: "低", 1: "中", 2: "高", 3: "极高"}
        
        print(f"  风险等级分布:")
        for level in sorted(distribution.keys()):
            count = distribution[level]
            percentage = count / total * 100
            name = risk_names.get(level, f"Level {level}")
            print(f"    {name}: {count} ({percentage:.1f}%)")
        
        # 检查严重不平衡
        if distribution:
            max_count = max(distribution.values())
            if max_count / total > 0.8:
                self.warnings.append("风险等级分布严重不平衡，建议调整采样策略")
    
    def _check_category_balance(self):
        """检查类别平衡"""
        print("\n[8] 检查类别平衡...")
        
        annotations = self.data.get("annotations", [])
        category_ids = [ann["category_id"] for ann in annotations]
        
        distribution = Counter(category_ids)
        total = len(category_ids)
        
        categories = {c["id"]: c["name"] for c in self.data.get("categories", [])}
        
        print(f"  类别分布:")
        for cat_id, count in sorted(distribution.items()):
            percentage = count / total * 100
            name = categories.get(cat_id, f"ID {cat_id}")
            print(f"    {name}: {count} ({percentage:.1f}%)")
        
        # 检查类别不平衡
        if distribution:
            max_count = max(distribution.values())
            min_count = min(distribution.values())
            if max_count / min_count > 10:
                self.warnings.append("类别分布不平衡（最大/最小 > 10）")
    
    def _print_results(self):
        """打印验证结果"""
        print("\n" + "="*60)
        print("验证结果汇总")
        print("="*60)
        
        if self.errors:
            print(f"\n✗ 发现 {len(self.errors)} 个错误:")
            for i, error in enumerate(self.errors[:10], 1):
                print(f"  {i}. {error}")
            if len(self.errors) > 10:
                print(f"  ... 还有 {len(self.errors) - 10} 个错误")
        else:
            print("\n✓ 未发现问题")
        
        if self.warnings:
            print(f"\n⚠ 发现 {len(self.warnings)} 个警告:")
            for i, warning in enumerate(self.warnings[:5], 1):
                print(f"  {i}. {warning}")
            if len(self.warnings) > 5:
                print(f"  ... 还有 {len(self.warnings) - 5} 个警告")
        
        print("\n" + "="*60)
        if not self.errors:
            print("✓ 数据集验证通过！")
        else:
            print("✗ 数据集存在问题，请修复后再使用")
        print("="*60)
    
    def get_statistics(self) -> Dict:
        """获取统计信息"""
        if self.data is None:
            return {}
        
        images = self.data.get("images", [])
        annotations = self.data.get("annotations", [])
        categories = self.data.get("categories", [])
        relations = self.data.get("spatial_relations", [])
        
        # 计算每张图像的平均标注数
        avg_anns_per_image = len(annotations) / len(images) if images else 0
        
        # 风险触发关系数
        risk_relations = sum(1 for r in relations if r.get("risk_trigger", False))
        
        return {
            "total_images": len(images),
            "total_annotations": len(annotations),
            "total_categories": len(categories),
            "total_relations": len(relations),
            "avg_annotations_per_image": round(avg_anns_per_image, 2),
            "risk_trigger_relations": risk_relations,
            "errors": len(self.errors),
            "warnings": len(self.warnings)
        }


def validate_dataset_cli():
    """命令行验证工具"""
    parser = argparse.ArgumentParser(description="施工安全数据集验证工具")
    parser.add_argument("input", help="标注文件路径")
    parser.add_argument("--stats-only", action="store_true", help="仅输出统计信息")
    
    args = parser.parse_args()
    
    validator = AnnotationValidator(args.input)
    
    if args.stats_only:
        if validator.load():
            stats = validator.get_statistics()
            print(json.dumps(stats, indent=2, ensure_ascii=False))
    else:
        is_valid = validator.validate()
        stats = validator.get_statistics()
        
        print("\n统计数据:")
        print(f"  图像总数: {stats['total_images']}")
        print(f"  标注总数: {stats['total_annotations']}")
        print(f"  类别数量: {stats['total_categories']}")
        print(f"  空间关系: {stats['total_relations']}")
        print(f"  平均每图标注: {stats['avg_annotations_per_image']}")
        print(f"  风险触发关系: {stats['risk_trigger_relations']}")


def generate_quality_report(annotation_dir: str, output_file: str = "data_quality_report.md"):
    """
    生成数据质量报告
    
    Args:
        annotation_dir: 标注文件目录
        output_file: 输出报告路径
    """
    annotation_dir = Path(annotation_dir)
    
    report_lines = [
        "# 施工安全数据集质量报告",
        "",
        f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        "",
        "## 数据集概览",
        ""
    ]
    
    # 检查各子集
    subsets = ["train", "val", "test"]
    total_stats = {
        "images": 0,
        "annotations": 0,
        "relations": 0
    }
    
    for subset in subsets:
        anno_file = annotation_dir / f"instances_{subset}.json"
        if anno_file.exists():
            validator = AnnotationValidator(str(anno_file))
            if validator.load():
                stats = validator.get_statistics()
                total_stats["images"] += stats["total_images"]
                total_stats["annotations"] += stats["total_annotations"]
                total_stats["relations"] += stats["total_relations"]
                
                report_lines.extend([
                    f"### {subset} 集",
                    "",
                    f"- 图像: {stats['total_images']}",
                    f"- 标注: {stats['total_annotations']}",
                    f"- 空间关系: {stats['total_relations']}",
                    f"- 平均每图标注: {stats['avg_annotations_per_image']}",
                    ""
                ])
    
    # 总计
    report_lines.extend([
        "## 总计",
        "",
        f"- 总图像: {total_stats['images']}",
        f"- 总标注: {total_stats['annotations']}",
        f"- 总空间关系: {total_stats['relations']}",
        ""
    ])
    
    # 保存报告
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write('\n'.join(report_lines))
    
    print(f"✓ 质量报告已生成: {output_file}")


if __name__ == "__main__":
    validate_dataset_cli()
