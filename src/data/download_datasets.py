"""
数据集下载管理器
支持公开数据集下载和本地数据集管理
"""

import os
import json
import urllib.request
import zipfile
import tarfile
from pathlib import Path
from typing import Optional, Dict, List
from tqdm import tqdm


class DownloadProgressBar(tqdm):
    """带进度条的下载器"""
    def update_to(self, b=1, bsize=1, tsize=None):
        if tsize is not None:
            self.total = tsize
        self.update(b * bsize - self.n)


class DatasetDownloader:
    """
    施工安全数据集下载管理器
    
    支持的数据集:
    - SHWD: Safety Helmet Wearing Dataset (安全帽检测)
    - CSS: Construction Site Safety (Kaggle施工安全)
    """
    
    DATASET_URLS = {
        "shwd": {
            "url": "https://github.com/njvisionpower/Safety-Helmet-Wearing-Dataset/archive/refs/heads/master.zip",
            "filename": "shwd.zip",
            "description": "Safety Helmet Wearing Dataset - 安全帽佩戴检测",
            "size_mb": 150
        },
        "coco2017_val": {
            "url": "http://images.cocodataset.org/zips/val2017.zip",
            "filename": "coco_val2017.zip",
            "description": "COCO 2017 Validation Set - 通用目标检测",
            "size_mb": 815
        },
        "coco2017_annotations": {
            "url": "http://images.cocodataset.org/annotations/annotations_trainval2017.zip",
            "filename": "coco_annotations.zip",
            "description": "COCO 2017 Annotations",
            "size_mb": 252
        }
    }
    
    def __init__(self, root_dir: str = "./data/public_datasets"):
        """
        初始化下载器
        
        Args:
            root_dir: 数据集根目录
        """
        self.root = Path(root_dir)
        self.root.mkdir(parents=True, exist_ok=True)
        
    def download_file(self, url: str, save_path: Path, desc: str = "Downloading") -> bool:
        """
        带进度条的文件下载
        
        Args:
            url: 下载URL
            save_path: 保存路径
            desc: 进度条描述
            
        Returns:
            下载是否成功
        """
        try:
            if save_path.exists():
                print(f"✓ {save_path.name} 已存在，跳过下载")
                return True
                
            print(f"\n{desc}")
            print(f"  URL: {url}")
            print(f"  Save to: {save_path}")
            
            with DownloadProgressBar(unit='B', unit_scale=True, miniters=1, desc=desc) as t:
                urllib.request.urlretrieve(url, save_path, reporthook=t.update_to)
            
            print(f"✓ 下载完成: {save_path.name}")
            return True
            
        except Exception as e:
            print(f"✗ 下载失败: {e}")
            if save_path.exists():
                save_path.unlink()  # 删除不完整的文件
            return False
    
    def extract_archive(self, archive_path: Path, extract_to: Optional[Path] = None) -> bool:
        """
        解压压缩文件
        
        Args:
            archive_path: 压缩文件路径
            extract_to: 解压目标目录，默认为压缩文件所在目录
            
        Returns:
            解压是否成功
        """
        if extract_to is None:
            extract_to = archive_path.parent
            
        try:
            print(f"\n解压: {archive_path.name}")
            
            if archive_path.suffix == '.zip':
                with zipfile.ZipFile(archive_path, 'r') as zip_ref:
                    zip_ref.extractall(extract_to)
            elif archive_path.suffix in ['.tar', '.gz', '.tgz']:
                with tarfile.open(archive_path, 'r:*') as tar_ref:
                    tar_ref.extractall(extract_to)
            else:
                print(f"✗ 不支持的压缩格式: {archive_path.suffix}")
                return False
            
            print(f"✓ 解压完成: {extract_to}")
            return True
            
        except Exception as e:
            print(f"✗ 解压失败: {e}")
            return False
    
    def download_shwd(self, extract: bool = True) -> bool:
        """
        下载安全帽佩戴检测数据集 (SHWD)
        
        Args:
            extract: 是否自动解压
            
        Returns:
            下载是否成功
        """
        config = self.DATASET_URLS["shwd"]
        save_path = self.root / config["filename"]
        
        success = self.download_file(
            config["url"], 
            save_path, 
            desc=f"Downloading SHWD ({config['size_mb']}MB)"
        )
        
        if success and extract:
            extract_dir = self.root / "shwd"
            extract_dir.mkdir(exist_ok=True)
            self.extract_archive(save_path, extract_dir)
            
        return success
    
    def download_coco2017(self, images: bool = True, annotations: bool = True) -> bool:
        """
        下载COCO 2017验证集（用于预训练）
        
        Args:
            images: 是否下载图像
            annotations: 是否下载标注
            
        Returns:
            下载是否成功
        """
        success = True
        
        if images:
            config = self.DATASET_URLS["coco2017_val"]
            save_path = self.root / config["filename"]
            if self.download_file(config["url"], save_path, 
                               desc=f"Downloading COCO2017 val ({config['size_mb']}MB)"):
                self.extract_archive(save_path, self.root / "coco2017")
            else:
                success = False
        
        if annotations:
            config = self.DATASET_URLS["coco2017_annotations"]
            save_path = self.root / config["filename"]
            if not self.download_file(config["url"], save_path,
                                    desc=f"Downloading COCO2017 annotations ({config['size_mb']}MB)"):
                success = False
            else:
                self.extract_archive(save_path, self.root / "coco2017")
        
        return success
    
    def download_css_kaggle(self) -> bool:
        """
        从Kaggle下载Construction Site Safety数据集
        
        注意: 需要提前配置kaggle.json认证文件
        
        Returns:
            下载是否成功
        """
        try:
            print("\n下载CSS数据集 (通过Kaggle API)...")
            print("  注意: 需要配置 ~/.kaggle/kaggle.json")
            
            cmd = f"kaggle datasets download -d acmenezes/construction-site-safety -p {self.root}/css --unzip"
            result = os.system(cmd)
            
            if result == 0:
                print("✓ CSS数据集下载完成")
                return True
            else:
                print("✗ CSS数据集下载失败，请检查Kaggle配置")
                return False
                
        except Exception as e:
            print(f"✗ 下载失败: {e}")
            return False
    
    def list_available_datasets(self) -> None:
        """列出所有可下载的数据集"""
        print("\n" + "="*60)
        print("可下载的数据集列表")
        print("="*60)
        
        for name, config in self.DATASET_URLS.items():
            status = "✓ 已下载" if (self.root / config["filename"]).exists() else "○ 未下载"
            print(f"\n{name}")
            print(f"  描述: {config['description']}")
            print(f"  大小: ~{config['size_mb']}MB")
            print(f"  状态: {status}")
    
    def verify_downloaded_datasets(self) -> Dict[str, bool]:
        """
        验证已下载数据集的完整性
        
        Returns:
            各数据集完整性状态
        """
        status = {}
        
        # 检查SHWD
        shwd_dir = self.root / "shwd"
        status["shwd"] = shwd_dir.exists() and any(shwd_dir.iterdir())
        
        # 检查COCO
        coco_dir = self.root / "coco2017"
        status["coco2017"] = coco_dir.exists() and any(coco_dir.iterdir())
        
        # 检查CSS
        css_dir = self.root / "css"
        status["css"] = css_dir.exists() and any(css_dir.iterdir())
        
        print("\n" + "="*60)
        print("数据集完整性验证")
        print("="*60)
        for name, exists in status.items():
            icon = "✓" if exists else "✗"
            print(f"{icon} {name}: {'已就绪' if exists else '未找到'}")
        
        return status
    
    def get_dataset_info(self) -> Dict:
        """获取已下载数据集的详细信息"""
        info = {
            "root_dir": str(self.root),
            "datasets": {}
        }
        
        # SHWD信息
        shwd_dir = self.root / "shwd"
        if shwd_dir.exists():
            info["datasets"]["shwd"] = {
                "path": str(shwd_dir),
                "images": len(list(shwd_dir.rglob("*.jpg"))) + len(list(shwd_dir.rglob("*.png"))),
                "annotations": len(list(shwd_dir.rglob("*.json")))
            }
        
        # COCO信息
        coco_dir = self.root / "coco2017"
        if coco_dir.exists():
            info["datasets"]["coco2017"] = {
                "path": str(coco_dir),
                "images": len(list(coco_dir.rglob("*.jpg"))),
                "annotations": len(list(coco_dir.rglob("*.json")))
            }
        
        return info


def download_all_datasets(root_dir: str = "./data/public_datasets") -> bool:
    """
    下载所有推荐数据集
    
    Args:
        root_dir: 数据集根目录
        
    Returns:
        是否全部下载成功
    """
    downloader = DatasetDownloader(root_dir)
    
    print("\n" + "="*60)
    print("施工安全数据集批量下载")
    print("="*60)
    
    results = []
    
    # 1. SHWD (优先级最高)
    print("\n[1/3] Safety Helmet Wearing Dataset (SHWD)...")
    results.append(downloader.download_shwd())
    
    # 2. COCO 2017 (用于预训练)
    print("\n[2/3] COCO 2017 Validation Set...")
    results.append(downloader.download_coco2017())
    
    # 3. CSS (需要Kaggle认证)
    print("\n[3/3] Construction Site Safety (CSS)...")
    print("  注意: 此数据集需要Kaggle API认证")
    print("  如需下载，请运行: downloader.download_css_kaggle()")
    # 默认不自动下载，需要用户手动触发
    
    # 验证
    print("\n" + "="*60)
    print("下载结果验证")
    print("="*60)
    status = downloader.verify_downloaded_datasets()
    
    return all(results)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="下载施工安全数据集")
    parser.add_argument("--root", default="./data/public_datasets", 
                       help="数据集根目录")
    parser.add_argument("--dataset", choices=["shwd", "coco", "css", "all"],
                       default="all", help="选择要下载的数据集")
    parser.add_argument("--list", action="store_true", 
                       help="列出可用数据集")
    
    args = parser.parse_args()
    
    downloader = DatasetDownloader(args.root)
    
    if args.list:
        downloader.list_available_datasets()
    elif args.dataset == "all":
        download_all_datasets(args.root)
    elif args.dataset == "shwd":
        downloader.download_shwd()
    elif args.dataset == "coco":
        downloader.download_coco2017()
    elif args.dataset == "css":
        downloader.download_css_kaggle()
