# -*- coding: utf-8 -*-
"""
女装图片数据预处理工具（FashionCLIP版）
使用专门的FashionCLIP模型进行更准确的女装图片识别
- 从 data_raw 文件夹读取所有月份的图片
- 跳过已经处理过的月份
- 清理后的图片按月份分类放入 image_clean/年份-月份/
- 被拒绝的图片按月份和关键词分类放入 rejected_images/年份-月份/关键词/
"""

import os
import shutil
import warnings
from datetime import datetime
import numpy as np
from PIL import Image
from typing import List, Tuple
import hashlib

warnings.filterwarnings('ignore')


def install_requirements():
    """
    
    检查并安装必要依赖
    """
    print("检查并安装必要的依赖...")
    import sys
    import subprocess
    import importlib

    # 基础依赖
    req_map = {
        "torch": "torch",
        "torchvision": "torchvision",
        "transformers": "transformers",
        "opencv-python": "cv2",
        "pillow": "PIL",
        "numpy": "numpy",
        "fashion-clip": "fashion_clip",  # FashionCLIP包
    }

    # 逐项检测与安装
    for pkg, mod in req_map.items():
        try:
            importlib.import_module(mod)
            print(f"✓ {pkg} 已安装")
        except ImportError:
            print(f"正在安装 {pkg} ...")
            subprocess.check_call([sys.executable, "-m", "pip", "install", pkg])

    # 检查可选依赖（用于辅助检测）
    optional_deps = {
        "easyocr": "easyocr",
        "deepface": "deepface",
    }
    
    for pkg, mod in optional_deps.items():
        try:
            importlib.import_module(mod)
            print(f"✓ {pkg} 已安装（可选）")
        except ImportError:
            print(f"⚠ {pkg} 未安装（可选功能将被禁用）")


class FashionImagePreprocessor:
    """
    图片预处理器：使用FashionCLIP进行精准的女装图片识别
    """

    def __init__(self):
        print("正在初始化图片预处理器（FashionCLIP版）...")

        # 延迟导入
        import torch
        import cv2
        import numpy as np
        from PIL import Image
        from fashion_clip.fashion_clip import FashionCLIP

        self.torch = torch
        self.cv2 = cv2
        self.np = np
        self.Image = Image

        # 创建主输出文件夹
        self.clean_folder = "image_clean"
        self.rejected_folder = "rejected_images"
        
        for folder in [self.clean_folder, self.rejected_folder]:
            if not os.path.exists(folder):
                os.makedirs(folder)
                print(f"✔ 创建主文件夹: {folder}")

        # 设备配置
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"使用设备: {self.device}")

        # 加载FashionCLIP模型
        print("加载 FashionCLIP 模型...")
        try:
            # 使用预训练的FashionCLIP模型
            self.fclip = FashionCLIP('fashion-clip')
            print("✔ FashionCLIP 模型加载成功")
        except Exception as e:
            print(f"⚠ FashionCLIP 加载失败，尝试使用 HuggingFace 版本: {e}")
            # 备用方案：直接使用HuggingFace的模型
            from transformers import CLIPModel, CLIPProcessor
            self.model = CLIPModel.from_pretrained("patrickjohncyh/fashion-clip")
            self.processor = CLIPProcessor.from_pretrained("patrickjohncyh/fashion-clip")
            self.fclip = None

        # 尝试加载辅助模型
        self.load_auxiliary_models()

        # 设置分类标签
        self.setup_classification_labels()

        print("✔ 预处理器初始化完成\n")

    def load_auxiliary_models(self):
        """加载辅助检测模型（可选）"""
        # OCR模型（用于检测文字）
        try:
            import easyocr
            self.ocr_reader = easyocr.Reader(['en', 'ch_sim'], gpu=self.torch.cuda.is_available())
            print("✔ OCR 模型加载成功（辅助）")
        except:
            self.ocr_reader = None
            print("⚠ OCR 模型未加载")

        # 人脸检测模型
        try:
            from deepface import DeepFace
            self.DeepFace = DeepFace  
            print("✔ DeepFace 模型加载成功（辅助）")
        except Exception as e:
            # 修改点2：打印具体的错误信息 e
            self.DeepFace = None
            print(f"⚠ DeepFace 模型未加载，原因: {e}")

        # YOLO模型（用于检测人物）
        try:
            # self.person_detector = self.torch.hub.load('ultralytics/yolov5', 'yolov5s')
            from ultralytics import YOLO
            self.person_detector = YOLO("yolov8m.pt")
            print("✔ YOLO 模型加载成功（辅助）")
        except:
            self.person_detector = None
            print("⚠ YOLO 模型未加载")

    def setup_classification_labels(self):
        """设置女装分类标签"""
        # 女装相关的正面标签（更详细和准确）
        self.women_fashion_labels = [
            # 一般女装类别
            "women's fashion",
            "women's clothing", 
            "women's outfit",
            "women's wear",
            "women's apparel",
            "ladies fashion",
            "female fashion",
            "feminine clothing",
            
            # 具体服装类型
            "dress",
            "women's dress",
            "skirt",
            "blouse",
            "women's shirt",
            "women's top",
            "women's pants",
            "women's jeans",
            "women's jacket",
            "women's coat",
            "women's sweater",
            "women's cardigan",
            
            # 风格类别（根据Keywords.txt）
            "casual women's outfit",
            "business women's attire",
            "women's street style",
            "women's workwear",
            "women's loungewear",
            "women's activewear",
            "women's formal wear",
            "cocktail dress",
            "evening gown",
            
            # 场景相关
            "women shopping for clothes",
            "fashion model wearing clothes",
            "women trying on clothes",
            "fashion photography",
            "women's fashion shoot",
        ]

        # 明确的负面标签（需要排除的）
        self.negative_labels = [
            # 非服装类
            "text only",
            "advertisement",
            "poster",
            "infographic", 
            "chart",
            "graph",
            "screenshot",
            "website",
            "social media post",
            "meme",
            
            # 男装
            "men's fashion",
            "men's clothing",
            "male model",
            "men's outfit",
            
            # 儿童装
            "children's clothing",
            "baby clothes",
            "kids fashion",
            
            # 非服装产品
            "shoes only",
            "bag only",
            "accessories only",
            "jewelry only",
            "watch",
            "sunglasses only",
            
            # 其他无关内容
            "food",
            "furniture",
            "electronics",
            "landscape",
            "architecture",
            "vehicle",
            "animal",
            "cartoon",
            "illustration",
            "logo",
            "brand logo only",
        ]

        # 可接受的相关标签（虽然不是主要女装，但可能相关）
        self.acceptable_labels = [
            "fashion accessories",
            "women's shoes with outfit",
            "women's bag with outfit",
            "fashion display",
            "clothing store",
            "fashion runway",
            "street fashion",
        ]

    def classify_with_fashionclip(self, image_path):
        """使用FashionCLIP进行分类"""
        try:
            if self.fclip is not None:
                # 使用fashion_clip包的API
                all_labels = self.women_fashion_labels + self.negative_labels + self.acceptable_labels
                predictions = self.fclip.zero_shot_classification([image_path], all_labels)
                predicted_label = predictions[0] if predictions else ""
                
                # 计算各类别的得分
                is_women_fashion = predicted_label in self.women_fashion_labels
                is_acceptable = predicted_label in self.acceptable_labels
                is_negative = predicted_label in self.negative_labels
                
                return is_women_fashion or is_acceptable, predicted_label, is_women_fashion, is_acceptable, is_negative
            
            else:
                # 使用HuggingFace的transformers API
                image = self.Image.open(image_path).convert('RGB')
                
                # 准备标签
                all_labels = self.women_fashion_labels[:20] + self.negative_labels[:20]  # 限制标签数量
                
                # 处理输入
                inputs = self.processor(
                    text=all_labels,
                    images=image,
                    return_tensors="pt",
                    padding=True
                )
                
                # 获取预测
                outputs = self.model(**inputs)
                logits_per_image = outputs.logits_per_image
                probs = logits_per_image.softmax(dim=1).squeeze()
                
                # 找到最高概率的标签
                max_prob_idx = probs.argmax().item()
                predicted_label = all_labels[max_prob_idx]
                max_prob = probs[max_prob_idx].item()
                
                # 计算女装相关标签的总概率
                women_fashion_probs = probs[:len(self.women_fashion_labels[:20])].sum().item()
                negative_probs = probs[len(self.women_fashion_labels[:20]):].sum().item()
                
                is_fashion = (predicted_label in self.women_fashion_labels) or (women_fashion_probs > 0.6)
                
                return is_fashion, predicted_label, max_prob, women_fashion_probs, negative_probs
                
        except Exception as e:
            print(f"FashionCLIP 分类出错: {e}")
            return None, "", 0.0, 0.0, 0.0

    def check_text_ratio(self, image_path, threshold=0.30):
        """检查图片中的文字占比"""
        if self.ocr_reader is None:
            return True, 0.0
            
        try:
            image = self.cv2.imread(image_path)
            if image is None:
                return True, 0.0

            results = self.ocr_reader.readtext(image_path)
            if not results:
                return True, 0.0

            h, w = image.shape[:2]
            total_area = h * w
            text_area = 0

            for (bbox, text, prob) in results:
                if prob > 0.7:  # 高置信度
                    pts = self.np.array(bbox)
                    x_min, y_min = pts.min(axis=0)
                    x_max, y_max = pts.max(axis=0)
                    text_area += max(0, (x_max - x_min)) * max(0, (y_max - y_min))

            text_ratio = text_area / max(1, total_area)
            is_valid = text_ratio < threshold
            return is_valid, text_ratio

        except Exception as e:
            print(f"OCR 检测出错: {e}")
            return True, 0.0

    def detect_person_gender(self, image_path):
        """检测人物性别（辅助）"""
        if self.DeepFace is None:
            return None, False, False
            
        try:
            results = self.DeepFace.analyze(
                img_path=image_path,
                actions=['gender'],
                enforce_detection=False
            )
            
            if isinstance(results, list):
                has_female = any((face.get('dominant_gender', '').lower() == 'woman') for face in results)
                has_male = any((face.get('dominant_gender', '').lower() == 'man') for face in results)
                return has_female, has_female, has_male
            else:
                gender = results.get('dominant_gender', '').lower()
                is_female = (gender == 'woman')
                return is_female, is_female, (gender == 'man')

        except Exception:
            return None, False, False

    def detect_person(self, image_path):
        """检测是否有人物"""
        if self.person_detector is None:
            return None
            
        try:
            results = self.person_detector(image_path)
            detections = results.pandas().xyxy[0]
            has_person = 'person' in detections['name'].values
            return has_person
        except Exception:
            return None

    def is_valid_fashion_image(self, image_path):
        """综合判断是否为有效的女装图片"""
        print(f"\n检查图片: {os.path.basename(image_path)}")

        rejection_reasons = []
        scores = {}
        confidence_score = 0.5  # 基础置信度

        # 1) FashionCLIP分类（最重要）
        print("  1. FashionCLIP 分类...")
        is_fashion, predicted_label, score1, score2, score3 = self.classify_with_fashionclip(image_path)
        scores['fashionclip_label'] = predicted_label
        scores['fashionclip_scores'] = (score1, score2, score3)
        
        if is_fashion is None:
            print("    ⚠ FashionCLIP 分类失败")
            confidence_score -= 0.2
        elif is_fashion:
            confidence_score += 0.5
            print(f"    ✓ 识别为: {predicted_label}")
            
            # 如果是明确的女装标签，增加置信度
            if predicted_label in self.women_fashion_labels[:10]:  # 前10个是最明确的女装标签
                confidence_score += 0.2
        else:
            confidence_score -= 0.4
            
            # 如果是明确的负面标签，直接拒绝
            if predicted_label in self.negative_labels[:10]:  # 前10个是最明确的负面标签
                rejection_reasons.append(f"识别为非女装内容: {predicted_label}")
                print(f"    ✗ 识别为: {predicted_label}")
                confidence_score -= 0.3

        # 2) 文字占比检查（辅助）
        print("  2. 检查文字占比...")
        is_not_text, text_ratio = self.check_text_ratio(image_path, threshold=0.30)
        scores['text_ratio'] = text_ratio
        
        if not is_not_text:
            if text_ratio > 0.5:
                confidence_score -= 0.3
                rejection_reasons.append(f"文字占比过高 ({text_ratio:.2%})")
                print(f"    ✗ 文字占比: {text_ratio:.2%}")
            else:
                confidence_score -= 0.1
                print(f"    ⚠ 文字占比较高: {text_ratio:.2%}")
        else:
            print(f"    ✓ 文字占比: {text_ratio:.2%}")

        # 3) 人物性别检测（辅助，权重较低）
        print("  3. 检查人物性别...")
        gender_result, has_female, has_male = self.detect_person_gender(image_path)
        
        if has_female:
            confidence_score += 0.1
            print("    ✓ 检测到女性")
        elif has_male and not has_female:
            # 只有男性，轻微降低置信度
            confidence_score -= 0.1
            print("    ⚠ 只检测到男性")
        else:
            print("    - 未检测到人脸")

        # 4) 人物检测（辅助）
        print("  4. 检查人物存在...")
        has_person = self.detect_person(image_path)
        
        if has_person is not None:
            if has_person:
                confidence_score += 0.05
                print("    ✓ 检测到人物")
            else:
                # 没有人物但FashionCLIP认为是女装，可能是服装展示
                if is_fashion and predicted_label in self.women_fashion_labels:
                    print("    ⚠ 未检测到人物，但识别为女装展示")
                else:
                    confidence_score -= 0.1
                    print("    ⚠ 未检测到人物")

        # 综合决策
        scores['confidence'] = confidence_score
        
        # 决策阈值
        if confidence_score >= 0.5:
            print(f"  决定: ✓ 保留 (置信度: {confidence_score:.2f})")
            return True, [], scores
        elif confidence_score >= 0.3 and len(rejection_reasons) == 0:
            # 边界情况，如果没有明确的拒绝理由，仍保留
            print(f"  决定: ✓ 保留 (置信度较低: {confidence_score:.2f})")
            return True, [], scores
        else:
            if not rejection_reasons:
                rejection_reasons.append(f"置信度过低 ({confidence_score:.2f})")
            print(f"  决定: ✗ 拒绝 - 原因: {'; '.join(rejection_reasons)}")
            return False, rejection_reasons, scores

    def get_month_folders(self):
        """获取 data_raw 下所有有效的月份文件夹
        
        支持两种命名：
        1) YYYY-MM
        2) YYYY-MM-DD_to_YYYY-MM-DD
        """
        data_raw_path = "data_raw"
        
        if not os.path.exists(data_raw_path):
            print(f"✗ data_raw 文件夹不存在")
            return []
        
        # 获取所有月份文件夹
        month_folders = []
        for folder in os.listdir(data_raw_path):
            folder_path = os.path.join(data_raw_path, folder)
            if not os.path.isdir(folder_path):
                continue

            folder_date_key = None

            # 格式1：YYYY-MM
            try:
                folder_date_key = datetime.strptime(folder, "%Y-%m")
            except ValueError:
                # 格式2：YYYY-MM-DD_to_YYYY-MM-DD
                if "_to_" in folder:
                    start = folder.split("_to_")[0]
                    try:
                        folder_date_key = datetime.strptime(start, "%Y-%m-%d")
                    except ValueError:
                        pass

            if folder_date_key:
                month_folders.append((folder_date_key, folder))
        
        if not month_folders:
            print(f"✗ data_raw 中没有找到有效的月份文件夹")
            return []
        
        # 按日期排序（新到旧）
        month_folders.sort(key=lambda x: x[0], reverse=True)
        month_folders = [folder for _, folder in month_folders]
        
        print(f"✔ 找到 {len(month_folders)} 个月份文件夹: {', '.join(month_folders)}")
        return month_folders

    def check_if_processed(self, month_folder):
        """检查某个月份是否已经被处理过"""
        clean_month_path = os.path.join(self.clean_folder, month_folder)
        rejected_month_path = os.path.join(self.rejected_folder, month_folder)
        
        if os.path.exists(clean_month_path) and os.path.exists(rejected_month_path):
            has_clean_content = bool(os.listdir(clean_month_path)) if os.path.exists(clean_month_path) else False
            has_rejected_content = len([d for d in os.listdir(rejected_month_path) if os.path.isdir(os.path.join(rejected_month_path, d))]) > 0 if os.path.exists(rejected_month_path) else False
            
            if has_clean_content or has_rejected_content:
                return True
        
        return False

    def process_month_folder(self, month_folder):
        """处理单个月份文件夹"""
        input_folder = os.path.join("data_raw", month_folder)
        
        if not os.path.exists(input_folder):
            print(f"输入文件夹不存在: {input_folder}")
            return None

        print(f"\n{'=' * 80}")
        print(f"开始处理月份: {month_folder}")
        print(f"输入文件夹: {input_folder}")
        
        # 创建输出文件夹
        clean_month_path = os.path.join(self.clean_folder, month_folder)
        rejected_month_path = os.path.join(self.rejected_folder, month_folder)
        
        if not os.path.exists(clean_month_path):
            os.makedirs(clean_month_path)
            print(f"✔ 创建清理文件夹: {clean_month_path}")
        
        if not os.path.exists(rejected_month_path):
            os.makedirs(rejected_month_path)
            print(f"✔ 创建拒绝文件夹: {rejected_month_path}")
        
        print(f"{'=' * 80}")

        stats = {
            'month': month_folder,
            'total': 0,
            'kept': 0,
            'rejected': 0,
            'rejection_reasons': {},
            'keywords_processed': []
        }

        # 遍历所有关键词文件夹
        for keyword_folder in os.listdir(input_folder):
            keyword_path = os.path.join(input_folder, keyword_folder)
            if not os.path.isdir(keyword_path):
                continue

            print(f"\n处理关键词文件夹: {keyword_folder}")
            stats['keywords_processed'].append(keyword_folder)

            # 创建对应的拒绝文件夹
            rejected_keyword_path = os.path.join(rejected_month_path, keyword_folder)
            if not os.path.exists(rejected_keyword_path):
                os.makedirs(rejected_keyword_path)

            # 处理该文件夹下的所有图片
            image_files = [
                f for f in os.listdir(keyword_path)
                if f.lower().endswith(('.jpg', '.jpeg', '.png', '.gif', '.webp'))
            ]

            folder_kept = 0
            folder_rejected = 0

            for image_file in image_files:
                image_path = os.path.join(keyword_path, image_file)
                stats['total'] += 1

                try:
                    is_valid, reasons, scores = self.is_valid_fashion_image(image_path)

                    if is_valid:
                        # 保留的图片
                        clean_filename = f"{keyword_folder}_{image_file}"
                        shutil.copy2(image_path, os.path.join(clean_month_path, clean_filename))
                        stats['kept'] += 1
                        folder_kept += 1
                    else:
                        # 拒绝的图片
                        shutil.copy2(image_path, os.path.join(rejected_keyword_path, image_file))
                        stats['rejected'] += 1
                        folder_rejected += 1

                        for reason in reasons:
                            stats['rejection_reasons'][reason] = stats['rejection_reasons'].get(reason, 0) + 1

                except Exception as e:
                    print(f"  处理图片出错 {image_file}: {e}")
                    try:
                        shutil.copy2(image_path, os.path.join(rejected_keyword_path, image_file))
                    except:
                        pass
                    stats['rejected'] += 1
                    folder_rejected += 1
                    stats['rejection_reasons']['处理出错'] = stats['rejection_reasons'].get('处理出错', 0) + 1

            print(f"  文件夹统计 - 保留: {folder_kept}, 拒绝: {folder_rejected}")

        return stats

    def run(self):
        """运行预处理流程"""
        print("\n=== 女装图片数据清洗工具（FashionCLIP版）===")
        print("功能：")
        print("  1. 使用专业的FashionCLIP模型进行女装识别")
        print("  2. 从 data_raw 读取所有月份数据")
        print("  3. 智能跳过已处理的月份")
        print("  4. 清理后图片存入 image_clean/年份-月份/")
        print("  5. 被拒绝图片存入 rejected_images/年份-月份/关键词/")

        # 获取所有月份文件夹
        month_folders = self.get_month_folders()
        if not month_folders:
            print("\n✗ 无法找到有效的数据文件夹")
            return

        # 确定需要处理的月份
        months_to_process = []
        for month in month_folders:
            if self.check_if_processed(month):
                print(f"⏭ 跳过已处理的月份: {month}")
            else:
                months_to_process.append(month)
        
        if not months_to_process:
            print("\n✔ 所有月份都已处理完成，无需重复处理")
            print(f"已处理的月份: {', '.join(month_folders)}")
            self.show_existing_stats(month_folders)
            return
        
        print(f"\n需要处理的月份: {', '.join(months_to_process)}")
        
        # 处理每个需要处理的月份
        all_stats = []
        for month in months_to_process:
            stats = self.process_month_folder(month)
            if stats:
                all_stats.append(stats)
        
        # 打印统计信息
        if all_stats:
            self.print_statistics(all_stats)

    def show_existing_stats(self, months):
        """显示已处理月份的统计信息"""
        print(f"\n{'=' * 80}")
        print("已处理数据统计：")
        print(f"{'=' * 80}")
        
        total_clean = 0
        total_rejected = 0
        
        for month in months:
            clean_month_path = os.path.join(self.clean_folder, month)
            rejected_month_path = os.path.join(self.rejected_folder, month)
            
            if os.path.exists(clean_month_path):
                clean_count = len([f for f in os.listdir(clean_month_path) 
                                 if os.path.isfile(os.path.join(clean_month_path, f))])
                total_clean += clean_count
            else:
                clean_count = 0
            
            if os.path.exists(rejected_month_path):
                rejected_count = 0
                for keyword_folder in os.listdir(rejected_month_path):
                    keyword_path = os.path.join(rejected_month_path, keyword_folder)
                    if os.path.isdir(keyword_path):
                        rejected_count += len([f for f in os.listdir(keyword_path) 
                                             if os.path.isfile(os.path.join(keyword_path, f))])
                total_rejected += rejected_count
            else:
                rejected_count = 0
            
            print(f"\n{month}:")
            print(f"  ✓ 保留图片: {clean_count}")
            print(f"  ✗ 拒绝图片: {rejected_count}")
        
        print(f"\n总计:")
        print(f"  ✓ 总保留图片: {total_clean}")
        print(f"  ✗ 总拒绝图片: {total_rejected}")
        print(f"  保留率: {total_clean / max(total_clean + total_rejected, 1) * 100:.1f}%")

    def print_statistics(self, all_stats):
        """打印统计信息"""
        print(f"\n{'=' * 80}")
        print("=== 数据清洗完成 ===")
        print(f"{'=' * 80}")

        total_processed = 0
        total_kept = 0
        total_rejected = 0
        all_rejection_reasons = {}

        for stats in all_stats:
            month = stats['month']
            print(f"\n{month} 处理统计:")
            print(f"  总处理数: {stats['total']}")
            print(f"  保留数: {stats['kept']} ({stats['kept'] / max(stats['total'], 1) * 100:.1f}%)")
            print(f"  拒绝数: {stats['rejected']} ({stats['rejected'] / max(stats['total'], 1) * 100:.1f}%)")
            print(f"  处理的关键词数: {len(stats['keywords_processed'])}")

            total_processed += stats['total']
            total_kept += stats['kept']
            total_rejected += stats['rejected']

            for reason, count in stats['rejection_reasons'].items():
                all_rejection_reasons[reason] = all_rejection_reasons.get(reason, 0) + count

        print(f"\n总体统计:")
        print(f"  处理月份数: {len(all_stats)}")
        print(f"  总处理图片数: {total_processed}")
        print(f"  总保留数: {total_kept} ({total_kept / max(total_processed, 1) * 100:.1f}%)")
        print(f"  总拒绝数: {total_rejected} ({total_rejected / max(total_processed, 1) * 100:.1f}%)")

        if all_rejection_reasons:
            print(f"\n拒绝原因分布:")
            for reason, count in sorted(all_rejection_reasons.items(), key=lambda x: x[1], reverse=True):
                percentage = count / max(total_rejected, 1) * 100
                print(f"  - {reason}: {count}次 ({percentage:.1f}%)")

        print(f"\n输出文件夹说明:")
        print(f"  ✓ 清洗后的图片: {self.clean_folder}/年份-月份/")
        print(f"  ✗ 被拒绝的图片: {self.rejected_folder}/年份-月份/关键词/")


def main():
    """主函数"""
    print("=== 女装图片数据预处理工具（FashionCLIP版）===")
    print("功能: 使用专业的FashionCLIP模型进行精准的女装图片识别")
    print("优势: FashionCLIP是专门为时尚行业训练的模型，识别准确率更高")

    # 1) 检查/安装依赖
    try:
        install_requirements()
    except Exception as e:
        print(f"依赖安装失败: {e}")
        print("请手动安装以下包:")
        print("pip install fashion-clip torch torchvision transformers")
        print("可选包（用于辅助检测）:")
        print("pip install opencv-python pillow numpy easyocr deepface")
        return

    # 2) 运行清洗流程
    try:
        preprocessor = FashionImagePreprocessor()
        preprocessor.run()

        print("\n✔ 数据预处理完成!")
        print("\n使用说明:")
        print("1. FashionCLIP提供更准确的女装识别")
        print("2. 初次运行会处理 data_raw 中所有月份数据")
        print("3. 后续运行会自动跳过已处理的月份")
        print("4. 清理后的图片在 image_clean/年份-月份/")
        print("5. 被拒绝的图片在 rejected_images/年份-月份/关键词/")
        print("\n建议手动抽查一些图片，确认分类结果是否符合预期")

    except Exception as e:
        print(f"\n✗ 处理过程中出错: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
