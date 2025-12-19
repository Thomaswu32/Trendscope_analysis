# -*- coding: utf-8 -*-
"""
人体检测与服装分割模块
负责人体检测、多主体过滤、服装语义分割
"""

import os
import numpy as np
from PIL import Image
import warnings
warnings.filterwarnings('ignore')

from config import (
    DEVICE, MODEL_CACHE_DIR, GARMENT_LABEL_IDS, 
    SCHP_LABEL_MAP, MULTI_FEMALE_THRESHOLD
)


class HumanParser:
    """
    人体检测与服装分割器
    使用YOLO进行人体检测，SCHP进行服装语义分割
    """
    
    def __init__(self):
        print("正在初始化人体解析器...")
        
        self.device = DEVICE
        print(f"使用设备: {self.device}")
        
        # 加载模型
        self._load_yolo_model()
        self._load_parsing_model()
        
        # 可选：加载性别检测模型
        self._load_gender_detector()
        
        print("✔ 人体解析器初始化完成\n")
    
    def _load_yolo_model(self):
        """加载YOLO人体检测模型"""
        print("加载 YOLO 人体检测模型...")
        try:
            import torch
            self.yolo_model = torch.hub.load(
                'ultralytics/yolov5', 
                'yolov5s',
                pretrained=True,
                trust_repo=True
            )
            self.yolo_model.to(self.device)
            self.yolo_model.eval()
            # 只检测person类别（COCO类别ID=0）
            self.yolo_model.classes = [0]
            print("✔ YOLO 模型加载成功")
        except Exception as e:
            print(f"⚠ YOLO 模型加载失败: {e}")
            self.yolo_model = None
    
    def _load_parsing_model(self):
        """加载人体解析/服装分割模型"""
        print("加载服装分割模型...")
        
        # 尝试多种方案
        self.parsing_model = None
        self.parsing_method = None
        
        # 方案1: 尝试使用 transformers 的 SegFormer
        try:
            from transformers import SegformerImageProcessor, SegformerForSemanticSegmentation
            import torch
            
            # 使用 mattmdjaga/segformer_b2_clothes 模型
            # 这是一个专门针对服装分割训练的模型
            model_name = "mattmdjaga/segformer_b2_clothes"
            
            self.parsing_processor = SegformerImageProcessor.from_pretrained(model_name)
            self.parsing_model = SegformerForSemanticSegmentation.from_pretrained(model_name)
            self.parsing_model.to(self.device)
            self.parsing_model.eval()
            self.parsing_method = "segformer_clothes"
            
            # segformer_b2_clothes 的标签映射
            # 0: Background, 1: Hat, 2: Hair, 3: Sunglasses, 4: Upper-clothes,
            # 5: Skirt, 6: Pants, 7: Dress, 8: Belt, 9: Left-shoe, 10: Right-shoe,
            # 11: Face, 12: Left-leg, 13: Right-leg, 14: Left-arm, 15: Right-arm,
            # 16: Bag, 17: Scarf
            self.segformer_garment_ids = [4, 5, 6, 7]  # Upper-clothes, Skirt, Pants, Dress
            
            print(f"✔ SegFormer 服装分割模型加载成功 ({model_name})")
            return
        except Exception as e:
            print(f"⚠ SegFormer 模型加载失败: {e}")
        
        # 方案2: 使用通用语义分割模型
        try:
            from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
            import torch
            
            model_name = "nvidia/segformer-b0-finetuned-ade-512-512"
            
            self.parsing_processor = AutoImageProcessor.from_pretrained(model_name)
            self.parsing_model = AutoModelForSemanticSegmentation.from_pretrained(model_name)
            self.parsing_model.to(self.device)
            self.parsing_model.eval()
            self.parsing_method = "segformer_ade"
            
            # ADE20K 中与人/服装相关的类别
            self.ade_person_ids = [12]  # person
            
            print(f"✔ 通用 SegFormer 模型加载成功 ({model_name})")
            return
        except Exception as e:
            print(f"⚠ 通用 SegFormer 模型加载失败: {e}")
        
        # 方案3: 降级到仅使用YOLO边界框
        print("⚠ 将使用降级方案：基于YOLO边界框进行裁剪")
        self.parsing_method = "yolo_bbox_fallback"
    
    def _load_gender_detector(self):
        """加载性别检测模型（可选）"""
        print("加载性别检测模型（可选）...")
        self.gender_detector = None
        
        try:
            from deepface import DeepFace
            self.DeepFace = DeepFace
            # 预热模型
            print("✔ DeepFace 性别检测模型加载成功")
        except Exception as e:
            print(f"⚠ DeepFace 未加载，将跳过性别检测: {e}")
            self.DeepFace = None
    
    def detect_persons(self, image):
        """
        检测图片中的人体
        
        Args:
            image: PIL.Image 或 numpy array
            
        Returns:
            list: 人体边界框列表 [(x1, y1, x2, y2, confidence), ...]
        """
        if self.yolo_model is None:
            return []
        
        try:
            # YOLO推理
            results = self.yolo_model(image)
            
            # 提取检测结果
            detections = []
            for *box, conf, cls in results.xyxy[0].cpu().numpy():
                if int(cls) == 0:  # person class
                    x1, y1, x2, y2 = map(int, box)
                    detections.append((x1, y1, x2, y2, float(conf)))
            
            return detections
        except Exception as e:
            print(f"人体检测出错: {e}")
            return []
    
    def count_females(self, image, person_boxes=None):
        """
        统计图片中的女性主体数量
        
        Args:
            image: PIL.Image
            person_boxes: 可选的人体边界框列表
            
        Returns:
            int: 女性数量（如果无法检测则返回-1）
        """
        if self.DeepFace is None:
            return -1  # 无法检测
        
        try:
            # 转换为numpy数组
            if isinstance(image, Image.Image):
                img_array = np.array(image)
            else:
                img_array = image
            
            # 使用DeepFace分析
            analyses = self.DeepFace.analyze(
                img_array,
                actions=['gender'],
                enforce_detection=False,
                silent=True
            )
            
            # 统计女性数量
            female_count = 0
            if isinstance(analyses, list):
                for analysis in analyses:
                    if analysis.get('dominant_gender') == 'Woman':
                        female_count += 1
            elif isinstance(analyses, dict):
                if analyses.get('dominant_gender') == 'Woman':
                    female_count = 1
            
            return female_count
        except Exception as e:
            # DeepFace可能会报错，返回-1表示无法确定
            return -1
    
    def parse_garments(self, image):
        """
        对图片进行服装语义分割
        
        Args:
            image: PIL.Image
            
        Returns:
            dict: {
                'segmentation_map': numpy array (H, W) 分割图，
                'garment_masks': dict {label_id: mask},
                'quality': 'ok' / 'low' / 'failed'
            }
        """
        if self.parsing_model is None:
            return self._fallback_segmentation(image)
        
        try:
            import torch
            
            # 预处理图像
            inputs = self.parsing_processor(images=image, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            
            # 推理
            with torch.no_grad():
                outputs = self.parsing_model(**inputs)
            
            # 获取分割图
            logits = outputs.logits
            
            # 上采样到原始图像大小
            upsampled_logits = torch.nn.functional.interpolate(
                logits,
                size=image.size[::-1],  # (height, width)
                mode="bilinear",
                align_corners=False,
            )
            
            # 获取预测类别
            pred_seg = upsampled_logits.argmax(dim=1)[0].cpu().numpy()
            
            # 根据不同模型提取服装mask
            garment_masks = {}
            
            if self.parsing_method == "segformer_clothes":
                for label_id in self.segformer_garment_ids:
                    mask = (pred_seg == label_id).astype(np.uint8)
                    if mask.sum() > 0:
                        garment_masks[label_id] = mask
            elif self.parsing_method == "segformer_ade":
                # ADE20K模型，提取person区域
                for label_id in self.ade_person_ids:
                    mask = (pred_seg == label_id).astype(np.uint8)
                    if mask.sum() > 0:
                        garment_masks[label_id] = mask
            
            # 判断质量
            if len(garment_masks) == 0:
                quality = "failed"
            elif sum(m.sum() for m in garment_masks.values()) < 1000:  # 太小
                quality = "low"
            else:
                quality = "ok"
            
            return {
                'segmentation_map': pred_seg,
                'garment_masks': garment_masks,
                'quality': quality
            }
            
        except Exception as e:
            print(f"服装分割出错: {e}")
            return self._fallback_segmentation(image)
    
    def _fallback_segmentation(self, image):
        """降级分割方案：使用人体检测框"""
        try:
            # 检测人体
            detections = self.detect_persons(image)
            
            if len(detections) == 0:
                # 没有检测到人体，使用整张图
                w, h = image.size
                mask = np.ones((h, w), dtype=np.uint8)
                return {
                    'segmentation_map': mask,
                    'garment_masks': {0: mask},
                    'quality': 'failed'
                }
            
            # 使用最大的人体框
            largest_box = max(detections, key=lambda x: (x[2]-x[0]) * (x[3]-x[1]))
            x1, y1, x2, y2, _ = largest_box
            
            # 创建mask
            w, h = image.size
            mask = np.zeros((h, w), dtype=np.uint8)
            
            # 稍微缩小边界框以避免背景
            margin_x = int((x2 - x1) * 0.1)
            margin_y = int((y2 - y1) * 0.1)
            x1 = max(0, x1 + margin_x)
            y1 = max(0, y1 + margin_y)
            x2 = min(w, x2 - margin_x)
            y2 = min(h, y2 - margin_y)
            
            mask[y1:y2, x1:x2] = 1
            
            return {
                'segmentation_map': mask,
                'garment_masks': {0: mask},
                'quality': 'low'
            }
        except Exception as e:
            print(f"降级分割也失败: {e}")
            w, h = image.size
            mask = np.ones((h, w), dtype=np.uint8)
            return {
                'segmentation_map': mask,
                'garment_masks': {0: mask},
                'quality': 'failed'
            }
    
    def get_main_garment_mask(self, garment_masks):
        """
        选择面积最大的服装区域
        
        Args:
            garment_masks: dict {label_id: mask}
            
        Returns:
            tuple: (main_mask, label_id) 或 (None, None)
        """
        if not garment_masks:
            return None, None
        
        # 找面积最大的
        max_area = 0
        main_mask = None
        main_label = None
        
        for label_id, mask in garment_masks.items():
            area = mask.sum()
            if area > max_area:
                max_area = area
                main_mask = mask
                main_label = label_id
        
        return main_mask, main_label
    
    def process(self, image_path):
        """
        完整处理流程：检测→过滤→分割→返回结果
        
        Args:
            image_path: 图片路径
            
        Returns:
            dict: {
                'main_garment_mask': numpy array or None,
                'main_garment_label': int or None,
                'segmentation_quality': 'ok'/'low'/'failed',
                'discard_flag': bool,
                'discard_reason': str or None,
                'person_count': int,
                'female_count': int
            }
        """
        result = {
            'main_garment_mask': None,
            'main_garment_label': None,
            'segmentation_quality': 'failed',
            'discard_flag': False,
            'discard_reason': None,
            'person_count': 0,
            'female_count': -1
        }
        
        try:
            # 加载图片
            image = Image.open(image_path).convert('RGB')
            
            # 1. 人体检测
            detections = self.detect_persons(image)
            result['person_count'] = len(detections)
            
            # 检查是否检测到人体
            if len(detections) == 0:
                result['discard_flag'] = True
                result['discard_reason'] = "no_person_detected"
                # 尝试降级处理
                seg_result = self._fallback_segmentation(image)
                result['segmentation_quality'] = seg_result['quality']
                if seg_result['garment_masks']:
                    main_mask, main_label = self.get_main_garment_mask(seg_result['garment_masks'])
                    result['main_garment_mask'] = main_mask
                    result['main_garment_label'] = main_label
                return result
            
            # 2. 检测女性数量（可选）
            female_count = self.count_females(image)
            result['female_count'] = female_count
            
            # 如果检测到多个女性主体，标记丢弃
            if female_count >= MULTI_FEMALE_THRESHOLD:
                result['discard_flag'] = True
                result['discard_reason'] = "multi_female_subjects"
                return result
            
            # 如果检测到多个人体但无法确定性别，也标记
            if len(detections) >= MULTI_FEMALE_THRESHOLD and female_count == -1:
                # 保守处理：如果检测到多人但无法判断性别，仍然处理
                # 但记录警告
                pass
            
            # 3. 服装分割
            seg_result = self.parse_garments(image)
            result['segmentation_quality'] = seg_result['quality']
            
            # 4. 获取主服装区域
            main_mask, main_label = self.get_main_garment_mask(seg_result['garment_masks'])
            result['main_garment_mask'] = main_mask
            result['main_garment_label'] = main_label
            
            # 如果分割失败
            if main_mask is None or result['segmentation_quality'] == 'failed':
                result['discard_flag'] = True
                result['discard_reason'] = "segmentation_failed"
            
            return result
            
        except Exception as e:
            result['discard_flag'] = True
            result['discard_reason'] = f"exception: {str(e)}"
            return result
    
    def extract_masked_region(self, image_path, mask):
        """
        提取mask区域的图像
        
        Args:
            image_path: 图片路径
            mask: 二值mask
            
        Returns:
            PIL.Image: 裁剪后的图像（保持原始大小，非mask区域填充为白色）
        """
        try:
            image = Image.open(image_path).convert('RGB')
            img_array = np.array(image)
            
            # 创建白色背景
            white_bg = np.ones_like(img_array) * 255
            
            # 应用mask
            mask_3d = np.stack([mask] * 3, axis=-1)
            result = np.where(mask_3d, img_array, white_bg)
            
            return Image.fromarray(result.astype(np.uint8))
        except Exception as e:
            print(f"提取mask区域失败: {e}")
            return Image.open(image_path).convert('RGB')
    
    def get_masked_bbox(self, mask):
        """
        获取mask区域的边界框
        
        Args:
            mask: 二值mask
            
        Returns:
            tuple: (x1, y1, x2, y2) 或 None
        """
        if mask is None or mask.sum() == 0:
            return None
        
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        
        y1, y2 = np.where(rows)[0][[0, -1]]
        x1, x2 = np.where(cols)[0][[0, -1]]
        
        return (x1, y1, x2, y2)