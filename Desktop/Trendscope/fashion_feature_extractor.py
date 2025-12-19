# -*- coding: utf-8 -*-
"""
特征提取主模块
整合所有子模块，对每张图片生成完整的结构化标签
"""

import os
import json
import glob
from datetime import datetime
from PIL import Image
import numpy as np
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

from config import (
    DEVICE, IMAGE_CLEAN_ROOT, IMAGE_TAGS_ROOT,
    ALL_GARMENT_CATEGORIES, CATEGORY_PROMPTS, CATEGORY_CONFIDENCE_THRESHOLD,
    ALL_STYLE_LABELS, STYLE_PROMPTS, STYLE_CONFIDENCE_THRESHOLD,
    MAX_STYLES_PER_IMAGE, PROGRESS_LOG_INTERVAL,
    get_month_folders, parse_month_string, format_month_string, ensure_dirs
)
from human_parser import HumanParser
from color_analyzer import ColorAnalyzer


class FashionFeatureExtractor:
    """
    时尚特征提取器
    对每张图片生成完整的结构化标签
    """
    
    def __init__(self):
        print("=" * 60)
        print("正在初始化时尚特征提取器...")
        print("=" * 60)
        
        self.device = DEVICE
        
        # 确保输出目录存在
        ensure_dirs()
        
        # 初始化子模块
        self.human_parser = HumanParser()
        self.color_analyzer = ColorAnalyzer()
        
        # 初始化CLIP模型（用于种类和版型分类）
        self._load_clip_model()
        
        print("=" * 60)
        print("✔ 时尚特征提取器初始化完成")
        print("=" * 60 + "\n")
    
    def _load_clip_model(self):
        """加载CLIP模型"""
        print("加载 CLIP 模型...")
        
        try:
            # 尝试使用FashionCLIP
            try:
                from fashion_clip.fashion_clip import FashionCLIP
                self.fclip = FashionCLIP('fashion-clip')
                self.clip_method = "fashion_clip"
                print("✔ FashionCLIP 模型加载成功")
                return
            except Exception as e:
                print(f"⚠ FashionCLIP 加载失败: {e}")
            
            # 备用：使用HuggingFace的CLIP
            from transformers import CLIPProcessor, CLIPModel
            import torch
            
            model_name = "openai/clip-vit-base-patch32"
            self.clip_processor = CLIPProcessor.from_pretrained(model_name)
            self.clip_model = CLIPModel.from_pretrained(model_name)
            self.clip_model.to(self.device)
            self.clip_model.eval()
            self.clip_method = "huggingface_clip"
            self.fclip = None
            print(f"✔ CLIP 模型加载成功 ({model_name})")
            
        except Exception as e:
            print(f"⚠ CLIP 模型加载失败: {e}")
            self.fclip = None
            self.clip_model = None
            self.clip_method = None
    
    def _clip_classify(self, image, text_prompts, return_scores=False):
        """
        使用CLIP进行零样本分类
        
        Args:
            image: PIL.Image
            text_prompts: list of str
            return_scores: 是否返回所有分数
            
        Returns:
            如果return_scores=False: (best_label, confidence)
            如果return_scores=True: list of (label, score)
        """
        try:
            import torch
            
            if self.clip_method == "fashion_clip" and self.fclip is not None:
                # 使用FashionCLIP
                image_embeddings = self.fclip.encode_images([image], batch_size=1)
                text_embeddings = self.fclip.encode_text(text_prompts, batch_size=len(text_prompts))
                
                # 计算相似度
                image_embeddings = image_embeddings / np.linalg.norm(image_embeddings, axis=1, keepdims=True)
                text_embeddings = text_embeddings / np.linalg.norm(text_embeddings, axis=1, keepdims=True)
                similarities = (image_embeddings @ text_embeddings.T)[0]
                
                # softmax归一化
                exp_sim = np.exp(similarities - similarities.max())
                probs = exp_sim / exp_sim.sum()
                
            elif self.clip_method == "huggingface_clip" and self.clip_model is not None:
                # 使用HuggingFace CLIP
                inputs = self.clip_processor(
                    text=text_prompts,
                    images=image,
                    return_tensors="pt",
                    padding=True
                )
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                
                with torch.no_grad():
                    outputs = self.clip_model(**inputs)
                    logits_per_image = outputs.logits_per_image
                    probs = logits_per_image.softmax(dim=1)[0].cpu().numpy()
            else:
                # 没有可用的CLIP模型
                if return_scores:
                    return [(prompt, 0.0) for prompt in text_prompts]
                return None, 0.0
            
            if return_scores:
                return [(text_prompts[i], float(probs[i])) for i in range(len(text_prompts))]
            else:
                best_idx = probs.argmax()
                return text_prompts[best_idx], float(probs[best_idx])
                
        except Exception as e:
            print(f"CLIP分类出错: {e}")
            if return_scores:
                return [(prompt, 0.0) for prompt in text_prompts]
            return None, 0.0
    
    def classify_category(self, image, mask=None):
        """
        使用CLIP进行服装种类分类
        
        Args:
            image: PIL.Image 或图片路径
            mask: 可选的服装区域mask
            
        Returns:
            tuple: (category, confidence)
        """
        try:
            # 加载图片
            if isinstance(image, str):
                image = Image.open(image).convert('RGB')
            
            # 如果有mask，提取区域
            if mask is not None:
                image = self._apply_mask_to_image(image, mask)
            
            # 构建prompts
            prompts = [CATEGORY_PROMPTS[cat] for cat in ALL_GARMENT_CATEGORIES]
            
            # CLIP分类
            scores = self._clip_classify(image, prompts, return_scores=True)
            
            # 找到最高分
            best_score = 0
            best_category = "other_apparel"
            
            for i, (prompt, score) in enumerate(scores):
                cat = ALL_GARMENT_CATEGORIES[i]
                if score > best_score:
                    best_score = score
                    best_category = cat
                
            if best_score < 0.5:  # 调试：打印低置信度的情况
                print(f"  [DEBUG] 最高分类: {best_category} = {best_score:.3f}")
            
            # 应用置信度阈值
            if best_score < CATEGORY_CONFIDENCE_THRESHOLD:
                best_category = "other_apparel"
            
            return best_category, best_score
            
        except Exception as e:
            print(f"种类分类出错: {e}")
            return "other_apparel", 0.0
    
    def classify_styles(self, image, mask=None):
        """
        使用CLIP进行版型多标签识别
        
        Args:
            image: PIL.Image 或图片路径
            mask: 可选的服装区域mask
            
        Returns:
            list: 版型标签列表
        """
        try:
            # 加载图片
            if isinstance(image, str):
                image = Image.open(image).convert('RGB')
            
            # 如果有mask，提取区域
            if mask is not None:
                image = self._apply_mask_to_image(image, mask)
            
            # 构建prompts
            prompts = [STYLE_PROMPTS[style] for style in ALL_STYLE_LABELS]
            
            # CLIP分类
            scores = self._clip_classify(image, prompts, return_scores=True)
            
            # 选择高于阈值的标签
            selected_styles = []
            for i, (prompt, score) in enumerate(scores):
                style = ALL_STYLE_LABELS[i]
                if score >= STYLE_CONFIDENCE_THRESHOLD:
                    selected_styles.append((style, score))
            
            # 按分数排序并限制数量
            selected_styles.sort(key=lambda x: x[1], reverse=True)
            selected_styles = selected_styles[:MAX_STYLES_PER_IMAGE]
            
            return [s[0] for s in selected_styles]
            
        except Exception as e:
            print(f"版型分类出错: {e}")
            return []
    
    def _apply_mask_to_image(self, image, mask):
        """
        应用mask到图像，非mask区域填充白色
        
        Args:
            image: PIL.Image
            mask: numpy array
            
        Returns:
            PIL.Image
        """
        try:
            img_array = np.array(image)
            
            # 确保mask尺寸匹配
            if mask.shape[:2] != img_array.shape[:2]:
                mask_img = Image.fromarray((mask * 255).astype(np.uint8))
                mask_img = mask_img.resize((img_array.shape[1], img_array.shape[0]), Image.NEAREST)
                mask = np.array(mask_img) > 127
            
            # 创建白色背景
            white_bg = np.ones_like(img_array) * 255
            
            # 应用mask
            mask_3d = np.stack([mask] * 3, axis=-1)
            result = np.where(mask_3d, img_array, white_bg)
            
            return Image.fromarray(result.astype(np.uint8))
        except Exception as e:
            print(f"应用mask失败: {e}")
            return image
    
    def process_single_image(self, image_path, month_str):
        """
        处理单张图片，返回完整的标签字典
        
        Args:
            image_path: 图片路径
            month_str: 月份字符串 (YYYY-MM)
            
        Returns:
            dict: 图片标签字典
        """
        # 解析月份
        try:
            year, month = parse_month_string(month_str)
        except:
            year, month = 0, 0
        
        # 初始化结果
        image_id = os.path.basename(image_path)
        result = {
            'image_id': image_id,
            'image_path': image_path,
            'month': month_str,
            'src_year': year,
            'src_month': month,
            'primary_color': 'other_color',
            'colors': ['other_color'],
            'is_multicolor': False,
            'main_category': 'other_apparel',
            'styles': [],
            'segmentation_quality': 'failed',
            'discard_flag': False,
            'discard_reason': None,
            'created_at': datetime.now().isoformat()
        }
        
        try:
            # 1. 人体检测与服装分割
            parse_result = self.human_parser.process(image_path)
            
            result['segmentation_quality'] = parse_result['segmentation_quality']
            result['discard_flag'] = parse_result['discard_flag']
            result['discard_reason'] = parse_result['discard_reason']
            
            # 如果标记为丢弃，直接返回
            if result['discard_flag']:
                return result
            
            # 获取主服装mask
            main_mask = parse_result['main_garment_mask']
            
            if main_mask is None:
                result['discard_flag'] = True
                result['discard_reason'] = 'no_garment_mask'
                return result
            
            # 2. 颜色分析
            image = Image.open(image_path).convert('RGB')
            color_result = self.color_analyzer.analyze(image, main_mask)
            
            result['primary_color'] = color_result['primary_color']
            result['colors'] = color_result['colors']
            result['is_multicolor'] = color_result['is_multicolor']
            
            # 3. 服装种类分类
            category, cat_conf = self.classify_category(image, main_mask)
            result['main_category'] = category
            
            # 4. 版型多标签识别
            styles = self.classify_styles(image, main_mask)
            result['styles'] = styles
            
            return result
            
        except Exception as e:
            result['discard_flag'] = True
            result['discard_reason'] = f'exception: {str(e)}'
            return result
    
    def load_progress(self, month_str):
        """
        加载断点续传进度
        
        Args:
            month_str: 月份字符串
            
        Returns:
            tuple: (已处理的image_tags, 已处理的image_id集合)
        """
        tags_file = os.path.join(IMAGE_TAGS_ROOT, f"image_tags_{month_str}.json")
        
        if os.path.exists(tags_file):
            try:
                with open(tags_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                
                existing_tags = data.get('images', [])
                processed_ids = set(tag['image_id'] for tag in existing_tags)
                
                print(f"✔ 发现已有进度: {len(processed_ids)} 张图片已处理")
                return existing_tags, processed_ids
            except Exception as e:
                print(f"⚠ 读取进度文件失败: {e}")
        
        return [], set()
    
    def save_progress(self, month_str, image_tags, is_final=False):
        """
        保存当前进度
        
        Args:
            month_str: 月份字符串
            image_tags: 图片标签列表
            is_final: 是否为最终保存
        """
        tags_file = os.path.join(IMAGE_TAGS_ROOT, f"image_tags_{month_str}.json")
        
        # 统计有效样本数
        valid_count = sum(
            1 for tag in image_tags
            if not tag['discard_flag']
            and tag['segmentation_quality'] != 'failed'
            and tag['primary_color'] != 'other_color'
            and tag['main_category'] != 'other_apparel'
        )
        
        data = {
            'month': month_str,
            'processed_count': len(image_tags),
            'valid_count': valid_count,
            'last_updated': datetime.now().isoformat(),
            'is_complete': is_final,
            'images': image_tags
        }
        
        try:
            with open(tags_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            
            if is_final:
                print(f"✔ 标签数据已保存: {tags_file}")
                print(f"  总处理数: {len(image_tags)}, 有效样本数: {valid_count}")
        except Exception as e:
            print(f"⚠ 保存进度失败: {e}")
    
    def process_month(self, month_str, force_reprocess=False):
        """
        处理指定月份的所有图片
        
        Args:
            month_str: 月份字符串 (YYYY-MM)
            force_reprocess: 是否强制重新处理
            
        Returns:
            dict: 处理统计信息
        """
        print(f"\n{'=' * 60}")
        print(f"开始处理月份: {month_str}")
        print(f"{'=' * 60}")
        
        # 构建输入路径
        month_folder = os.path.join(IMAGE_CLEAN_ROOT, month_str)
        
        if not os.path.exists(month_folder):
            print(f"⚠ 月份文件夹不存在: {month_folder}")
            return None
        
        # 获取所有图片
        image_extensions = ['*.jpg', '*.jpeg', '*.png', '*.webp']
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(month_folder, ext)))
        
        if not image_files:
            print(f"⚠ 未找到图片文件")
            return None
        
        print(f"找到 {len(image_files)} 张图片")
        
        # 加载已有进度（断点续传）
        if force_reprocess:
            existing_tags = []
            processed_ids = set()
            print("强制重新处理，忽略已有进度")
        else:
            existing_tags, processed_ids = self.load_progress(month_str)
        
        # 过滤出需要处理的图片
        images_to_process = [
            f for f in image_files 
            if os.path.basename(f) not in processed_ids
        ]
        
        if not images_to_process:
            print("所有图片已处理完成")
            return {
                'month': month_str,
                'total': len(image_files),
                'processed': len(existing_tags),
                'skipped': len(image_files),
                'new_processed': 0
            }
        
        print(f"需要处理: {len(images_to_process)} 张 (跳过已处理: {len(processed_ids)} 张)")
        
        # 处理图片
        new_tags = []
        
        for i, image_path in enumerate(tqdm(images_to_process, desc="处理进度")):
            try:
                tag = self.process_single_image(image_path, month_str)
                new_tags.append(tag)
                
                # 定期保存进度
                if (i + 1) % PROGRESS_LOG_INTERVAL == 0:
                    all_tags = existing_tags + new_tags
                    self.save_progress(month_str, all_tags, is_final=False)
                    
            except Exception as e:
                print(f"\n处理图片出错 {image_path}: {e}")
                # 记录失败的图片
                error_tag = {
                    'image_id': os.path.basename(image_path),
                    'image_path': image_path,
                    'month': month_str,
                    'discard_flag': True,
                    'discard_reason': f'processing_error: {str(e)}',
                    'created_at': datetime.now().isoformat()
                }
                new_tags.append(error_tag)
        
        # 合并并保存最终结果
        all_tags = existing_tags + new_tags
        self.save_progress(month_str, all_tags, is_final=True)
        
        # 统计
        stats = {
            'month': month_str,
            'total': len(image_files),
            'processed': len(all_tags),
            'skipped': len(processed_ids),
            'new_processed': len(new_tags)
        }
        
        # 打印详细统计
        self._print_month_stats(all_tags, stats)
        
        return stats
    
    def _print_month_stats(self, tags, stats):
        """打印月份处理统计"""
        # 统计各种情况
        discard_reasons = {}
        color_dist = {}
        category_dist = {}
        valid_count = 0
        
        for tag in tags:
            if tag.get('discard_flag'):
                reason = tag.get('discard_reason', 'unknown')
                discard_reasons[reason] = discard_reasons.get(reason, 0) + 1
            else:
                color = tag.get('primary_color', 'other_color')
                category = tag.get('main_category', 'other_apparel')
                
                color_dist[color] = color_dist.get(color, 0) + 1
                category_dist[category] = category_dist.get(category, 0) + 1
                
                # 统计有效样本
                if (tag.get('segmentation_quality') != 'failed' 
                    and color != 'other_color' 
                    and category != 'other_apparel'):
                    valid_count += 1
        
        print(f"\n{'─' * 40}")
        print(f"月份 {stats['month']} 处理完成")
        print(f"{'─' * 40}")
        print(f"总图片数: {stats['total']}")
        print(f"本次新处理: {stats['new_processed']}")
        print(f"有效样本数: {valid_count}")
        
        if discard_reasons:
            print(f"\n丢弃原因分布:")
            for reason, count in sorted(discard_reasons.items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"  - {reason}: {count}")
        
        if color_dist:
            print(f"\n颜色分布 (Top 5):")
            for color, count in sorted(color_dist.items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"  - {color}: {count}")
        
        if category_dist:
            print(f"\n种类分布 (Top 5):")
            for cat, count in sorted(category_dist.items(), key=lambda x: x[1], reverse=True)[:5]:
                print(f"  - {cat}: {count}")


def run_fashion_feature_extractor(month_list=None, force_reprocess=False):
    """
    运行特征提取的对外接口函数
    
    Args:
        month_list: 需要处理的月份列表，如 ["2025-03", "2025-04"]
                   如果为None，则处理所有未处理的月份
        force_reprocess: 是否强制重新处理
        
    Returns:
        list: 各月份的处理统计
    """
    # 初始化提取器
    extractor = FashionFeatureExtractor()
    
    # 确定要处理的月份
    if month_list is None:
        # 获取所有月份
        all_months = get_month_folders()
        if not all_months:
            print("未找到任何月份数据")
            return []
        month_list = all_months
    
    print(f"\n将处理以下月份: {', '.join(month_list)}")
    
    # 处理每个月份
    all_stats = []
    for month in month_list:
        try:
            stats = extractor.process_month(month, force_reprocess=force_reprocess)
            if stats:
                all_stats.append(stats)
        except Exception as e:
            print(f"处理月份 {month} 时出错: {e}")
            import traceback
            traceback.print_exc()
    
    # 打印总结
    if all_stats:
        print(f"\n{'=' * 60}")
        print("所有月份处理完成")
        print(f"{'=' * 60}")
        total_processed = sum(s['processed'] for s in all_stats)
        total_new = sum(s['new_processed'] for s in all_stats)
        print(f"处理月份数: {len(all_stats)}")
        print(f"总处理图片: {total_processed}")
        print(f"本次新处理: {total_new}")
    
    return all_stats


if __name__ == "__main__":
    # 测试运行
    run_fashion_feature_extractor()