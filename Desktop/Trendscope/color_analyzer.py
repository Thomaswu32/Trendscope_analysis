# -*- coding: utf-8 -*-
"""
颜色分析模块
对主服装区域进行颜色提取和分类
"""

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from collections import Counter
import colorsys
import warnings
warnings.filterwarnings('ignore')

from config import (
    BASE_COLORS, BASE_COLOR_LAB_CENTERS,
    COLOR_CONFIDENCE_THRESHOLD, COLOR_K_CLUSTERS,
    MULTICOLOR_RATIO_THRESHOLD, MULTICOLOR_DIFF_THRESHOLD
)


class ColorAnalyzer:
    """
    颜色分析器
    使用K-means聚类和Lab色彩空间进行颜色分析
    """
    
    def __init__(self):
        print("正在初始化颜色分析器...")
        
        # 预计算基础色在Lab空间中的中心点
        self.base_color_centers = BASE_COLOR_LAB_CENTERS.copy()
        
        # 创建基础色名称到索引的映射
        self.color_names = [c for c in BASE_COLORS if c != "other_color"]
        
        print(f"✔ 颜色分析器初始化完成（支持{len(self.color_names)}种基础色）\n")
    
    def rgb_to_lab(self, rgb):
        """
        RGB转Lab色彩空间
        
        Args:
            rgb: (R, G, B) 值，范围0-255
            
        Returns:
            tuple: (L, a, b) 值
        """
        # 先转换到XYZ
        r, g, b = [x / 255.0 for x in rgb]
        
        # sRGB to linear RGB
        r = ((r + 0.055) / 1.055) ** 2.4 if r > 0.04045 else r / 12.92
        g = ((g + 0.055) / 1.055) ** 2.4 if g > 0.04045 else g / 12.92
        b = ((b + 0.055) / 1.055) ** 2.4 if b > 0.04045 else b / 12.92
        
        # RGB to XYZ
        x = r * 0.4124564 + g * 0.3575761 + b * 0.1804375
        y = r * 0.2126729 + g * 0.7151522 + b * 0.0721750
        z = r * 0.0193339 + g * 0.1191920 + b * 0.9503041
        
        # XYZ to Lab (D65 illuminant)
        x /= 0.95047
        y /= 1.00000
        z /= 1.08883
        
        x = x ** (1/3) if x > 0.008856 else (7.787 * x) + (16 / 116)
        y = y ** (1/3) if y > 0.008856 else (7.787 * y) + (16 / 116)
        z = z ** (1/3) if z > 0.008856 else (7.787 * z) + (16 / 116)
        
        L = (116 * y) - 16
        a = 500 * (x - y)
        b_val = 200 * (y - z)
        
        return (L, a, b_val)
    
    def lab_distance(self, lab1, lab2):
        """
        计算两个Lab颜色之间的欧氏距离
        
        Args:
            lab1, lab2: (L, a, b) 元组
            
        Returns:
            float: 欧氏距离
        """
        return np.sqrt(sum((a - b) ** 2 for a, b in zip(lab1, lab2)))
    
    def map_to_base_color(self, lab_value):
        """
        将Lab颜色值映射到最近的基础色
        
        Args:
            lab_value: (L, a, b) 元组
            
        Returns:
            tuple: (color_name, confidence)
        """
        min_dist = float('inf')
        closest_color = None
        
        distances = {}
        
        for color_name, center in self.base_color_centers.items():
            dist = self.lab_distance(lab_value, center)
            distances[color_name] = dist
            if dist < min_dist:
                min_dist = dist
                closest_color = color_name
        
        # 计算置信度
        # 使用sigmoid函数将距离转换为置信度
        # 距离越小置信度越高
        # 典型的Lab距离范围：0-100+
        # 我们设定距离30为0.6置信度的阈值点
        confidence = 1.0 / (1.0 + np.exp((min_dist - 30) / 15))
        
        return closest_color, confidence
    
    def extract_pixels(self, image, mask):
        """
        提取mask区域内的像素
        
        Args:
            image: PIL.Image 或 numpy array (H, W, 3)
            mask: numpy array (H, W) 二值掩码
            
        Returns:
            numpy array: (N, 3) RGB像素值
        """
        if isinstance(image, Image.Image):
            img_array = np.array(image)
        else:
            img_array = image
        
        # 确保mask和图像尺寸匹配
        if mask.shape[:2] != img_array.shape[:2]:
            # 调整mask大小
            from PIL import Image as PILImage
            mask_img = PILImage.fromarray((mask * 255).astype(np.uint8))
            mask_img = mask_img.resize((img_array.shape[1], img_array.shape[0]), PILImage.NEAREST)
            mask = np.array(mask_img) > 127
        
        # 提取mask区域的像素
        mask_flat = mask.flatten().astype(bool)
        pixels_flat = img_array.reshape(-1, 3)
        
        masked_pixels = pixels_flat[mask_flat]
        
        return masked_pixels
    
    def cluster_colors(self, pixels, k=None):
        """
        对像素进行K-means颜色聚类
        
        Args:
            pixels: numpy array (N, 3) RGB像素值
            k: 聚类数量，默认使用配置值
            
        Returns:
            list: [(center_rgb, ratio), ...] 聚类中心和占比
        """
        if k is None:
            k = COLOR_K_CLUSTERS
        
        if len(pixels) < k:
            # 像素太少，返回所有像素的平均值
            if len(pixels) == 0:
                return []
            mean_color = pixels.mean(axis=0)
            return [(tuple(mean_color.astype(int)), 1.0)]
        
        # 如果像素太多，随机采样以加速
        max_samples = 10000
        if len(pixels) > max_samples:
            indices = np.random.choice(len(pixels), max_samples, replace=False)
            pixels = pixels[indices]
        
        # K-means聚类
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        labels = kmeans.fit_predict(pixels)
        
        # 统计每个聚类的占比
        label_counts = Counter(labels)
        total = len(labels)
        
        results = []
        for i in range(k):
            center = tuple(kmeans.cluster_centers_[i].astype(int))
            ratio = label_counts[i] / total
            results.append((center, ratio))
        
        # 按占比降序排列
        results.sort(key=lambda x: x[1], reverse=True)
        
        return results
    
    def analyze(self, image, mask):
        """
        完整的颜色分析流程
        
        Args:
            image: PIL.Image 或图片路径
            mask: numpy array 二值掩码
            
        Returns:
            dict: {
                'primary_color': str,       # 主色（或'other_color'）
                'primary_confidence': float, # 主色置信度
                'colors': list[str],        # 所有检测到的颜色
                'is_multicolor': bool,      # 是否多色
                'color_details': list       # 详细的颜色信息
            }
        """
        result = {
            'primary_color': 'other_color',
            'primary_confidence': 0.0,
            'colors': ['other_color'],
            'is_multicolor': False,
            'color_details': []
        }
        
        try:
            # 加载图片
            if isinstance(image, str):
                image = Image.open(image).convert('RGB')
            elif isinstance(image, Image.Image):
                image = image.convert('RGB')
            
            # 检查mask
            if mask is None or mask.sum() == 0:
                return result
            
            # 提取像素
            pixels = self.extract_pixels(image, mask)
            
            if len(pixels) < 100:  # 像素太少
                return result
            
            # 颜色聚类
            clusters = self.cluster_colors(pixels)
            
            if not clusters:
                return result
            
            # 分析每个聚类
            color_details = []
            valid_colors = []
            
            for rgb, ratio in clusters:
                lab = self.rgb_to_lab(rgb)
                color_name, confidence = self.map_to_base_color(lab)
                
                color_details.append({
                    'rgb': rgb,
                    'lab': lab,
                    'color_name': color_name,
                    'confidence': confidence,
                    'ratio': ratio
                })
                
                # 只有置信度足够高的颜色才算有效
                if confidence >= COLOR_CONFIDENCE_THRESHOLD:
                    valid_colors.append({
                        'name': color_name,
                        'confidence': confidence,
                        'ratio': ratio
                    })
            
            result['color_details'] = color_details
            
            # 判断是否为多色
            high_ratio_colors = [c for c in valid_colors if c['ratio'] >= MULTICOLOR_RATIO_THRESHOLD]
            
            if len(high_ratio_colors) >= 2:
                # 检查占比差异是否在阈值内
                ratios = [c['ratio'] for c in high_ratio_colors]
                max_diff = max(ratios) - min(ratios)
                if max_diff <= MULTICOLOR_DIFF_THRESHOLD:
                    result['is_multicolor'] = True
            
            # 确定主色和颜色列表
            if valid_colors:
                # 按占比*置信度排序
                valid_colors.sort(key=lambda x: x['ratio'] * x['confidence'], reverse=True)
                
                result['primary_color'] = valid_colors[0]['name']
                result['primary_confidence'] = valid_colors[0]['confidence']
                result['colors'] = list(set(c['name'] for c in valid_colors))
            else:
                # 没有满足置信度的颜色
                result['primary_color'] = 'other_color'
                result['colors'] = ['other_color']
            
            return result
            
        except Exception as e:
            print(f"颜色分析出错: {e}")
            return result
    
    def get_color_name_cn(self, color_name):
        """
        获取颜色的中文名称
        
        Args:
            color_name: 英文颜色名
            
        Returns:
            str: 中文颜色名
        """
        color_cn_map = {
            'black': '黑色',
            'white': '白色',
            'grey': '灰色',
            'beige': '米色',
            'brown': '棕色',
            'red': '红色',
            'pink': '粉色',
            'orange': '橙色',
            'yellow': '黄色',
            'green': '绿色',
            'blue': '蓝色',
            'purple': '紫色',
            'other_color': '其他'
        }
        return color_cn_map.get(color_name, color_name)


def test_color_analyzer():
    """测试颜色分析器"""
    analyzer = ColorAnalyzer()
    
    # 测试RGB到Lab转换
    test_colors = [
        ((255, 0, 0), "红色"),
        ((0, 255, 0), "绿色"),
        ((0, 0, 255), "蓝色"),
        ((255, 255, 255), "白色"),
        ((0, 0, 0), "黑色"),
        ((255, 192, 203), "粉色"),
    ]
    
    print("测试颜色映射:")
    for rgb, expected in test_colors:
        lab = analyzer.rgb_to_lab(rgb)
        color, conf = analyzer.map_to_base_color(lab)
        print(f"  RGB{rgb} -> Lab{lab} -> {color} (置信度: {conf:.2f}) [期望: {expected}]")


if __name__ == "__main__":
    test_color_analyzer()