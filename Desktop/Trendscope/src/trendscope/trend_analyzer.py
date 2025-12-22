# -*- coding: utf-8 -*-
"""
趋势统计分析模块（v2.0）
基于image_tags进行趋势变化分析（同比YoY、环比MoM）

核心逻辑：
- 计算"颜色+种类"组合在不同月份的占比变化（绝对变化）
- 输出增长最多的Top 5和下降最多的Top 5
- 单独标记"新兴趋势"（去年无今年有）和"消失趋势"（去年有今年无）
- 最小出现次数阈值：至少3次才参与计算
"""

import os
import json
import random
from datetime import datetime
from collections import defaultdict
from typing import List, Dict, Optional, Tuple
import warnings
warnings.filterwarnings('ignore')

from .config import (
    IMAGE_TAGS_ROOT, TREND_RESULTS_ROOT, IMAGE_CLEAN_ROOT,
    TOP_K_TRENDS_PER_MONTH, TOP_K_TREND_CHANGES,
    NUM_SAMPLE_IMAGES_PER_TREND, MIN_OCCURRENCE_THRESHOLD,
    BASE_COLORS, ALL_GARMENT_CATEGORIES,
    parse_month_string, format_month_string, ensure_dirs
)


class TrendAnalyzer:
    """
    趋势分析器 v2.0
    基于同比(YoY)和环比(MoM)的趋势变化分析
    """
    
    def __init__(self):
        print("正在初始化趋势分析器 v2.0...")
        ensure_dirs()
        
        # 缓存已加载的tags数据
        self._tags_cache = {}
        
        print("✔ 趋势分析器初始化完成\n")
    
    def load_image_tags(self, month_str: str) -> Optional[Dict]:
        """
        加载指定月份的image_tags数据
        
        Args:
            month_str: 月份字符串 (YYYY-MM)
            
        Returns:
            dict: tags数据，如果不存在返回None
        """
        # 检查缓存
        if month_str in self._tags_cache:
            return self._tags_cache[month_str]
        
        tags_file = os.path.join(IMAGE_TAGS_ROOT, f"image_tags_{month_str}.json")
        
        if not os.path.exists(tags_file):
            return None
        
        try:
            with open(tags_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 缓存
            self._tags_cache[month_str] = data
            return data
        except Exception as e:
            print(f"⚠ 读取标签文件失败: {e}")
            return None
    
    def get_valid_samples(self, tags_data: Dict) -> List[Dict]:
        """
        从tags数据中过滤出有效样本
        
        有效样本条件：
        1. discard_flag = False
        2. segmentation_quality != "failed"
        3. primary_color != "other_color"
        4. main_category != "other_apparel"
        """
        if not tags_data or 'images' not in tags_data:
            return []
        
        valid = []
        for tag in tags_data['images']:
            if (not tag.get('discard_flag', True)
                and tag.get('segmentation_quality') != 'failed'
                and tag.get('primary_color') != 'other_color'
                #and tag.get('main_category') != 'other_apparel'
                 ):
                valid.append(tag)
        
        return valid
    
    def compute_trend_shares(self, valid_tags: List[Dict]) -> Dict[Tuple[str, str], Dict]:
        """
        计算每个趋势组合的出现次数和占比
        
        Args:
            valid_tags: 有效样本列表
            
        Returns:
            dict: {(color, category): {'count': int, 'share': float}}
        """
        trend_counts = defaultdict(int)
        total = len(valid_tags)
        
        for tag in valid_tags:
            color = tag.get('primary_color')
            category = tag.get('main_category')
            
            if color and category:
                trend_key = (color, category)
                trend_counts[trend_key] += 1
        
        # 计算占比
        result = {}
        for trend_key, count in trend_counts.items():
            result[trend_key] = {
                'count': count,
                'share': count / total if total > 0 else 0
            }
        
        return result
    
    def compute_trend_changes(self, 
                              current_shares: Dict[Tuple[str, str], Dict],
                              previous_shares: Dict[Tuple[str, str], Dict],
                              current_total: int,
                              previous_total: int) -> Dict:
        """
        计算两个时期之间的趋势变化
        
        Args:
            current_shares: 当前时期的趋势占比
            previous_shares: 对比时期的趋势占比
            current_total: 当前时期的有效样本总数
            previous_total: 对比时期的有效样本总数
            
        Returns:
            dict: {
                'rising': [...],      # 增长最多的Top 5
                'falling': [...],     # 下降最多的Top 5
                'emerging': [...],    # 新兴趋势（去年无今年有）
                'disappearing': [...] # 消失趋势（去年有今年无）
            }
        """
        all_keys = set(current_shares.keys()) | set(previous_shares.keys())
        
        changes = []       # 正常变化的趋势
        emerging = []      # 新兴趋势
        disappearing = []  # 消失趋势
        
        for trend_key in all_keys:
            color, category = trend_key
            
            curr_data = current_shares.get(trend_key, {'count': 0, 'share': 0})
            prev_data = previous_shares.get(trend_key, {'count': 0, 'share': 0})
            
            curr_count = curr_data['count']
            prev_count = prev_data['count']
            curr_share = curr_data['share']
            prev_share = prev_data['share']
            
            # 绝对变化（百分点）
            absolute_change = curr_share - prev_share
            
            trend_info = {
                'primary_color': color,
                'main_category': category,
                'current_count': curr_count,
                'current_share': curr_share,
                'previous_count': prev_count,
                'previous_share': prev_share,
                'absolute_change': absolute_change,
                'change_percentage_points': round(absolute_change * 100, 2)  # 转为百分点
            }
            
            # 判断类型
            if prev_count == 0 and curr_count >= MIN_OCCURRENCE_THRESHOLD:
                # 新兴趋势：去年不存在，今年至少出现MIN_OCCURRENCE_THRESHOLD次
                emerging.append(trend_info)
            elif curr_count == 0 and prev_count >= MIN_OCCURRENCE_THRESHOLD:
                # 消失趋势：今年不存在，去年至少出现MIN_OCCURRENCE_THRESHOLD次
                disappearing.append(trend_info)
            elif curr_count >= MIN_OCCURRENCE_THRESHOLD and prev_count >= MIN_OCCURRENCE_THRESHOLD:
                # 正常趋势：两个时期都至少出现MIN_OCCURRENCE_THRESHOLD次
                changes.append(trend_info)
        
        # 排序
        # 增长最多的（按绝对变化降序）
        rising = sorted(changes, key=lambda x: x['absolute_change'], reverse=True)[:TOP_K_TREND_CHANGES]
        
        # 下降最多的（按绝对变化升序）
        falling = sorted(changes, key=lambda x: x['absolute_change'])[:TOP_K_TREND_CHANGES]
        
        # 新兴趋势按当前占比排序
        emerging = sorted(emerging, key=lambda x: x['current_share'], reverse=True)[:TOP_K_TREND_CHANGES]
        
        # 消失趋势按去年占比排序
        disappearing = sorted(disappearing, key=lambda x: x['previous_share'], reverse=True)[:TOP_K_TREND_CHANGES]
        
        return {
            'rising': rising,
            'falling': falling,
            'emerging': emerging,
            'disappearing': disappearing
        }
    
    def select_sample_images(self, valid_tags: List[Dict], 
                            color: str, category: str, 
                            n: int = None) -> List[Dict]:
        """
        为特定趋势选取样例图片
        """
        if n is None:
            n = NUM_SAMPLE_IMAGES_PER_TREND
        
        matching = [
            tag for tag in valid_tags
            if tag.get('primary_color') == color and tag.get('main_category') == category
        ]
        
        if len(matching) <= n:
            selected = matching
        else:
            selected = random.sample(matching, n)
        
        samples = []
        for tag in selected:
            image_id = tag.get('image_id', '')
            month = tag.get('month', '')
            image_path = os.path.join(IMAGE_CLEAN_ROOT, month, image_id)
            
            samples.append({
                'image_id': image_id,
                'path': image_path,
                'styles': tag.get('styles', [])
            })
        
        return samples
    
    def _add_sample_images_to_trends(self, trends: List[Dict], valid_tags: List[Dict]):
        """为趋势列表添加样例图片"""
        for trend in trends:
            trend['sample_images'] = self.select_sample_images(
                valid_tags,
                trend['primary_color'],
                trend['main_category']
            )
    
    def get_yoy_comparison(self, year: int, month: int, top_k: int = None) -> Dict:
        """
        获取同比（Year-over-Year）趋势对比
        对比：今年某月 vs 去年同月
        
        Args:
            year: 目标年份
            month: 目标月份
            top_k: Top N 数量（用于无对比数据时的回退）
            
        Returns:
            dict: 同比分析结果
        """
        if top_k is None:
            top_k = TOP_K_TRENDS_PER_MONTH
        
        current_month_str = format_month_string(year, month)
        previous_month_str = format_month_string(year - 1, month)
        
        # 加载当前月份数据
        current_data = self.load_image_tags(current_month_str)
        if not current_data:
            return {
                'comparison_type': 'yoy',
                'current_month': current_month_str,
                'previous_month': previous_month_str,
                'status': 'no_current_data',
                'message': f'当前月份 {current_month_str} 无数据'
            }
        
        current_valid = self.get_valid_samples(current_data)
        current_shares = self.compute_trend_shares(current_valid)
        
        # 加载去年同月数据
        previous_data = self.load_image_tags(previous_month_str)
        
        if not previous_data:
            # 无对比数据，回退到Top N显示
            return self._fallback_to_top_n(current_month_str, current_valid, current_shares, 
                                          'yoy', previous_month_str, top_k)
        
        previous_valid = self.get_valid_samples(previous_data)
        previous_shares = self.compute_trend_shares(previous_valid)
        
        # 计算趋势变化
        changes = self.compute_trend_changes(
            current_shares, previous_shares,
            len(current_valid), len(previous_valid)
        )
        
        # 为各类趋势添加样例图片
        self._add_sample_images_to_trends(changes['rising'], current_valid)
        self._add_sample_images_to_trends(changes['falling'], current_valid)
        self._add_sample_images_to_trends(changes['emerging'], current_valid)
        # 消失趋势使用去年的图片
        self._add_sample_images_to_trends(changes['disappearing'], previous_valid)
        
        # 计算当月Top N趋势（始终输出）
        top_trends = self._compute_top_trends(current_valid, current_shares, top_k)
        
        result = {
            'comparison_type': 'yoy',
            'current_month': current_month_str,
            'previous_month': previous_month_str,
            'current_total_samples': len(current_valid),
            'previous_total_samples': len(previous_valid),
            'status': 'success',
            'top_trends': top_trends,
            'rising_trends': changes['rising'],
            'falling_trends': changes['falling'],
            'emerging_trends': changes['emerging'],
            'disappearing_trends': changes['disappearing'],
            'generated_at': datetime.now().isoformat()
        }
        
        return result
    
    def get_mom_comparison(self, year: int, month: int, top_k: int = None) -> Dict:
        """
        获取环比（Month-over-Month）趋势对比
        对比：本月 vs 上月
        
        Args:
            year: 目标年份
            month: 目标月份
            top_k: Top N 数量（用于无对比数据时的回退）
            
        Returns:
            dict: 环比分析结果
        """
        if top_k is None:
            top_k = TOP_K_TRENDS_PER_MONTH
        
        current_month_str = format_month_string(year, month)
        
        # 计算上个月
        if month == 1:
            prev_year = year - 1
            prev_month = 12
        else:
            prev_year = year
            prev_month = month - 1
        
        previous_month_str = format_month_string(prev_year, prev_month)
        
        # 加载当前月份数据
        current_data = self.load_image_tags(current_month_str)
        if not current_data:
            return {
                'comparison_type': 'mom',
                'current_month': current_month_str,
                'previous_month': previous_month_str,
                'status': 'no_current_data',
                'message': f'当前月份 {current_month_str} 无数据'
            }
        
        current_valid = self.get_valid_samples(current_data)
        current_shares = self.compute_trend_shares(current_valid)
        
        # 加载上月数据
        previous_data = self.load_image_tags(previous_month_str)
        
        if not previous_data:
            # 无对比数据，回退到Top N显示
            return self._fallback_to_top_n(current_month_str, current_valid, current_shares,
                                          'mom', previous_month_str, top_k)
        
        previous_valid = self.get_valid_samples(previous_data)
        previous_shares = self.compute_trend_shares(previous_valid)
        
        # 计算趋势变化
        changes = self.compute_trend_changes(
            current_shares, previous_shares,
            len(current_valid), len(previous_valid)
        )
        
        # 为各类趋势添加样例图片
        self._add_sample_images_to_trends(changes['rising'], current_valid)
        self._add_sample_images_to_trends(changes['falling'], current_valid)
        self._add_sample_images_to_trends(changes['emerging'], current_valid)
        self._add_sample_images_to_trends(changes['disappearing'], previous_valid)
        
        # 计算当月Top N趋势（始终输出）
        top_trends = self._compute_top_trends(current_valid, current_shares, top_k)
        
        result = {
            'comparison_type': 'mom',
            'current_month': current_month_str,
            'previous_month': previous_month_str,
            'current_total_samples': len(current_valid),
            'previous_total_samples': len(previous_valid),
            'status': 'success',
            'top_trends': top_trends,
            'rising_trends': changes['rising'],
            'falling_trends': changes['falling'],
            'emerging_trends': changes['emerging'],
            'disappearing_trends': changes['disappearing'],
            'generated_at': datetime.now().isoformat()
        }
        
        return result
    
    def _compute_top_trends(self, valid_tags: List[Dict], shares: Dict, top_k: int) -> List[Dict]:
        """
        计算当月Top N趋势
        
        Args:
            valid_tags: 有效样本列表
            shares: 趋势占比数据
            top_k: Top N 数量
            
        Returns:
            list: Top N趋势列表
        """
        # 按占比排序
        sorted_trends = sorted(shares.items(), key=lambda x: x[1]['share'], reverse=True)
        top_trends_data = sorted_trends[:top_k]
        
        trends = []
        for rank, ((color, category), data) in enumerate(top_trends_data, 1):
            samples = self.select_sample_images(valid_tags, color, category)
            trends.append({
                'rank': rank,
                'primary_color': color,
                'main_category': category,
                'count': data['count'],
                'share': data['share'],
                'sample_images': samples
            })
        
        return trends
    
    def _fallback_to_top_n(self, current_month: str, valid_tags: List[Dict],
                          shares: Dict, comparison_type: str, 
                          missing_month: str, top_k: int) -> Dict:
        """
        无对比数据时回退到Top N显示
        """
        # 按占比排序
        sorted_trends = sorted(shares.items(), key=lambda x: x[1]['share'], reverse=True)
        top_trends = sorted_trends[:top_k]
        
        trends = []
        for rank, ((color, category), data) in enumerate(top_trends, 1):
            samples = self.select_sample_images(valid_tags, color, category)
            trends.append({
                'rank': rank,
                'primary_color': color,
                'main_category': category,
                'count': data['count'],
                'share': data['share'],
                'sample_images': samples
            })
        
        return {
            'comparison_type': comparison_type,
            'current_month': current_month,
            'previous_month': missing_month,
            'current_total_samples': len(valid_tags),
            'status': 'fallback_to_top_n',
            'message': f'对比月份 {missing_month} 无数据，显示当月 Top {top_k} 趋势',
            'top_trends': trends,
            'generated_at': datetime.now().isoformat()
        }
    
    def get_color_distribution(self, year: int, month: int, 
                               mode: str = "primary",
                               include_other: bool = False) -> Optional[Dict]:
        """
        获取颜色分布统计
        """
        month_str = format_month_string(year, month)
        
        tags_data = self.load_image_tags(month_str)
        if not tags_data:
            return None
        
        images = tags_data.get('images', [])
        color_counts = defaultdict(int)
        
        for tag in images:
            if tag.get('discard_flag', True):
                continue
            if tag.get('segmentation_quality') == 'failed':
                continue
            
            if mode == "primary":
                color = tag.get('primary_color')
                if color:
                    if not include_other and color == 'other_color':
                        continue
                    color_counts[color] += 1
            else:
                colors = tag.get('colors', [])
                for color in colors:
                    if not include_other and color == 'other_color':
                        continue
                    color_counts[color] += 1
        
        total = sum(color_counts.values())
        
        colors = []
        for color, count in sorted(color_counts.items(), key=lambda x: x[1], reverse=True):
            colors.append({
                'color': color,
                'count': count,
                'share': count / total if total > 0 else 0
            })
        
        return {
            'year': year,
            'month': month,
            'mode': mode,
            'include_other': include_other,
            'total_samples': total,
            'colors': colors,
            'generated_at': datetime.now().isoformat()
        }
    
    def save_yoy_comparison(self, year: int, month: int) -> str:
        """保存同比分析报告"""
        result = self.get_yoy_comparison(year, month)
        
        month_str = format_month_string(year, month)
        output_file = os.path.join(TREND_RESULTS_ROOT, f"yoy_comparison_{month_str}.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"✔ 同比分析报告已保存: {output_file}")
        return output_file
    
    def save_mom_comparison(self, year: int, month: int) -> str:
        """保存环比分析报告"""
        result = self.get_mom_comparison(year, month)
        
        month_str = format_month_string(year, month)
        output_file = os.path.join(TREND_RESULTS_ROOT, f"mom_comparison_{month_str}.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        
        print(f"✔ 环比分析报告已保存: {output_file}")
        return output_file
    
    def save_color_distribution(self, year: int, month: int,
                                mode: str = "primary",
                                include_other: bool = False) -> str:
        """保存颜色分布报告"""
        distribution = self.get_color_distribution(year, month, mode, include_other)
        
        if not distribution:
            return None
        
        month_str = format_month_string(year, month)
        output_file = os.path.join(TREND_RESULTS_ROOT, f"color_distribution_{month_str}_{mode}.json")
        
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(distribution, f, ensure_ascii=False, indent=2)
        
        print(f"✔ 颜色分布报告已保存: {output_file}")
        return output_file
    
    def print_yoy_summary(self, year: int, month: int):
        """打印同比分析摘要"""
        result = self.get_yoy_comparison(year, month)
        
        month_str = format_month_string(year, month)
        print(f"\n{'=' * 70}")
        print(f"同比分析 (YoY): {month_str} vs {result.get('previous_month', 'N/A')}")
        print(f"{'=' * 70}")
        
        if result.get('status') == 'fallback_to_top_n':
            print(f"⚠ {result.get('message')}")
            print(f"\n当月 Top {len(result.get('top_trends', []))} 趋势:")
            for trend in result.get('top_trends', []):
                print(f"  #{trend['rank']}  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                      f"| {trend['count']:4d} ({trend['share']*100:5.1f}%)")
            return
        
        if result.get('status') != 'success':
            print(f"⚠ {result.get('message', '无数据')}")
            return
        
        print(f"当前月份样本数: {result['current_total_samples']}")
        print(f"去年同月样本数: {result['previous_total_samples']}")
        
        # 增长趋势
        print(f"\n📈 增长最多的趋势 (Top {TOP_K_TREND_CHANGES}):")
        print(f"{'─' * 60}")
        for trend in result.get('rising_trends', []):
            change = trend['change_percentage_points']
            print(f"  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                  f"| {trend['previous_share']*100:5.1f}% → {trend['current_share']*100:5.1f}%  "
                  f"(+{change:.1f}pp)")
        
        # 下降趋势
        print(f"\n📉 下降最多的趋势 (Top {TOP_K_TREND_CHANGES}):")
        print(f"{'─' * 60}")
        for trend in result.get('falling_trends', []):
            change = trend['change_percentage_points']
            print(f"  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                  f"| {trend['previous_share']*100:5.1f}% → {trend['current_share']*100:5.1f}%  "
                  f"({change:.1f}pp)")
        
        # 新兴趋势
        if result.get('emerging_trends'):
            print(f"\n🆕 新兴趋势（去年无，今年有）:")
            print(f"{'─' * 60}")
            for trend in result.get('emerging_trends', []):
                print(f"  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                      f"| 新出现 {trend['current_count']} 次 ({trend['current_share']*100:.1f}%)")
        
        # 消失趋势
        if result.get('disappearing_trends'):
            print(f"\n❌ 消失趋势（去年有，今年无）:")
            print(f"{'─' * 60}")
            for trend in result.get('disappearing_trends', []):
                print(f"  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                      f"| 去年 {trend['previous_count']} 次 ({trend['previous_share']*100:.1f}%)")
        
        print(f"{'─' * 60}\n")
    
    def print_mom_summary(self, year: int, month: int):
        """打印环比分析摘要"""
        result = self.get_mom_comparison(year, month)
        
        month_str = format_month_string(year, month)
        print(f"\n{'=' * 70}")
        print(f"环比分析 (MoM): {month_str} vs {result.get('previous_month', 'N/A')}")
        print(f"{'=' * 70}")
        
        if result.get('status') == 'fallback_to_top_n':
            print(f"⚠ {result.get('message')}")
            print(f"\n当月 Top {len(result.get('top_trends', []))} 趋势:")
            for trend in result.get('top_trends', []):
                print(f"  #{trend['rank']}  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                      f"| {trend['count']:4d} ({trend['share']*100:5.1f}%)")
            return
        
        if result.get('status') != 'success':
            print(f"⚠ {result.get('message', '无数据')}")
            return
        
        print(f"当前月份样本数: {result['current_total_samples']}")
        print(f"上月样本数: {result['previous_total_samples']}")
        
        # 增长趋势
        print(f"\n📈 增长最多的趋势 (Top {TOP_K_TREND_CHANGES}):")
        print(f"{'─' * 60}")
        for trend in result.get('rising_trends', []):
            change = trend['change_percentage_points']
            print(f"  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                  f"| {trend['previous_share']*100:5.1f}% → {trend['current_share']*100:5.1f}%  "
                  f"(+{change:.1f}pp)")
        
        # 下降趋势
        print(f"\n📉 下降最多的趋势 (Top {TOP_K_TREND_CHANGES}):")
        print(f"{'─' * 60}")
        for trend in result.get('falling_trends', []):
            change = trend['change_percentage_points']
            print(f"  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                  f"| {trend['previous_share']*100:5.1f}% → {trend['current_share']*100:5.1f}%  "
                  f"({change:.1f}pp)")
        
        # 新兴趋势
        if result.get('emerging_trends'):
            print(f"\n🆕 新兴趋势（上月无，本月有）:")
            print(f"{'─' * 60}")
            for trend in result.get('emerging_trends', []):
                print(f"  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                      f"| 新出现 {trend['current_count']} 次 ({trend['current_share']*100:.1f}%)")
        
        # 消失趋势
        if result.get('disappearing_trends'):
            print(f"\n❌ 消失趋势（上月有，本月无）:")
            print(f"{'─' * 60}")
            for trend in result.get('disappearing_trends', []):
                print(f"  {trend['primary_color']:12s} + {trend['main_category']:15s}  "
                      f"| 上月 {trend['previous_count']} 次 ({trend['previous_share']*100:.1f}%)")
        
        print(f"{'─' * 60}\n")
    
    def print_color_distribution_summary(self, year: int, month: int):
        """打印颜色分布摘要"""
        distribution = self.get_color_distribution(year, month, "primary", include_other=False)
        
        if not distribution:
            print(f"⚠ 无法获取颜色分布数据")
            return
        
        month_str = format_month_string(year, month)
        print(f"\n{'=' * 60}")
        print(f"{month_str} 颜色分布报告")
        print(f"{'=' * 60}")
        print(f"样本数: {distribution['total_samples']}")
        print(f"\n颜色占比:")
        print(f"{'─' * 40}")
        
        for item in distribution['colors']:
            color = item['color']
            count = item['count']
            share = item['share'] * 100
            bar_len = int(share / 2)
            bar = '█' * bar_len
            print(f"  {color:12s} | {bar:25s} {share:5.1f}% ({count})")
        
        print(f"{'─' * 40}\n")
    
    def generate_all_reports(self, month_list: List[str] = None):
        """
        生成所有报告（同比、环比、颜色分布）
        
        Args:
            month_list: 需要生成报告的月份列表
        """
        print(f"\n{'=' * 60}")
        print("生成趋势分析报告 v2.0")
        print(f"{'=' * 60}")
        
        if not month_list:
            print("⚠ 未指定月份")
            return
        
        for month_str in month_list:
            try:
                year, month = parse_month_string(month_str)
                
                print(f"\n处理月份: {month_str}")
                print("-" * 40)
                
                # 同比分析
                self.save_yoy_comparison(year, month)
                self.print_yoy_summary(year, month)
                
                # 环比分析
                self.save_mom_comparison(year, month)
                self.print_mom_summary(year, month)
                
                # 颜色分布
                self.save_color_distribution(year, month)
                self.print_color_distribution_summary(year, month)
                
            except Exception as e:
                print(f"⚠ 处理 {month_str} 时出错: {e}")
        
        print(f"\n{'=' * 60}")
        print("所有报告生成完成")
        print(f"报告保存位置: {TREND_RESULTS_ROOT}")
        print(f"{'=' * 60}\n")


# ============================================================================
# 便捷函数（对外接口）
# ============================================================================

def get_yoy_comparison(year: int, month: int) -> Dict:
    """获取同比分析（对外接口）"""
    analyzer = TrendAnalyzer()
    return analyzer.get_yoy_comparison(year, month)


def get_mom_comparison(year: int, month: int) -> Dict:
    """获取环比分析（对外接口）"""
    analyzer = TrendAnalyzer()
    return analyzer.get_mom_comparison(year, month)


def get_color_distribution(year: int, month: int, 
                          mode: str = "primary",
                          include_other: bool = False) -> Optional[Dict]:
    """获取颜色分布（对外接口）"""
    analyzer = TrendAnalyzer()
    return analyzer.get_color_distribution(year, month, mode, include_other)


def run_trend_analysis(month_list: List[str] = None):
    """
    运行趋势分析（对外接口）
    
    Args:
        month_list: 需要分析的月份列表
    """
    analyzer = TrendAnalyzer()
    analyzer.generate_all_reports(month_list)


if __name__ == "__main__":
    from .config import get_month_folders
    
    months = get_month_folders()
    if months:
        print(f"发现月份数据: {months}")
        run_trend_analysis(month_list=months)
    else:
        print("未发现月份数据，请先运行特征提取")
