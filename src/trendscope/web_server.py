# -*- coding: utf-8 -*-
"""
女装图片趋势分析系统 - Web服务器
提供前端可视化界面和API接口
"""

import os
import json
import zipfile
import io
from datetime import datetime
from flask import Flask, render_template, jsonify, send_file, request, send_from_directory

from .config import (
    REPO_ROOT,
    IMAGE_CLEAN_ROOT, IMAGE_TAGS_ROOT, TREND_RESULTS_ROOT
)


def create_app():
    """创建Flask应用"""
    
    # 使用仓库根路径定位 web 资源
    app = Flask(__name__,
                template_folder=os.path.join(REPO_ROOT, 'web', 'templates'),
                static_folder=os.path.join(REPO_ROOT, 'web', 'static'))
    
    # 颜色映射（用于前端显示）
    COLOR_HEX_MAP = {
    # --- 现有列表 ---
    'black': '#000000',
    'white': '#FFFFFF',
    'grey': '#808080',
    'beige': '#F5F5DC',
    'brown': '#8B4513',
    'red': '#FF0000',
    'pink': '#FFC0CB',
    'orange': '#FFA500',
    'yellow': '#FFFF00',
    'green': '#008000',
    'blue': '#0000FF',
    'purple': '#800080',
    
    # --- 补齐部分 ---
    'ivory': "#FFFFF0",      # 象牙白：比纯白暖一点点
    'metallic': '#C0C0C0',   # 金属色：使用标准银色 (Silver) 代表
    'blue_green': '#008080', # 蓝绿：使用标准鸭翅绿 (Teal) 代表
    'coral': '#FF7F50',      # 珊瑚色：介于粉和橙之间的经典色值
    'burgundy': '#800020',   # 酒红：深沉的暗红色

    # --- 其他 ---
    'other_color': '#CCCCCC' # 浅灰作为占位符
}
    
    # ========================================
    # 页面路由
    # ========================================
    
    @app.route('/')
    def index():
        """主页 - 月份卡片列表"""
        return render_template('index.html')
    
    @app.route('/detail/<month>')
    def detail(month):
        """详情页 - 单月份分析"""
        return render_template('detail.html', month=month)
    
    # ========================================
    # API路由
    # ========================================
    
    @app.route('/api/months')
    def api_get_months():
        """获取所有可用月份列表"""
        months = []
        
        # 从trend_results目录获取已分析的月份
        if os.path.exists(TREND_RESULTS_ROOT):
            files = os.listdir(TREND_RESULTS_ROOT)
            yoy_files = [f for f in files if f.startswith('yoy_comparison_') and f.endswith('.json')]
            
            for f in yoy_files:
                month_str = f.replace('yoy_comparison_', '').replace('.json', '')
                
                # 获取封面图片（从最高趋势中选取）
                cover_image = get_month_cover_image(month_str)
                
                # 获取样本数量
                sample_count = get_month_sample_count(month_str)
                
                months.append({
                    'month': month_str,
                    'cover_image': cover_image,
                    'sample_count': sample_count
                })
        
        # 按月份倒序排列
        months.sort(key=lambda x: x['month'], reverse=True)
        
        return jsonify({
            'status': 'success',
            'months': months
        })
    
    @app.route('/api/analysis/<month>')
    def api_get_analysis(month):
        """获取指定月份的完整分析数据"""
        result = {
            'month': month,
            'yoy': None,
            'mom': None,
            'color_distribution': None,
            'combos': None
        }
        
        # 加载同比分析
        yoy_file = os.path.join(TREND_RESULTS_ROOT, f'yoy_comparison_{month}.json')
        if os.path.exists(yoy_file):
            with open(yoy_file, 'r', encoding='utf-8') as f:
                result['yoy'] = json.load(f)
        
        # 加载环比分析
        mom_file = os.path.join(TREND_RESULTS_ROOT, f'mom_comparison_{month}.json')
        if os.path.exists(mom_file):
            with open(mom_file, 'r', encoding='utf-8') as f:
                result['mom'] = json.load(f)
        
        # 加载颜色分布
        color_file = os.path.join(TREND_RESULTS_ROOT, f'color_distribution_{month}_primary.json')
        if os.path.exists(color_file):
            with open(color_file, 'r', encoding='utf-8') as f:
                color_data = json.load(f)
                # 添加颜色的十六进制值
                for item in color_data.get('colors', []):
                    item['hex'] = COLOR_HEX_MAP.get(item['color'], '#CCCCCC')
                result['color_distribution'] = color_data
        
        # 加载组合榜单
        combo_file = os.path.join(TREND_RESULTS_ROOT, f'combo_ranking_{month}.json')
        if os.path.exists(combo_file):
            with open(combo_file, 'r', encoding='utf-8') as f:
                combo_data = json.load(f)
                # 为颜色添加 hex 便于前端显示
                for section in ['top_color_category', 'top_color_category_style']:
                    for item in combo_data.get(section, []):
                        item['hex'] = COLOR_HEX_MAP.get(item.get('primary_color'), '#CCCCCC')
                result['combos'] = combo_data
        
        return jsonify({
            'status': 'success',
            'data': result
        })
    
    @app.route('/api/image_tags/<month>')
    def api_get_image_tags(month):
        """获取指定月份的图片标签数据"""
        tags_file = os.path.join(IMAGE_TAGS_ROOT, f'image_tags_{month}.json')
        
        if not os.path.exists(tags_file):
            return jsonify({
                'status': 'error',
                'message': f'标签文件不存在: {month}'
            }), 404
        
        with open(tags_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        return jsonify({
            'status': 'success',
            'data': data
        })
    
    @app.route('/api/trend_images/<month>/<color>/<category>')
    def api_get_trend_images(month, color, category):
        """获取指定趋势的所有图片"""
        tags_file = os.path.join(IMAGE_TAGS_ROOT, f'image_tags_{month}.json')
        
        if not os.path.exists(tags_file):
            return jsonify({
                'status': 'error',
                'message': f'标签文件不存在: {month}'
            }), 404
        
        with open(tags_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        # 筛选匹配的图片
        images = []
        for img in data.get('images', []):
            if (img.get('primary_color') == color and 
                img.get('main_category') == category and
                not img.get('discard_flag', True)):
                images.append({
                    'image_id': img.get('image_id'),
                    'path': f'/image/{month}/{img.get("image_id")}',
                    'styles': img.get('styles', [])
                })
        
        return jsonify({
            'status': 'success',
            'trend': f'{color} + {category}',
            'count': len(images),
            'images': images[:10]  # 最多返回10张
        })
    
    @app.route('/image/<month>/<filename>')
    def serve_image(month, filename):
        """提供图片文件访问"""
        image_folder = os.path.join(IMAGE_CLEAN_ROOT, month)
        
        if not os.path.exists(os.path.join(image_folder, filename)):
            return jsonify({'error': 'Image not found'}), 404
        
        return send_from_directory(image_folder, filename)
    
    @app.route('/api/download_trend_images/<month>')
    def api_download_trend_images(month):
        """下载指定月份YoY Top趋势 + Combos示例图片（ZIP格式）"""
        # 加载同比分析数据获取top_trends
        yoy_file = os.path.join(TREND_RESULTS_ROOT, f'yoy_comparison_{month}.json')
        
        if not os.path.exists(yoy_file):
            return jsonify({
                'status': 'error',
                'message': f'分析文件不存在: {month}'
            }), 404
        
        with open(yoy_file, 'r', encoding='utf-8') as f:
            yoy_data = json.load(f)
        
        top_trends = yoy_data.get('top_trends', [])
        
        if not top_trends:
            return jsonify({
                'status': 'error',
                'message': '无Top趋势数据'
            }), 404
        
        # 加载image_tags获取完整图片列表
        tags_file = os.path.join(IMAGE_TAGS_ROOT, f'image_tags_{month}.json')
        if not os.path.exists(tags_file):
            return jsonify({
                'status': 'error',
                'message': f'标签文件不存在: {month}'
            }), 404
        
        with open(tags_file, 'r', encoding='utf-8') as f:
            tags_data = json.load(f)

        # 尝试加载组合榜单
        combo_file = os.path.join(TREND_RESULTS_ROOT, f'combo_ranking_{month}.json')
        combo_data = None
        if os.path.exists(combo_file):
            with open(combo_file, 'r', encoding='utf-8') as f:
                combo_data = json.load(f)
        
        def safe_name(text):
            """归档名安全替换，避免空格/斜杠导致路径问题"""
            return str(text).replace(' ', '_').replace('/', '_')
        
        def add_image_to_zip(image_path, arcname, zf_obj, added_set):
            """若文件存在则加入zip，避免重复"""
            if (image_path, arcname) in added_set:
                return
            if os.path.exists(image_path):
                zf_obj.write(image_path, arcname)
                added_set.add((image_path, arcname))
        
        # 创建内存中的ZIP文件
        memory_file = io.BytesIO()
        
        with zipfile.ZipFile(memory_file, 'w', zipfile.ZIP_DEFLATED) as zf:
            added = set()
            
            # YoY Top趋势图片
            for trend in top_trends:
                color = trend['primary_color']
                category = trend['main_category']
                rank = trend['rank']
                folder_name = f"yoy/{rank:02d}_{safe_name(color)}_{safe_name(category)}"
                
                # 找到该趋势的所有图片
                matching_images = []
                for img in tags_data.get('images', []):
                    if (img.get('primary_color') == color and 
                        img.get('main_category') == category and
                        not img.get('discard_flag', True)):
                        matching_images.append(img)
                
                # 最多取10张
                for img in matching_images[:10]:
                    image_id = img.get('image_id')
                    image_path = os.path.join(IMAGE_CLEAN_ROOT, month, image_id)
                    arcname = f"{folder_name}/{image_id}"
                    add_image_to_zip(image_path, arcname, zf, added)

            # Combos 图片（如果有）
            if combo_data:
                # 颜色+类目
                for idx, combo in enumerate(combo_data.get('top_color_category', []), start=1):
                    color = combo.get('primary_color')
                    category = combo.get('main_category')
                    folder_name = f"combos_cc/{idx:02d}_{safe_name(color)}_{safe_name(category)}"
                    for sample in combo.get('samples', []):
                        image_id = sample.get('image_id') or (sample.get('path', '').split('/')[-1] if sample.get('path') else '')
                        if not image_id:
                            continue
                        # 从路径中解析月份，若缺失则使用当前month
                        sample_month = month
                        sample_path = sample.get('path', '')
                        parts = sample_path.strip('/').split('/')
                        if len(parts) >= 3 and parts[-3] == 'image':
                            sample_month = parts[-2]
                        image_path = os.path.join(IMAGE_CLEAN_ROOT, sample_month, image_id)
                        arcname = f"{folder_name}/{image_id}"
                        add_image_to_zip(image_path, arcname, zf, added)

                # 颜色+类目+style
                for idx, combo in enumerate(combo_data.get('top_color_category_style', []), start=1):
                    color = combo.get('primary_color')
                    category = combo.get('main_category')
                    style = combo.get('style')
                    folder_name = f"combos_ccs/{idx:02d}_{safe_name(color)}_{safe_name(category)}_{safe_name(style)}"
                    for sample in combo.get('samples', []):
                        image_id = sample.get('image_id') or (sample.get('path', '').split('/')[-1] if sample.get('path') else '')
                        if not image_id:
                            continue
                        sample_month = month
                        sample_path = sample.get('path', '')
                        parts = sample_path.strip('/').split('/')
                        if len(parts) >= 3 and parts[-3] == 'image':
                            sample_month = parts[-2]
                        image_path = os.path.join(IMAGE_CLEAN_ROOT, sample_month, image_id)
                        arcname = f"{folder_name}/{image_id}"
                        add_image_to_zip(image_path, arcname, zf, added)
        
        memory_file.seek(0)
        
        return send_file(
            memory_file,
            mimetype='application/zip',
            as_attachment=True,
            download_name=f'trend_images_{month}.zip'
        )
    
    @app.route('/api/colors')
    def api_get_colors():
        """获取颜色映射表"""
        return jsonify({
            'status': 'success',
            'colors': COLOR_HEX_MAP
        })
    
    # ========================================
    # 辅助函数
    # ========================================
    
    def get_month_cover_image(month_str):
        """获取月份的封面图片"""
        yoy_file = os.path.join(TREND_RESULTS_ROOT, f'yoy_comparison_{month_str}.json')
        
        if not os.path.exists(yoy_file):
            return None
        
        try:
            with open(yoy_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            # 从top_trends中获取第一个趋势的第一张图片
            top_trends = data.get('top_trends', [])
            if top_trends:
                samples = top_trends[0].get('sample_images', [])
                if samples:
                    image_id = samples[0].get('image_id')
                    return f'/image/{month_str}/{image_id}'
        except:
            pass
        
        return None
    
    def get_month_sample_count(month_str):
        """获取月份的样本数量"""
        yoy_file = os.path.join(TREND_RESULTS_ROOT, f'yoy_comparison_{month_str}.json')
        
        if not os.path.exists(yoy_file):
            return 0
        
        try:
            with open(yoy_file, 'r', encoding='utf-8') as f:
                data = json.load(f)
            return data.get('current_total_samples', 0)
        except:
            return 0
    
    return app


if __name__ == '__main__':
    app = create_app()
    app.run(debug=True, port=5000)
