# -*- coding: utf-8 -*-
"""
女装图片趋势分析系统 - 主入口脚本 v2.0
提供命令行接口，统一调用各模块

使用方法:
    # 运行特征提取（处理指定月份）
    python main.py extract --months 2025-03 2025-04

    # 运行特征提取（处理所有未处理的月份）
    python main.py extract --all

    # 生成同比分析报告 (Year-over-Year)
    python main.py yoy --year 2025 --month 3

    # 生成环比分析报告 (Month-over-Month)
    python main.py mom --year 2025 --month 3

    # 生成颜色分布
    python main.py colors --year 2025 --month 3

    # 运行完整流程（提取 + 分析）
    python main.py run --months 2025-03 2025-04

    # 查看帮助
    python main.py --help
"""

import argparse
import sys
import os

from .config import get_month_folders, ensure_dirs, IMAGE_CLEAN_ROOT
from .combo_analyzer import generate_combo_ranking


def cmd_extract(args):
    """执行特征提取命令"""
    from .fashion_feature_extractor import run_fashion_feature_extractor
    
    if args.all:
        months = get_month_folders()
        if not months:
            print("⚠ 未找到任何月份数据")
            print(f"请确保 {IMAGE_CLEAN_ROOT} 目录下有 YYYY-MM 格式的文件夹")
            return
    else:
        months = args.months
        if not months:
            print("⚠ 请指定要处理的月份，或使用 --all 处理所有月份")
            return
    
    print(f"将处理以下月份: {', '.join(months)}")
    run_fashion_feature_extractor(months, force_reprocess=args.force)


def cmd_yoy(args):
    """生成同比分析报告"""
    from .trend_analyzer import TrendAnalyzer
    
    if not args.year or not args.month:
        print("⚠ 请指定年份 --year 和月份 --month")
        return
    
    analyzer = TrendAnalyzer()
    analyzer.save_yoy_comparison(args.year, args.month)
    
    if not args.quiet:
        analyzer.print_yoy_summary(args.year, args.month)


def cmd_mom(args):
    """生成环比分析报告"""
    from .trend_analyzer import TrendAnalyzer
    
    if not args.year or not args.month:
        print("⚠ 请指定年份 --year 和月份 --month")
        return
    
    analyzer = TrendAnalyzer()
    analyzer.save_mom_comparison(args.year, args.month)
    
    if not args.quiet:
        analyzer.print_mom_summary(args.year, args.month)


def cmd_colors(args):
    """生成颜色分布报告"""
    from .trend_analyzer import TrendAnalyzer
    
    if not args.year or not args.month:
        print("⚠ 请指定年份 --year 和月份 --month")
        return
    
    analyzer = TrendAnalyzer()
    analyzer.save_color_distribution(
        args.year, args.month, 
        mode=args.mode,
        include_other=args.include_other
    )
    
    if not args.quiet:
        analyzer.print_color_distribution_summary(args.year, args.month)


def cmd_run(args):
    """运行完整流程"""
    from .fashion_feature_extractor import run_fashion_feature_extractor
    from .trend_analyzer import TrendAnalyzer
    from .config import parse_month_string
    
    # 确定要处理的月份
    if args.all:
        months = get_month_folders()
        if not months:
            print("⚠ 未找到任何月份数据")
            return
    else:
        months = args.months
        if not months:
            print("⚠ 请指定要处理的月份，或使用 --all 处理所有月份")
            return
    
    print("=" * 60)
    print("女装图片趋势分析系统 v2.0 - 完整流程")
    print("=" * 60)
    print(f"处理月份: {', '.join(months)}")
    print("=" * 60)
    
    # 第一步：特征提取
    print("\n[第1步] 特征提取")
    print("-" * 40)
    run_fashion_feature_extractor(months, force_reprocess=args.force)
    
    # 第二步：趋势分析
    print("\n[第2步] 趋势分析（同比 + 环比）")
    print("-" * 40)
    analyzer = TrendAnalyzer()
    
    for month_str in months:
        try:
            year, month = parse_month_string(month_str)
            
            # 同比分析
            analyzer.save_yoy_comparison(year, month)
            if not args.quiet:
                analyzer.print_yoy_summary(year, month)
            
            # 环比分析
            analyzer.save_mom_comparison(year, month)
            if not args.quiet:
                analyzer.print_mom_summary(year, month)
                
        except Exception as e:
            print(f"⚠ 处理 {month_str} 趋势分析时出错: {e}")
    
    # 第三步：颜色分布
    print("\n[第3步] 颜色分布分析")
    print("-" * 40)
    
    for month_str in months:
        try:
            year, month = parse_month_string(month_str)
            analyzer.save_color_distribution(year, month)
            if not args.quiet:
                analyzer.print_color_distribution_summary(year, month)
        except Exception as e:
            print(f"⚠ 处理 {month_str} 颜色分布时出错: {e}")

    # 第四步：组合榜单
    print("\n[第4步] 组合榜单（颜色+类目(+Top1版型)）")
    print("-" * 40)
    for month_str in months:
        try:
            generate_combo_ranking(month_str)
        except Exception as e:
            print(f"⚠ 生成 {month_str} 组合榜单时出错: {e}")
    
    print("\n" + "=" * 60)
    print("所有流程完成!")
    print("=" * 60)


def cmd_status(args):
    """查看系统状态"""
    from .config import IMAGE_TAGS_ROOT, TREND_RESULTS_ROOT
    import json
    
    print("=" * 60)
    print("系统状态")
    print("=" * 60)
    
    # 检查数据目录
    print(f"\n输入数据目录: {IMAGE_CLEAN_ROOT}")
    months = get_month_folders()
    if months:
        print(f"  发现 {len(months)} 个月份: {', '.join(months)}")
    else:
        print("  ⚠ 未发现任何月份数据")
    
    # 检查标签数据
    print(f"\n标签数据目录: {IMAGE_TAGS_ROOT}")
    if os.path.exists(IMAGE_TAGS_ROOT):
        tag_files = [f for f in os.listdir(IMAGE_TAGS_ROOT) if f.endswith('.json')]
        if tag_files:
            print(f"  发现 {len(tag_files)} 个标签文件:")
            for f in sorted(tag_files):
                filepath = os.path.join(IMAGE_TAGS_ROOT, f)
                try:
                    with open(filepath, 'r') as file:
                        data = json.load(file)
                    processed = data.get('processed_count', 0)
                    valid = data.get('valid_count', 0)
                    complete = '✔' if data.get('is_complete') else '○'
                    print(f"    {complete} {f}: {processed} 处理, {valid} 有效")
                except:
                    print(f"    ? {f}: 无法读取")
        else:
            print("  ⚠ 未发现标签文件")
    else:
        print("  ⚠ 目录不存在")
    
    # 检查趋势结果
    print(f"\n趋势结果目录: {TREND_RESULTS_ROOT}")
    if os.path.exists(TREND_RESULTS_ROOT):
        result_files = [f for f in os.listdir(TREND_RESULTS_ROOT) if f.endswith('.json')]
        if result_files:
            # 分类显示
            yoy_files = [f for f in result_files if f.startswith('yoy_')]
            mom_files = [f for f in result_files if f.startswith('mom_')]
            color_files = [f for f in result_files if f.startswith('color_')]
            
            print(f"  同比分析报告 (YoY): {len(yoy_files)} 个")
            print(f"  环比分析报告 (MoM): {len(mom_files)} 个")
            print(f"  颜色分布报告: {len(color_files)} 个")
        else:
            print("  ⚠ 未发现结果文件")
    else:
        print("  ⚠ 目录不存在")
    
    print("\n" + "=" * 60)


def cmd_analyze(args):
    """只运行趋势分析（不做特征提取）"""
    from .trend_analyzer import TrendAnalyzer
    from .config import parse_month_string
    
    if args.all:
        months = get_month_folders()
        if not months:
            print("⚠ 未找到任何月份数据")
            return
    else:
        months = args.months
        if not months:
            print("⚠ 请指定要分析的月份，或使用 --all 分析所有月份")
            return
    
    analyzer = TrendAnalyzer()
    
    for month_str in months:
        try:
            year, month = parse_month_string(month_str)
            
            print(f"\n处理月份: {month_str}")
            print("-" * 40)
            
            # 同比分析
            analyzer.save_yoy_comparison(year, month)
            if not args.quiet:
                analyzer.print_yoy_summary(year, month)
            
            # 环比分析
            analyzer.save_mom_comparison(year, month)
            if not args.quiet:
                analyzer.print_mom_summary(year, month)
            
            # 颜色分布
            analyzer.save_color_distribution(year, month)
            if not args.quiet:
                analyzer.print_color_distribution_summary(year, month)
                
        except Exception as e:
            print(f"⚠ 处理 {month_str} 时出错: {e}")


def cmd_combos(args):
    """生成当月标签组合榜单（颜色+类目(+Top1版型)）"""
    if args.all:
        months = get_month_folders()
        if not months:
            print("⚠未找到任何月份数据")
            return
    else:
        months = args.months
        if not months:
            print("⚠请指定要生成的月份，或使用 --all")
            return

    print("\n生成组合榜单（颜色+类目(+Top1版型)）")
    print("-" * 40)

    for month_str in months:
        try:
            generate_combo_ranking(month_str)
        except Exception as e:
            print(f"⚠生成 {month_str} 组合榜单时出错: {e}")


def cmd_web(args):
    """启动Web服务器"""
    from .web_server import create_app
    
    port = args.port if args.port else 5000
    debug = args.debug
    
    print("=" * 60)
    print("女装图片趋势分析系统 - Web 可视化")
    print("=" * 60)
    print(f"启动Web服务器...")
    print(f"访问地址: http://localhost:{port}")
    print("按 Ctrl+C 停止服务器")
    print("=" * 60)
    
    app = create_app()
    app.run(host='0.0.0.0', port=port, debug=debug)


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description='女装图片趋势分析系统 v2.0',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py status                          # 查看系统状态
  python main.py extract --all                   # 提取所有月份的特征
  python main.py extract --months 2025-03        # 提取指定月份
  python main.py yoy --year 2025 --month 3       # 生成同比分析报告
  python main.py mom --year 2025 --month 3       # 生成环比分析报告
  python main.py colors --year 2025 --month 3    # 生成颜色分布
  python main.py analyze --all                   # 只运行趋势分析
  python main.py run --all                       # 运行完整流程
  python main.py combos --all                    # 生成组合榜单
  python main.py web                             # 启动Web可视化服务器
        """
    )
    
    subparsers = parser.add_subparsers(dest='command', help='可用命令')
    
    # extract 命令
    extract_parser = subparsers.add_parser('extract', help='特征提取')
    extract_parser.add_argument('--months', nargs='+', help='月份列表 (YYYY-MM)')
    extract_parser.add_argument('--all', action='store_true', help='处理所有月份')
    extract_parser.add_argument('--force', action='store_true', help='强制重新处理')
    
    # yoy 命令 (同比分析)
    yoy_parser = subparsers.add_parser('yoy', help='生成同比分析报告 (Year-over-Year)')
    yoy_parser.add_argument('--year', type=int, help='年份')
    yoy_parser.add_argument('--month', type=int, help='月份')
    yoy_parser.add_argument('--quiet', action='store_true', help='安静模式')
    
    # mom 命令 (环比分析)
    mom_parser = subparsers.add_parser('mom', help='生成环比分析报告 (Month-over-Month)')
    mom_parser.add_argument('--year', type=int, help='年份')
    mom_parser.add_argument('--month', type=int, help='月份')
    mom_parser.add_argument('--quiet', action='store_true', help='安静模式')
    
    # colors 命令
    colors_parser = subparsers.add_parser('colors', help='生成颜色分布报告')
    colors_parser.add_argument('--year', type=int, help='年份')
    colors_parser.add_argument('--month', type=int, help='月份')
    colors_parser.add_argument('--mode', choices=['primary', 'all'], default='primary', help='模式')
    colors_parser.add_argument('--include_other', action='store_true', help='包含other_color')
    colors_parser.add_argument('--quiet', action='store_true', help='安静模式')
    
    # analyze 命令 (只运行趋势分析)
    analyze_parser = subparsers.add_parser('analyze', help='只运行趋势分析（不做特征提取）')
    analyze_parser.add_argument('--months', nargs='+', help='月份列表 (YYYY-MM)')
    analyze_parser.add_argument('--all', action='store_true', help='分析所有月份')
    analyze_parser.add_argument('--quiet', action='store_true', help='安静模式')

    # combos 命令
    combos_parser = subparsers.add_parser('combos', help='生成当月标签组合榜单（颜色+类目(+Top1版型)）')
    combos_parser.add_argument('--months', nargs='+', help='月份列表 (YYYY-MM)')
    combos_parser.add_argument('--all', action='store_true', help='处理所有月份')

    # run 命令
    run_parser = subparsers.add_parser('run', help='运行完整流程')
    run_parser.add_argument('--months', nargs='+', help='月份列表 (YYYY-MM)')
    run_parser.add_argument('--all', action='store_true', help='处理所有月份')
    run_parser.add_argument('--force', action='store_true', help='强制重新处理')
    run_parser.add_argument('--quiet', action='store_true', help='安静模式')
    
    # status 命令
    status_parser = subparsers.add_parser('status', help='查看系统状态')
    
    # web 命令
    web_parser = subparsers.add_parser('web', help='启动Web可视化服务器')
    web_parser.add_argument('--port', type=int, default=5000, help='服务器端口 (默认: 5000)')
    web_parser.add_argument('--debug', action='store_true', help='调试模式')
    
    # 解析参数
    args = parser.parse_args()
    
    # 确保目录存在
    ensure_dirs()
    
    # 执行命令
    if args.command == 'extract':
        cmd_extract(args)
    elif args.command == 'yoy':
        cmd_yoy(args)
    elif args.command == 'mom':
        cmd_mom(args)
    elif args.command == 'colors':
        cmd_colors(args)
    elif args.command == 'analyze':
        cmd_analyze(args)
    elif args.command == 'run':
        cmd_run(args)
    elif args.command == 'status':
        cmd_status(args)
    elif args.command == 'combos':
        cmd_combos(args)
    elif args.command == 'web':
        cmd_web(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
