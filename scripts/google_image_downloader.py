import os
import time
import hashlib
import requests
from urllib.parse import urlparse, quote, quote_plus
import sys
import argparse
from pathlib import Path

# 确保可以导入核心代码
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from trendscope.config import RAW_IMAGE_ROOT
# Selenium imports are optional for dry-run/test environments
SELENIUM_AVAILABLE = True
try:
    from selenium import webdriver
    from selenium.webdriver.common.by import By
    from selenium.webdriver.chrome.service import Service
    from selenium.webdriver.chrome.options import Options
    from selenium.webdriver.support.ui import WebDriverWait
    from selenium.webdriver.support import expected_conditions as EC
    from selenium.common.exceptions import TimeoutException, NoSuchElementException
except Exception:
    SELENIUM_AVAILABLE = False
import re
# Pillow (PIL) is optional for dry-run/test environments
PIL_AVAILABLE = True
try:
    from PIL import Image
except Exception:
    PIL_AVAILABLE = False
from io import BytesIO
from datetime import datetime

DEFAULT_START_DATE = "2024-01-01"
DEFAULT_END_DATE = "2024-01-31"

def parse_period_input(raw_text):
    """解析用户输入的时间范围。

    现在接受美式日期输入：M/D/YYYY,M/D/YYYY（例如 1/1/2024,1/31/2024 或 01/01/2024,01/31/2024）。
    为了兼容，也会尝试解析 ISO 格式 YYYY-MM-DD。函数返回内部使用的 ISO 日期字符串 (YYYY-MM-DD, YYYY-MM-DD)
    和一个布尔值表示是否使用了默认值。
    """
    text = (raw_text or "").strip()
    if not text:
        return DEFAULT_START_DATE, DEFAULT_END_DATE, True

    # 兼容中文逗号/分号/空格分隔
    normalized = text.replace("，", ",").replace("；", ",").replace(";", ",")
    parts = [p.strip() for p in normalized.split(",") if p.strip()]
    if len(parts) != 2:
        # 尝试用空格分隔
        parts = [p.strip() for p in normalized.split() if p.strip()]
    if len(parts) != 2:
        print("输入格式不正确，应为 M/D/YYYY,M/D/YYYY 或 YYYY-MM-DD,YYYY-MM-DD，已使用默认范围。")
        return DEFAULT_START_DATE, DEFAULT_END_DATE, True

    def _try_parse_date(s):
        # 优先尝试美式格式 M/D/YYYY（支持单/双位月份和日）
        for fmt in ("%m/%d/%Y", "%Y-%m-%d"):
            try:
                return datetime.strptime(s, fmt)
            except Exception:
                continue
        return None

    start_dt = _try_parse_date(parts[0])
    end_dt = _try_parse_date(parts[1])

    if not start_dt or not end_dt:
        print("日期解析失败，应为 M/D/YYYY,M/D/YYYY 或 YYYY-MM-DD,YYYY-MM-DD，已使用默认范围。")
        return DEFAULT_START_DATE, DEFAULT_END_DATE, True

    if start_dt > end_dt:
        print("开始日期晚于结束日期，已使用默认范围。")
        return DEFAULT_START_DATE, DEFAULT_END_DATE, True

    # 返回 ISO 格式字符串，内部其它逻辑继续使用 YYYY-MM-DD
    return start_dt.strftime("%Y-%m-%d"), end_dt.strftime("%Y-%m-%d"), False

def to_google_date_format(date_str):
    """将 YYYY-MM-DD 转为 Google cdr 参数需要的 M/D/YYYY"""
    try:
        return datetime.strptime(date_str, "%Y-%m-%d").strftime("%-m/%-d/%Y")
    except Exception:
        # 在部分平台不支持 %-m/%-d，用零填充作为回退
        try:
            return datetime.strptime(date_str, "%Y-%m-%d").strftime("%m/%d/%Y").lstrip("0").replace("/0", "/")
        except Exception:
            return "1/1/2024"

class GoogleImageDownloader:
    def __init__(self, period_label, date_min_display, date_max_display, google_cd_min, google_cd_max):
        print("初始化下载器...")
        self.downloaded_urls = set()  # URL去重
        self.downloaded_hashes = set()  # MD5哈希去重
        self.date_min_display = date_min_display
        self.date_max_display = date_max_display
        self.google_cd_min = google_cd_min
        self.google_cd_max = google_cd_max
        
        # 创建主数据文件夹
        self.data_raw_folder = Path(RAW_IMAGE_ROOT)
        self.data_raw_folder.mkdir(parents=True, exist_ok=True)
        print(f"✔ 数据源目录: {self.data_raw_folder}")
        
        # 按用户输入的时间范围创建文件夹
        self.date_folder_name = period_label
        self.date_folder_path = self.data_raw_folder / self.date_folder_name
        
        self.date_folder_path.mkdir(parents=True, exist_ok=True)
        print(f"✔ 日期文件夹: {self.date_folder_path}")
        
        print(f"图片将保存到: {self.date_folder_path}")
        print(f"目标时间范围: {self.date_min_display} - {self.date_max_display}")
        
        print("正在设置浏览器驱动...")
        self.setup_driver()
    
    def setup_driver(self):
        """设置Chrome浏览器驱动"""
        print("正在设置Chrome浏览器驱动...")

        if not SELENIUM_AVAILABLE:
            print("⚠️ selenium 未安装；浏览器驱动无法启动。若需完整运行，请安装 selenium 和 webdriver-manager。")
            return
        
        chrome_options = Options()
        # 基本设置
        chrome_options.add_argument('--no-sandbox')
        chrome_options.add_argument('--disable-dev-shm-usage')
        chrome_options.add_argument('--disable-gpu')
        chrome_options.add_argument('--window-size=1920,1080')
        
        # 反检测设置
        chrome_options.add_argument('--disable-blink-features=AutomationControlled')
        chrome_options.add_experimental_option("excludeSwitches", ["enable-automation"])
        chrome_options.add_experimental_option('useAutomationExtension', False)
        chrome_options.add_argument('--disable-extensions')
        chrome_options.add_argument('--disable-plugins')
        chrome_options.add_argument('--disable-images')  # 禁用图片加载以提高速度
        chrome_options.add_argument('--no-first-run')
        chrome_options.add_argument('--no-default-browser-check')
        chrome_options.add_argument('--disable-default-apps')
        
        # 用户代理设置
        chrome_options.add_argument('--user-agent=Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36')
        
        # 如果不想看到浏览器界面，可以取消下面这行的注释
        # chrome_options.add_argument('--headless')
        
        print("Chrome选项配置完成，正在启动浏览器...")
        
        try:
            # 方法1：尝试使用webdriver-manager自动管理ChromeDriver
            try:
                from webdriver_manager.chrome import ChromeDriverManager
                from selenium.webdriver.chrome.service import Service
                
                print("使用webdriver-manager自动下载ChromeDriver...")
                service = Service(ChromeDriverManager().install())
                self.driver = webdriver.Chrome(service=service, options=chrome_options)
                print("✔ Chrome浏览器启动成功（使用webdriver-manager）")
                
            except ImportError:
                # 方法2：使用系统PATH中的ChromeDriver
                print("webdriver-manager未安装，尝试使用系统PATH中的ChromeDriver...")
                self.driver = webdriver.Chrome(options=chrome_options)
                print("✔ Chrome浏览器启动成功（使用系统ChromeDriver）")
            
            # 设置额外的反检测措施
            self.driver.execute_script("Object.defineProperty(navigator, 'webdriver', {get: () => undefined})")
            
        except Exception as e:
            print(f"✗ Chrome驱动初始化失败: {e}")
            print("可能的解决方案:")
            print("1. 安装webdriver-manager: pip install webdriver-manager")
            print("2. 或者手动安装ChromeDriver:")
            print("   - 下载: https://chromedriver.chromium.org/")
            print("   - 确保ChromeDriver在PATH环境变量中")
            print("   - 检查ChromeDriver版本是否与Chrome浏览器匹配")
            raise
    
    def read_keywords(self, filename='Keywords.txt'):
        """读取关键词文件"""
        print(f"\n正在读取关键词文件: {filename}")
        
        # 检查文件是否存在
        if not os.path.exists(filename):
            print(f"✗ 文件 {filename} 不存在")
            print(f"当前工作目录: {os.getcwd()}")
            print(f"目录中的文件: {os.listdir('.')}")
            return []
        
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                keywords = [line.strip() for line in f if line.strip()]
            print(f"✔ 成功读取 {len(keywords)} 个关键词")
            
            # 显示前3个关键词作为预览
            if keywords:
                print("前3个关键词预览:")
                for i, keyword in enumerate(keywords[:3], 1):
                    print(f"  {i}. {keyword}")
                if len(keywords) > 3:
                    print(f"  ... 还有 {len(keywords) - 3} 个关键词")
            
            return keywords
        except Exception as e:
            print(f"✗ 读取文件时出错: {e}")
            return []
    
    def create_folder(self, keyword):
        """在日期文件夹内创建关键词文件夹"""
        folder_name = keyword  # 保持原样
        full_path = os.path.join(self.date_folder_path, folder_name)
        
        if not os.path.exists(full_path):
            os.makedirs(full_path)
            print(f"✔ 创建关键词文件夹: {full_path}")
        
        return full_path
    
    def get_image_search_url(self, keyword, source="google"):
        """根据不同来源构建对应的搜索/标签页面URL。

        说明:
        - google: 使用 Google 图片搜索（带日期范围等参数，保持原有行为）
        - pinterest: 使用 Pinterest 的站内搜索页面
        - instagram: 使用 Instagram 的标签页（基于 tag 搜索）
        """
        # Google 图片搜索（保留原有的 query/参数）
        if source == "google":
            base_url = "https://www.google.com/search"
            search_query = keyword
            url = f"{base_url}?q={quote(search_query)}&tbm=isch&tbs=cdr:1,cd_min:{self.google_cd_min},cd_max:{self.google_cd_max}&gl=us&hl=en"
            return url

        # Pinterest 站内搜索（返回 pins 搜索结果页）
        if source == "pinterest":
            # Pinterest 的搜索使用 query 参数，可以使用 quote_plus
            base_url = "https://www.pinterest.com/search/pins/"
            q = quote_plus(keyword)
            url = f"{base_url}?q={q}"
            return url

        # Instagram 标签页 (注意: Instagram 对未登录访问有限制)
        if source == "instagram":
            # 将关键字处理为 tag（移除空格并小写），对特殊字符进行编码
            tag = quote_plus(keyword.replace(' ', '').lower())
            url = f"https://www.instagram.com/explore/tags/{tag}/"
            return url

        # 默认回退到 Google
        base_url = "https://www.google.com/search"
        # 使用实例中的日期范围作为回退（避免硬编码日期）
        url = f"{base_url}?q={quote(keyword)}&tbm=isch&tbs=cdr:1,cd_min:{self.google_cd_min},cd_max:{self.google_cd_max}&gl=us&hl=en"
        return url
    
    def scroll_and_load_images(self, target_count=600):
        """滚动页面加载更多图片"""
        print(f"开始滚动加载图片，目标数量: {target_count}")
        
        try:
            last_height = self.driver.execute_script("return document.body.scrollHeight")
        except Exception as e:
            print(f"获取页面高度失败: {e}")
            return []
        
        image_urls = set()
        scroll_attempts = 0
        max_scroll_attempts = 20  # 限制滚动次数以避免无限循环
        
        while len(image_urls) < target_count and scroll_attempts < max_scroll_attempts:
            try:
                # 滚动到页面底部
                self.driver.execute_script("window.scrollTo(0, document.body.scrollHeight);")
                time.sleep(2)
                
                # 尝试点击"显示更多结果"按钮
                try:
                    show_more_button = self.driver.find_element(By.CSS_SELECTOR, 'input[value="显示更多结果"], input[value="Show more results"]')
                    if show_more_button.is_displayed():
                        show_more_button.click()
                        time.sleep(3)
                except NoSuchElementException:
                    pass
                except Exception as e:
                    print(f"点击显示更多按钮时出错: {e}")
                
                # 获取当前页面所有图片
                current_images = self.get_image_urls_from_page()
                image_urls.update(current_images)
                
                print(f"当前获取到 {len(image_urls)} 个图片URL (滚动次数: {scroll_attempts + 1})")
                
                # 检查是否还能继续滚动
                try:
                    new_height = self.driver.execute_script("return document.body.scrollHeight")
                    if new_height == last_height and len(current_images) == 0:
                        print("页面已无法继续加载更多内容")
                        break
                    last_height = new_height
                except Exception as e:
                    print(f"检查页面高度时出错: {e}")
                    break
                
                scroll_attempts += 1
                
                # 防止无限循环，获取足够多的候选URL
                if len(image_urls) > target_count * 3:
                    break
                    
            except Exception as e:
                print(f"滚动过程中出错: {e}")
                break
        
        return list(image_urls)[:target_count * 3]  # 返回足够的URL以便筛选
    
    def get_image_urls_from_page(self):
        """从当前页面提取图片URL"""
        image_urls = set()
        
        try:
            # 查找所有图片元素
            images = self.driver.find_elements(By.CSS_SELECTOR, 'img[data-src], img[src]')
            
            for img in images:
                # 尝试获取图片URL
                src = img.get_attribute('data-src') or img.get_attribute('src')
                if src and self.is_valid_image_url(src):
                    image_urls.add(src)
                    
            # 也尝试点击图片获取高清URL
            thumbnails = self.driver.find_elements(By.CSS_SELECTOR, 'div[data-ri] img')
            for i, thumb in enumerate(thumbnails[:50]):  # 限制点击数量以避免太慢
                try:
                    thumb.click()
                    time.sleep(0.5)
                    
                    # 查找大图
                    large_imgs = self.driver.find_elements(By.CSS_SELECTOR, 'img[jsname="kn3ccd"], img[jsname="HiaYvf"]')
                    for large_img in large_imgs:
                        src = large_img.get_attribute('src')
                        if src and self.is_valid_image_url(src):
                            image_urls.add(src)
                except:
                    continue
                    
        except Exception as e:
            print(f"提取图片URL时出错: {e}")
        
        return image_urls
    
    def is_valid_image_url(self, url):
        """检查是否为有效的图片URL"""
        if not url or url.startswith('data:'):
            return False
        
        # 检查URL格式
        try:
            parsed = urlparse(url)
            if not parsed.scheme or not parsed.netloc:
                return False
        except:
            return False
        
        # 检查是否为图片扩展名或包含图片相关参数
        image_extensions = ['.jpg', '.jpeg', '.png', '.gif', '.bmp', '.webp']
        url_lower = url.lower()
        
        return any(ext in url_lower for ext in image_extensions) or 'image' in url_lower
    
    def download_image(self, url, filepath, keyword):
        """下载单张图片"""
        try:
            # URL去重检查
            if url in self.downloaded_urls:
                return False, "URL重复"
            
            headers = {
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
            }
            
            response = requests.get(url, headers=headers, timeout=10, stream=True)
            response.raise_for_status()
            
            # 获取图片内容
            image_content = response.content
            
            # 检查文件大小（必须大于1KB）
            file_size = len(image_content)
            if file_size <= 1024:  # 1KB = 1024 bytes
                return False, f"文件太小 ({file_size} bytes < 1KB)"
            
            # MD5哈希去重检查
            image_hash = hashlib.md5(image_content).hexdigest()
            if image_hash in self.downloaded_hashes:
                return False, "内容重复"
            
            # 验证是否为有效图片
            try:
                img = Image.open(BytesIO(image_content))
                img.verify()
            except:
                return False, "无效图片格式"
            
            # 保存图片
            with open(filepath, 'wb') as f:
                f.write(image_content)
            
            # 记录已下载
            self.downloaded_urls.add(url)
            self.downloaded_hashes.add(image_hash)
            
            return True, f"下载成功 ({file_size} bytes)"
            
        except Exception as e:
            return False, f"下载失败: {str(e)}"
    
    def sanitize_filename(self, filename):
        """清理文件名，移除非法字符"""
        # 移除或替换非法字符
        illegal_chars = '<>:"/\\|?*'
        for char in illegal_chars:
            filename = filename.replace(char, '_')
        return filename
    
    def restart_driver(self):
        """重启浏览器驱动"""
        print("🔄 重启浏览器会话...")
        try:
            if hasattr(self, 'driver'):
                self.driver.quit()
        except:
            pass
        
        # 等待一下再重启
        time.sleep(3)
        self.setup_driver()
        print("✔ 浏览器重启成功")
    
    def ensure_driver_active(self):
        """确保浏览器驱动处于活动状态"""
        try:
            # 尝试执行一个简单的操作来检查会话是否有效
            self.driver.current_url
            return True
        except Exception as e:
            print(f"⚠️ 检测到浏览器会话异常: {e}")
            return False
    
    def download_images_for_keyword(self, keyword, source="google", target_count=600, max_retries=3):
        """为单个关键词从指定来源下载图片"""
        source_name = {
            "google": "Google",
            "pinterest": "Pinterest", 
            "instagram": "Instagram"
        }.get(source, source)
        
        print(f"\n开始处理关键词: {keyword} (来源: {source_name})")
        
        # 重试机制
        for retry in range(max_retries):
            try:
                # 检查浏览器会话是否有效
                if not self.ensure_driver_active():
                    print("浏览器会话无效，正在重启...")
                    self.restart_driver()
                
                # 创建文件夹（所有来源使用同一个文件夹）
                folder_path = self.create_folder(keyword)
                
                # 访问搜索页面
                search_url = self.get_image_search_url(keyword, source)
                print(f"访问搜索URL: {search_url}")
                
                self.driver.get(search_url)
                time.sleep(3)
                
                # 滚动并获取图片URL
                image_urls = self.scroll_and_load_images(target_count)
                print(f"获取到 {len(image_urls)} 个候选图片URL")
                
                if not image_urls:
                    print(f"关键词 '{keyword}' 在 {source_name} 中没有找到图片")
                    return
                
                # 下载图片
                downloaded_count = 0
                failed_count = 0
                
                # 为文件名创建安全的关键词
                safe_keyword = self.sanitize_filename(keyword.replace(' ', '_'))
                
                for i, url in enumerate(image_urls):
                    if downloaded_count >= target_count:
                        break
                    
                    # 获取文件扩展名
                    try:
                        parsed_url = urlparse(url)
                        path = parsed_url.path.lower()
                        if '.jpg' in path or '.jpeg' in path:
                            ext = '.jpg'
                        elif '.png' in path:
                            ext = '.png'
                        elif '.gif' in path:
                            ext = '.gif'
                        elif '.webp' in path:
                            ext = '.webp'
                        else:
                            ext = '.jpg'  # 默认扩展名
                    except:
                        ext = '.jpg'
                    
                    # 创建文件名，根据来源添加不同前缀
                    if source == "google":
                        filename = f"{safe_keyword}_{downloaded_count + 1:03d}{ext}"
                    else:
                        filename = f"{safe_keyword}_{source}_{downloaded_count + 1:03d}{ext}"
                    
                    filepath = os.path.join(folder_path, filename)
                    
                    # 下载图片
                    success, message = self.download_image(url, filepath, keyword)
                    
                    if success:
                        downloaded_count += 1
                        print(f"✔ 下载成功 ({downloaded_count}/{target_count}): {filename} - {message}")
                    else:
                        failed_count += 1
                        print(f"✗ {message}: {url[:100]}...")
                    
                    # 避免请求过于频繁
                    time.sleep(0.1)
                
                print(f"\n关键词 '{keyword}' ({source_name}) 完成:")
                print(f"  成功下载: {downloaded_count} 张")
                print(f"  失败/重复/太小: {failed_count} 张")
                
                if downloaded_count < target_count:
                    print(f"  ⚠️  注意: 仅下载了 {downloaded_count}/{target_count} 张图片")
                    print(f"      该关键词在 {source_name} 的可用图片数量不足")
                
                # 成功完成，退出重试循环
                return
                
            except Exception as e:
                error_msg = str(e)
                print(f"处理关键词 '{keyword}' ({source_name}) 时出错: {error_msg}")
                
                # 检查是否是会话错误
                if "invalid session id" in error_msg or "session not found" in error_msg or "chrome not reachable" in error_msg:
                    print(f"检测到浏览器会话错误，尝试重启浏览器 (重试 {retry + 1}/{max_retries})")
                    try:
                        self.restart_driver()
                    except Exception as restart_error:
                        print(f"重启浏览器失败: {restart_error}")
                        if retry == max_retries - 1:
                            print(f"已达到最大重试次数，跳过当前关键词")
                            return
                else:
                    print(f"非会话错误，跳过当前关键词")
                    return
                
                # 如果不是最后一次重试，等待后继续
                if retry < max_retries - 1:
                    wait_time = (retry + 1) * 5  # 递增等待时间
                    print(f"等待 {wait_time} 秒后重试...")
                    time.sleep(wait_time)
                else:
                    print(f"已达到最大重试次数 ({max_retries})，跳过当前关键词")
                    return
    
    def run(self):
        """主运行函数"""
        print("=== Google图片批量下载器 ===")
        print(f"目标: 每个关键词下载1800张图片 (>1KB)")
        print(f"来源: Google(600张) + Pinterest(600张) + Instagram(600张)")
        print(f"时间范围: {self.date_min_display} - {self.date_max_display}")
        print(f"保存位置: {self.date_folder_path}")
        print(f"增强功能: 自动错误恢复 + 浏览器重启")
        
        # 读取关键词
        keywords = self.read_keywords()
        if not keywords:
            print("没有找到关键词，程序退出")
            return
        
        try:
            # 处理每个关键词
            for i, keyword in enumerate(keywords, 1):
                print(f"\n{'='*80}")
                print(f"[{i}/{len(keywords)}] 开始处理关键词: {keyword}")
                print(f"{'='*80}")
                
                # 依次处理三个来源
                sources = [
                    ("pinterest", 600),
                ]
                
                for source_index, (source, target) in enumerate(sources):
                    # 下载当前来源的图片
                    self.download_images_for_keyword(keyword, source, target_count=target)
                    
                    # 在处理下一个来源前稍作休息
                    if source_index < len(sources) - 1:  # 不是最后一个来源
                        print(f"等待 2 秒后处理下一个来源...")
                        time.sleep(2)
                
                # 显示当前关键词的总结
                self.print_keyword_summary(keyword, i, len(keywords))
                
                # 每处理完一个关键词就重启浏览器，防止内存泄漏和会话问题
                if i < len(keywords):  # 不是最后一个关键词
                    print(f"关键词处理完成，重启浏览器以确保稳定性...")
                    try:
                        self.restart_driver()
                    except Exception as e:
                        print(f"重启浏览器时出错: {e}")
                        print("尝试继续处理下一个关键词...")
                    
                    print(f"等待 5 秒后处理下一个关键词...")
                    time.sleep(5)
            
            print(f"\n{'='*80}")
            print(f"=== 所有任务完成 ===")
            print(f"总共处理了 {len(keywords)} 个关键词")
            print(f"每个关键词目标: 1800张图片 (Google 600 + Pinterest 600 + Instagram 600)")
            print(f"理论总数: {len(keywords) * 1800} 张图片")
            print(f"时间范围: {self.date_min_display} - {self.date_max_display}")
            print(f"所有图片已保存到: {self.date_folder_path}")
            print(f"{'='*80}")
            
        except KeyboardInterrupt:
            print("\n用户中断了程序")
        except Exception as e:
            print(f"程序运行出错: {e}")
            import traceback
            traceback.print_exc()
        finally:
            # 关闭浏览器
            try:
                self.driver.quit()
                print("✔ 浏览器已关闭")
            except:
                pass
    
    def print_keyword_summary(self, keyword, current_num, total_num):
        """打印当前关键词的下载总结"""
        print(f"\n{'─'*60}")
        print(f"关键词 [{current_num}/{total_num}] '{keyword}' 全部完成")
        print(f"已完成: Google + Pinterest + Instagram 搜索")
        print(f"{'─'*60}")

def main():
    """主函数

    支持：
    - 命令行参数 --period / -p 指定时间范围 (格式: YYYY-MM-DD,YYYY-MM-DD)
    - 命令行参数 --test-open 进入测试模式（仅构建并在浏览器打开URL，用于验证）
    - 如果未提供 --period，则回退为交互式输入（保持原有行为）
    """
    parser = argparse.ArgumentParser(description='Google 图片批量下载器')
    parser.add_argument('--period', '-p', help='时间范围，格式: YYYY-MM-DD,YYYY-MM-DD', default=None)
    parser.add_argument('--test-open', dest='test_open', action='store_true', help='测试模式: 仅构建并打开URL')
    args = parser.parse_args()

    print("=== Google图片批量下载器启动 ===")
    print("正在检查依赖库...")

    # 如果是测试模式 (--test-open)，跳过严格的依赖检查以便做干运行
    if args.test_open:
        print("测试模式: 跳过依赖检查（仅构建并打印/打开URL，可能不会完整下载）")
    else:
        # 检查必要的依赖
        try:
            import selenium
            print("✔ selenium 已安装")
            import requests
            print("✔ requests 已安装")
            import PIL
            print("✔ pillow 已安装")
        except ImportError as e:
            print(f"✗ 缺少必要的依赖库: {e}")
            print("请安装: pip install selenium requests pillow")
            input("按Enter键退出...")
            return

    # 获取时间范围：优先使用命令行参数，其次是交互式输入
    if args.period:
        user_period = args.period
        print(f"使用命令行传入的时间范围: {user_period}")
    else:
        # 提示使用美式日期格式
        print("\n请输入时间范围，格式: M/D/YYYY,M/D/YYYY （美式，例如 1/1/2024,1/31/2024）")
        # 显示默认范围的美式示例
        try:
            default_example = f"{to_google_date_format(DEFAULT_START_DATE)},{to_google_date_format(DEFAULT_END_DATE)}"
        except Exception:
            default_example = f"{DEFAULT_START_DATE},{DEFAULT_END_DATE}"
        print(f"例如: {default_example}")
        print(f"直接回车使用默认范围: {DEFAULT_START_DATE},{DEFAULT_END_DATE}")
        user_period = input("时间范围: ")

    start_date, end_date, used_default = parse_period_input(user_period)
    if used_default and user_period.strip():
        print(f"已回退到默认范围: {DEFAULT_START_DATE} - {DEFAULT_END_DATE}")

    google_cd_min = to_google_date_format(start_date)
    google_cd_max = to_google_date_format(end_date)
    print(f"最终使用的时间范围: {start_date} - {end_date} (Google 参数: {google_cd_min} - {google_cd_max})")
    period_label = f"{start_date}_to_{end_date}".replace("/", "-")

    print("\n正在初始化下载器...")

    try:
        # 创建下载器实例
        downloader = GoogleImageDownloader(period_label, start_date, end_date, google_cd_min, google_cd_max)

        # TEST MODE: 仅打开第一个关键词在每个来源的搜索页并打印当前URL，方便验证URL构建
        if args.test_open:
            keywords = downloader.read_keywords()
            if not keywords:
                print("没有关键词可测试，退出")
            else:
                first = keywords[0]
                sources = ["pinterest"]
                print(f"测试模式: 使用关键词 '{first}' 打开各来源页面")
                for src in sources:
                    url = downloader.get_image_search_url(first, src)
                    print(f"构建的 URL ({src}): {url}")
                    # 仅当 selenium 可用且 driver 已初始化时尝试打开页面
                    if SELENIUM_AVAILABLE and hasattr(downloader, 'driver'):
                        try:
                            downloader.driver.get(url)
                            time.sleep(2)
                            try:
                                print(f"当前页面URL: {downloader.driver.current_url}")
                            except Exception:
                                print("无法读取当前URL（可能未完全加载或受限）")
                        except Exception as e:
                            print(f"打开 {src} 时出错: {e}")
                    else:
                        print(f"跳过打开页面（selenium 未可用或驱动未初始化）")

            # 关闭浏览器并退出测试
            try:
                downloader.driver.quit()
            except:
                pass
            return

        # 正常运行
        downloader.run()
    except Exception as e:
        print(f"✗ 程序运行出错: {e}")
        import traceback
        print("详细错误信息:")
        traceback.print_exc()
        input("按Enter键退出...")
        return

if __name__ == "__main__":
    main()
