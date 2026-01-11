# -*- coding: utf-8 -*-
"""
配置常量模块
集中管理所有配置参数，便于调整和维护
"""

import os
from pathlib import Path
import torch

# ============================================================================
# 路径配置
# ============================================================================

# 仓库根路径（src/trendscope/config.py -> repo root）
REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "trendscope"

# 数据目录
DATA_ROOT = REPO_ROOT / "data"
RAW_IMAGE_ROOT = DATA_ROOT / "raw"
IMAGE_CLEAN_ROOT = DATA_ROOT / "image_clean"
IMAGE_TAGS_ROOT = DATA_ROOT / "tags"
TREND_RESULTS_ROOT = DATA_ROOT / "trend_results"
REJECTED_IMAGE_ROOT = DATA_ROOT / "rejected"

# 模型目录
MODEL_ROOT = REPO_ROOT / "models"
MODEL_CACHE_DIR = MODEL_ROOT / "cache"

# ============================================================================
# 设备配置
# ============================================================================

# 自动检测 GPU/CPU
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 批处理大小（GPU时可以增大）
BATCH_SIZE = 8 if DEVICE == "cuda" else 1

# ============================================================================
# 颜色标签体系
# ============================================================================

# 基础色标签集合（13种）
BASE_COLORS = [
    "black",
    "grey",
    "white",
    "ivory",
    "beige",
    "brown",
    "metallic",
    "purple",
    "blue",
    "blue_green",   # display as "Blue/Green" in UI if needed
    "green",
    "yellow",
    "orange",
    "coral",
    "pink",
    "red",
    "burgundy",
    "other_color"
]

# 基础色在Lab色彩空间中的中心点（优化版）
BASE_COLOR_LAB_CENTERS = {
    # --- 无彩色系 (Achromatic) ---
    "black":     (0,   0,   0),
    "grey":      (53,  0,   0),    # 稍微提亮一点，避免和深色混淆
    "white":     (100, 0,   0),
    
    # "Metallic" 在颜色空间里其实就是银灰色
    "metallic":  (78,  0,   0),    # 对应 Silver

    # --- 暖浅色系 (Light Warm) ---
    "ivory":     (96, -2,  10),    # a微负(绿/中性)防止偏粉，b偏黄。Warm white.
    "beige":     (85,  2,  18),    # 米色：高亮，微红，中黄
    "brown":     (45,  15, 35),    # 棕色：降低了饱和度，避免和 Orange 撞车

    # --- 红色系 (Reds) ---
    "burgundy":  (25,  45,  15),   # 酒红：压低亮度(L25)，强调深沉
    "red":       (50,  65,  45),   # 正红：保持高饱和
    "pink":      (75,  35,  5),    # 粉色：b值降低(5)以远离 Coral/Orange，a值高(35)保持粉嫩
    
    # --- 橙/黄/珊瑚 (Danger Zone) ---
    "coral":     (68,  45,  35),   # 珊瑚：介于粉和橙之间。
    "orange":    (62,  40,  65),   # 橙色：提高b值(65)，让它比 Coral 更黄
    "yellow":    (90, -5,  85),    # 黄色：a接近0或微负，b极大(85)

    # --- 冷色系 (Cool) ---
    "green":     (50, -50, 40),    # 绿色：b值设为40，偏草绿/暖绿，比较符合服装常见的绿
    "blue_green":(48, -35, -10),   # 蓝绿/Teal：很好的过渡色
    "blue":      (35,  0,  -60),   # 蓝色：a归零防止偏紫，L降到35以覆盖一部分Navy，b极负
    "purple":    (40,  50, -35),   # 紫色：高a负b
}

# ============================================================================
# 服装种类标签体系
# ============================================================================

# 上装类别
TOP_CATEGORIES = [
    "t_shirt",
    "shirt_blouse",
    "sweater",
    "hoodie",
    "cardigan",
    "blazer",
    "coat",
    "jacket",
    "tank_top",
    "sweatshirt",
    "vest",
    "bodysuit",
    "sports_jersey",
    "bra",
    "undershirt",
    "chemise",
    "robe",
    "sleep_top",
    "sleep_shirt_nightgown",
    "sleeper",
    "slip",
    "swim_top",
]

# 下装类别
BOTTOM_CATEGORIES = [
    "jeans",
    "pants_trousers",
    "shorts",
    "skirt_mini",
    "skirt_midi",
    "skirt_maxi",
    "leggings",
    "snow_pants",
    "sleep_bottom",
    "underwear_bottom",
    "swim_bottom",
    "tights",
]

# 连衣裙/套装类别
DRESS_CATEGORIES = [
    "dress_mini",
    "dress_midi",
    "dress_maxi",
    "jumpsuit",
    "set_suit",
    "romper",
    "overalls",
    "sleep_set",
    "swim_one_piece",
]

# 所有服装类别（用于分类）
ALL_GARMENT_CATEGORIES = TOP_CATEGORIES + BOTTOM_CATEGORIES + DRESS_CATEGORIES + ["other_apparel"]

# 服装类别对应的CLIP文本描述
CATEGORY_PROMPTS = {
    # 上装
    "t_shirt": "a photo of a t-shirt top, short sleeves, crew neck casual tee",
    "shirt_blouse": "a photo of a blouse or button-down shirt, collar, visible buttons, long or short sleeves",
    "sweater": "a photo of a knitted sweater or pullover, visible knit texture, ribbed cuffs",
    "hoodie": "a photo of a hoodie sweatshirt with a hood, often with drawstrings and a kangaroo pocket",
    "cardigan": "a photo of a cardigan sweater, open-front knit, often with buttons",
    "blazer": "a photo of a tailored blazer jacket, structured shoulders, lapels, suit-style jacket",
    "coat": "a photo of a long coat or overcoat, knee-length or longer outerwear",
    "jacket": "a photo of a short jacket, hip-length outerwear, such as bomber, denim, leather, or lightweight casual jacket",
    "tank_top": "a photo of a tank top, sleeveless top with shoulder straps, casual sleeveless shirt",
    "sweatshirt": "a photo of a crewneck sweatshirt, long sleeves, no hood, fleece or jersey fabric",
    "vest": "a photo of a sleeveless vest or waistcoat worn over a shirt, no sleeves, structured layer",
    "bodysuit": "a photo of a bodysuit top, tight-fitting one-piece upper garment with snaps at the bottom",
    "sports_jersey": "a photo of a sports jersey top, athletic shirt with team logo or player number",
    "bra": "a photo of a bra or sports bra, lingerie top with cups or elastic band",
    "undershirt": "a photo of a plain base-layer undershirt, simple thin top worn under other clothing",
    "chemise": "a photo of a lingerie chemise, silky slip-like nightwear with delicate straps and lace",
    "robe": "a photo of a robe, wrap-style loungewear with a belt, bathrobe or kimono robe",
    "sleep_top": "a photo of a pajama top, sleepwear shirt, soft fabric, often button front or loose fit",
    "sleep_shirt_nightgown": "a photo of a nightgown or sleep shirt, loose sleeping dress or long sleep tee",
    "sleeper": "a photo of a one-piece sleeper pajamas, onesie sleepwear, long sleeves and legs",
    "slip": "a photo of a lingerie slip dress, simple silky underdress, often spaghetti straps",
    "swim_top": "a photo of a bikini top or swim top, swimsuit bra-style top for swimming",
    
    # 下装
    "jeans": "a photo of denim jeans, blue or black denim pants, visible denim texture and seams",
    "pants_trousers": "a photo of trousers or slacks, tailored pants, crease line, formal pants",
    "shorts": "a photo of shorts, short-length pants ending above the knee",
    "skirt_mini": "a photo of a mini skirt, very short skirt above the knee",
    "skirt_midi": "a photo of a midi skirt, skirt length below the knee to mid-calf",
    "skirt_maxi": "a photo of a maxi skirt, long skirt to ankle or floor length",
    "leggings": "a photo of leggings, thick stretchy yoga pants, athletic fitted leggings, not stockings",
    "snow_pants": "a photo of snow pants or ski pants, thick insulated waterproof pants for winter sports",
    "sleep_bottom": "a photo of pajama bottoms, sleep pants or sleep shorts, soft loungewear",
    "underwear_bottom": "a photo of underwear bottoms, panties, briefs, thong lingerie",
    "swim_bottom": "a photo of bikini bottoms or swim briefs, swimsuit bottom for swimming",
    "tights": "a photo of tights or pantyhose, sheer or opaque stockings covering the legs",
    
    # 连衣裙/套装
    "dress_mini": "a photo of a mini dress, short dress above the knee",
    "dress_midi": "a photo of a midi dress, dress length knee to mid-calf",
    "dress_maxi": "a photo of a maxi dress, long dress to ankle or floor length",
    "jumpsuit": "a photo of a jumpsuit, one-piece outfit with long pants",
    "set_suit": "a photo of a matching two-piece set, coordinated top and bottom in the same fabric",
    "romper": "a photo of a romper, one-piece outfit with shorts",
    "overalls": "a photo of overalls or dungarees, bib front with shoulder straps, often denim",
    "sleep_set": "a photo of a matching pajama set, sleepwear top and bottom together",
    "swim_one_piece": "a photo of a one-piece swimsuit, maillot, single-piece swimwear",
    
    # 其他
    "other_apparel": "a photo of non-apparel items, accessories, or unclear clothing that does not fit the listed categories",
}


# ============================================================================
# 版型标签体系（多标签）
# ============================================================================

# 领型标签
NECKLINE_STYLES = [
    "crew_neck",
    "v_neck",
    "square_neck",
    "turtleneck",
    "off_shoulder",
    "halter",
]

# 袖型标签
SLEEVE_STYLES = [
    "sleeveless",
    "short_sleeves",
    "three_quarter_sleeves",
    "long_sleeves",
    "puff_sleeves",
    "bell_sleeves",
    "tight_sleeves",
]

# 整体版型标签
FIT_STYLES = [
    "oversized",
    "regular_fit",
    "slim_fit",
    "a_line",
    "bodycon",
    "straight",
]

# 所有版型标签
ALL_STYLE_LABELS = NECKLINE_STYLES + SLEEVE_STYLES + FIT_STYLES

# 版型标签对应的CLIP文本描述
STYLE_PROMPTS = {
    # 领型
    "crew_neck": "clothing with a crew neck or round neckline",
    "v_neck": "clothing with a V-neck or V-shaped neckline",
    "square_neck": "clothing with a square neckline",
    "turtleneck": "clothing with a turtleneck or high neck",
    "off_shoulder": "off-shoulder clothing or off-the-shoulder top",
    "halter": "halter neck clothing or halter top",
    # 袖型
    "sleeveless": "sleeveless clothing or tank top style",
    "short_sleeves": "clothing with short sleeves",
    "three_quarter_sleeves": "clothing with three-quarter length sleeves",
    "long_sleeves": "clothing with long sleeves",
    "puff_sleeves": "clothing with puff sleeves or puffy sleeves",
    "bell_sleeves": "clothing with bell sleeves or flared sleeves",
    "tight_sleeves": "clothing with tight or fitted sleeves",
    # 整体版型
    "oversized": "oversized or loose-fitting clothing",
    "regular_fit": "regular fit clothing",
    "slim_fit": "slim fit or fitted clothing",
    "a_line": "A-line silhouette clothing",
    "bodycon": "bodycon or body-hugging clothing",
    "straight": "straight cut or straight silhouette clothing",
}

# ============================================================================
# 阈值配置
# ============================================================================

# 颜色置信度阈值
COLOR_CONFIDENCE_THRESHOLD = 0.6

# 服装种类置信度阈值（经测试0.05效果最佳）
CATEGORY_CONFIDENCE_THRESHOLD = 0.001

# 版型标签置信度阈值
STYLE_CONFIDENCE_THRESHOLD = 0.01

# 多色判定阈值：各颜色占比均 > 此值且差异 < MULTICOLOR_DIFF_THRESHOLD
MULTICOLOR_RATIO_THRESHOLD = 0.20
MULTICOLOR_DIFF_THRESHOLD = 0.10

# ============================================================================
# 聚类参数
# ============================================================================

# 颜色聚类数量
COLOR_K_CLUSTERS = 3

# ============================================================================
# 趋势分析参数
# ============================================================================

# 每月Top N趋势数量（用于无对比数据时的回退显示）
TOP_K_TRENDS_PER_MONTH = 10

# 趋势变化分析：显示增长/下降最多的前N个组合
TOP_K_TREND_CHANGES = 5

# 最小出现次数阈值（低于此值不参与趋势变化计算）
MIN_OCCURRENCE_THRESHOLD = 3

# 每个趋势的样例图片数量
NUM_SAMPLE_IMAGES_PER_TREND = 10

# 每张图片最多的版型标签数量
MAX_STYLES_PER_IMAGE = 5

# ============================================================================
# 人体解析配置
# ============================================================================

# SCHP模型的服装类别映射
# SCHP输出20个类别，这里映射到我们关心的服装区域
SCHP_LABEL_MAP = {
    0: "background",
    1: "hat",
    2: "hair",
    3: "sunglasses",
    4: "upper_clothes",    # 上衣 -> 我们关心的
    5: "skirt",            # 裙子 -> 我们关心的
    6: "pants",            # 裤子 -> 我们关心的
    7: "dress",            # 连衣裙 -> 我们关心的
    8: "belt",
    9: "left_shoe",
    10: "right_shoe",
    11: "face",
    12: "left_leg",
    13: "right_leg",
    14: "left_arm",
    15: "right_arm",
    16: "bag",
    17: "scarf",
    18: "coat",            # 外套 -> 我们关心的
    19: "socks",
}

# 我们关心的服装区域ID列表
GARMENT_LABEL_IDS = [4, 5, 6, 7, 18]  # upper_clothes, skirt, pants, dress, coat

# 多女性主体阈值（检测到的女性数量 >= 此值则丢弃）
MULTI_FEMALE_THRESHOLD = 2

# ============================================================================
# 日志配置
# ============================================================================

# 日志级别
LOG_LEVEL = "INFO"

# 是否显示进度条
SHOW_PROGRESS_BAR = True

# 每处理多少张图片打印一次进度
PROGRESS_LOG_INTERVAL = 100

# ============================================================================
# 辅助函数
# ============================================================================

def ensure_dirs():
    """确保所有必要的目录存在"""
    dirs = [
        DATA_ROOT,
        RAW_IMAGE_ROOT,
        IMAGE_CLEAN_ROOT,
        IMAGE_TAGS_ROOT,
        TREND_RESULTS_ROOT,
        REJECTED_IMAGE_ROOT,
        MODEL_ROOT,
        MODEL_CACHE_DIR,
    ]
    for d in dirs:
        Path(d).mkdir(parents=True, exist_ok=True)


def get_month_folders():
    """获取 data/clean 下所有月份文件夹"""
    if not os.path.exists(IMAGE_CLEAN_ROOT):
        return []
    
    folders = []
    for name in os.listdir(IMAGE_CLEAN_ROOT):
        path = os.path.join(IMAGE_CLEAN_ROOT, name)
        if os.path.isdir(path):
            # 验证是否符合 YYYY-MM 格式
            parts = name.split("-")
            if len(parts) >= 2:
                try:
                    year = int(parts[0])
                    month = int(parts[1])
                    if 2000 <= year <= 2100 and 1 <= month <= 12:
                        folders.append(name)
                except ValueError:
                    continue
    
    return sorted(folders)


def parse_month_string(month_str):
    """解析月份字符串，返回 (year, month)"""
    # 支持格式: "2025-03", "2025-3", "202503"
    month_str = month_str.strip()
    
    if "-" in month_str:
        parts = month_str.split("-")
        year = int(parts[0])
        month = int(parts[1])
    elif len(month_str) == 6:
        year = int(month_str[:4])
        month = int(month_str[4:])
    else:
        raise ValueError(f"无法解析月份字符串: {month_str}")
    
    return year, month


def format_month_string(year, month):
    """格式化月份字符串"""
    return f"{year}-{month:02d}"


# 初始化时确保目录存在
ensure_dirs()
