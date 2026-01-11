# -*- coding: utf-8 -*-
"""
Monthly combo ranking generator
--------------------------------
Reads `data/tags/image_tags_YYYY-MM.json`, filters valid samples, counts
combo frequency (color+category and color+category+top1 style), and writes
results to `data/trend_results/combo_ranking_YYYY-MM.json`.
The existing pipeline remains untouched.
"""

import os
import json
import random
from datetime import datetime
from typing import List, Dict, Optional

from .config import IMAGE_TAGS_ROOT, TREND_RESULTS_ROOT, format_month_string, ensure_dirs

# Tunable thresholds
MIN_COUNT = 1              # minimum occurrences
MIN_SHARE = 0.001         # minimum share (0.1%)
TOP_K = 20                 # max items per ranking
SAMPLE_PER_COMBO = 10      # sample images per combo


def load_image_tags(month_str: str) -> Optional[Dict]:
    """Load image tag file for a month."""
    path = os.path.join(IMAGE_TAGS_ROOT, f"image_tags_{month_str}.json")
    if not os.path.exists(path):
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def filter_valid(images: List[Dict]) -> List[Dict]:
    """Filter records to keep only valid, well-segmented, non-default labels."""
    return [
        img for img in images
        if not img.get("discard_flag", True)
        and img.get("segmentation_quality") != "failed"
        and img.get("primary_color") not in (None, "", "other_color")
        and img.get("main_category") not in (None, "", "other_apparel")
    ]


def select_style(tag: Dict) -> Optional[str]:
    """Pick top-1 style label if exists."""
    styles = tag.get("styles") or []
    return styles[0] if styles else None


def count_combos(valid: List[Dict], with_style: bool) -> List[Dict]:
    """Count combo frequencies and return sorted top list."""
    total = len(valid)
    if total == 0:
        return []

    counts = {}
    for tag in valid:
        color = tag.get("primary_color")
        cat = tag.get("main_category")
        if with_style:
            style = select_style(tag)
            if not style:
                continue
            key = (color, cat, style)
        else:
            key = (color, cat)
        counts[key] = counts.get(key, 0) + 1

    results = []
    for key, cnt in counts.items():
        share = cnt / total
        if cnt < MIN_COUNT or share < MIN_SHARE:
            continue
        if with_style:
            color, cat, style = key
            results.append({
                "primary_color": color,
                "main_category": cat,
                "style": style,
                "count": cnt,
                "share": share
            })
        else:
            color, cat = key
            results.append({
                "primary_color": color,
                "main_category": cat,
                "count": cnt,
                "share": share
            })

    results.sort(key=lambda x: x["count"], reverse=True)
    return results[:TOP_K]


def select_samples(valid: List[Dict], combo: Dict, with_style: bool) -> List[Dict]:
    """Pick sample images for a combo (paths ready for the Flask route)."""
    hits = []
    for tag in valid:
        color = tag.get("primary_color")
        cat = tag.get("main_category")
        if with_style:
            style = select_style(tag)
            if not style:
                continue
            if color == combo["primary_color"] and cat == combo["main_category"] and style == combo["style"]:
                hits.append(tag)
        else:
            if color == combo["primary_color"] and cat == combo["main_category"]:
                hits.append(tag)

    if len(hits) > SAMPLE_PER_COMBO:
        hits = random.sample(hits, SAMPLE_PER_COMBO)

    samples = []
    for tag in hits:
        image_id = tag.get("image_id", "")
        month = tag.get("month") or ""
        samples.append({
            "image_id": image_id,
            "path": f"/image/{month}/{image_id}",
            "styles": tag.get("styles", [])
        })
    return samples


def generate_combo_ranking(month_str: str) -> Optional[str]:
    """Generate combo ranking JSON for a given month string (YYYY-MM)."""
    ensure_dirs()
    data = load_image_tags(month_str)
    if not data:
        print(f"[combo] tags file not found for {month_str}")
        return None

    images = data.get("images", [])
    valid = filter_valid(images)
    total = len(valid)
    print(f"[combo] month {month_str}: total_valid={total}")

    top_cc = count_combos(valid, with_style=False)
    top_ccs = count_combos(valid, with_style=True)

    for combo in top_cc:
        combo["samples"] = select_samples(valid, combo, with_style=False)
    for combo in top_ccs:
        combo["samples"] = select_samples(valid, combo, with_style=True)

    output = {
        "month": month_str,
        "total_valid_samples": total,
        "top_color_category": top_cc,
        "top_color_category_style": top_ccs,
        "config": {
            "min_count": MIN_COUNT,
            "min_share": MIN_SHARE,
            "top_k": TOP_K,
            "samples_per_combo": SAMPLE_PER_COMBO
        },
        "generated_at": datetime.now().isoformat()
    }

    os.makedirs(TREND_RESULTS_ROOT, exist_ok=True)
    out_path = os.path.join(TREND_RESULTS_ROOT, f"combo_ranking_{month_str}.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output, f, ensure_ascii=False, indent=2)
    print(f"[combo] saved {out_path}")
    return out_path


def generate_for_month(year: int, month: int):
    """Helper: generate by year/month ints."""
    month_str = format_month_string(year, month)
    return generate_combo_ranking(month_str)
