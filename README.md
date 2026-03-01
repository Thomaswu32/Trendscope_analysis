# TrendScope — Fashion Trend Analysis System

An automated pipeline that ingests monthly fashion product images and produces data-driven trend reports — covering **color**, **garment category**, and **style attributes** — with a Flask web dashboard for interactive exploration.

![Dashboard Overview](assets/dashboard-overview.png)

---

## What It Does

Given a folder of clothing images organized by month (`YYYY-MM/`), TrendScope:

1. **Parses the human body** (SCHP) to isolate garment regions and filter out multi-person or non-clothing images.
2. **Extracts features** using OpenAI CLIP and FashionCLIP for zero-shot classification across 18 colors, 50+ garment categories, and 19 style attributes (neckline, sleeve, fit).
3. **Analyzes trends** — generates Year-over-Year (YoY) and Month-over-Month (MoM) comparison reports as JSON.
4. **Visualizes results** in a Flask web dashboard showing top trends, color distributions, and sample images.

---

## Pipeline Overview

```
Raw images (organized by month)
        │
        ▼
 Human Parsing (SCHP)          ← Filter multi-person / no-garment images
        │
        ▼
 Feature Extraction (CLIP)     ← Color · Garment Category · Style Attributes
        │
        ▼
 Tag JSON files per image
        │
        ▼
 Trend Analysis                ← YoY / MoM ranking + change detection
        │
        ▼
 Flask Web Dashboard           ← Interactive visualization
```

---

## Tech Stack

| Component | Technology |
|---|---|
| Garment segmentation | SCHP (Self-Correction for Human Parsing) |
| Color / category / style classification | OpenAI CLIP · FashionCLIP |
| Object detection | YOLOv5 |
| Face detection (filter) | DeepFace · MTCNN |
| Color analysis | Lab color space + K-means clustering |
| Web dashboard | Flask · Jinja2 |
| Deep learning backends | PyTorch · TensorFlow |
| Data processing | NumPy · Pandas · scikit-learn |

---

## Project Structure

```
trendscope2_clean/
├── main.py                        # CLI entrypoint
├── config.py                      # Global configuration constants
├── requirements.txt
├── models/
│   └── yolov5s.pt                 # Pre-trained YOLOv5 weights
├── src/trendscope/
│   ├── human_parser.py            # SCHP-based garment segmentation
│   ├── fashion_feature_extractor.py  # CLIP feature extraction
│   ├── color_analyzer.py          # Lab-space color classification
│   ├── combo_analyzer.py          # Category × attribute combination ranking
│   ├── trend_analyzer.py          # YoY / MoM trend computation
│   └── web_server.py              # Flask app
├── web/
│   ├── templates/                 # Jinja2 HTML templates
│   └── static/                    # CSS / JS assets
└── data/
    └── image_clean/               # Input: monthly image folders (YYYY-MM/)
```

---

## Setup

### 1. Clone and install dependencies

```bash
git clone https://github.com/<your-username>/trendscope.git
cd trendscope

conda env create -f environment.yml
conda activate trendscope

# Or with pip:
pip install -r requirements.txt
```

> **Note:** A CUDA-capable GPU is strongly recommended. CPU mode is supported but significantly slower.

### 2. Prepare image data

Organize your images into month folders under `data/image_clean/`:

```
data/image_clean/
├── 2024-12/
│   ├── img001.jpg
│   └── img002.jpg
└── 2025-01/
    └── img003.jpg
```

---

## Usage

### Feature Extraction

```bash
# Process specific months
python main.py extract --months 2025-01 2025-02

# Process all available months
python main.py extract --all

# Force re-process (overwrite existing tags)
python main.py extract --all --force
```

### Trend Analysis

```bash
# Year-over-Year report (compare 2025-03 vs 2024-03)
python main.py yoy --year 2025 --month 3

# Month-over-Month report (compare 2025-03 vs 2025-02)
python main.py mom --year 2025 --month 3

# Color distribution for a given month
python main.py colors --year 2025 --month 3
```

### Full Pipeline (extract + analyze)

```bash
python main.py run --months 2025-01 2025-02
```

### Launch Web Dashboard

```bash
python main.py web
# Open http://localhost:5000
```

---

## Configuration

All tunable parameters are in [`config.py`](config.py):

| Parameter | Default | Description |
|---|---|---|
| `DEVICE` | auto-detected | `"cuda"` or `"cpu"` |
| `BATCH_SIZE` | 8 (GPU) / 1 (CPU) | Images per batch |
| `COLOR_CONFIDENCE_THRESHOLD` | 0.6 | Min confidence for color label |
| `CATEGORY_CONFIDENCE_THRESHOLD` | 0.01 | Min confidence for garment category |
| `STYLE_CONFIDENCE_THRESHOLD` | 0.2 | Min confidence for style attribute |
| `TOP_K_TRENDS_PER_MONTH` | 10 | Top N trends displayed per month |
| `TOP_K_TREND_CHANGES` | 5 | Top N rising / falling trends shown |

---

## Classification Schema

**Colors (18):** black · grey · white · ivory · beige · brown · metallic · purple · blue · blue_green · green · yellow · orange · coral · pink · red · burgundy · other

**Garment Categories (50+):** T-shirts · shirts · sweaters · hoodies · coats · jackets · jeans · trousers · shorts · skirts (mini/midi/maxi) · dresses · jumpsuits · sets · and more

**Style Attributes:**
- Neckline: crew neck · v-neck · square neck · turtleneck · off-shoulder · halter
- Sleeve: sleeveless · short · ¾ · long · puff · bell · tight
- Fit: oversized · regular · slim · A-line · bodycon · straight

---

## License

MIT
