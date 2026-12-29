import torch
from pathlib import Path
from transformers import AutoConfig

# ─── 路径 ────────────────────────────────────────────
ROOT_DIR   = Path(".")
DATA_DIR   = ROOT_DIR / "data/vbench"
VIDEO_DIR  = DATA_DIR / "videos"
LABEL_FILE = DATA_DIR / "labels/video_labels.csv"
OUTPUT_DIR = ROOT_DIR / "outputs"

# ─── 模型 ────────────────────────────────────────────
VIDEOMAE_MODEL = "MCG-NJU/videomae-large"   # 换模型只改这一行

# 从模型 config 自动读取 hidden_size，避免手写维度出错
# AutoConfig 只读 config.json，不加载权重，速度很快
FEATURE_DIM = int(AutoConfig.from_pretrained(VIDEOMAE_MODEL).hidden_size)

# ─── 视频参数 ─────────────────────────────────────────
NUM_FRAMES = 16
FRAME_SIZE = 224
BATCH_SIZE = 8

# ─── 设备 ─────────────────────────────────────────────
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")