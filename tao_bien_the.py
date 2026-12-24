"""Tạo biến thể ảnh mặt để train v3: lật, xoay +-18 độ, dịch, đổi cỡ, đổi sáng, nhiễu.
Chạy: python tao_bien_the.py <thư mục chứa data/raw/faces> [tệp xuất]"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(sys.argv[1]); XUAT = sys.argv[2] if len(sys.argv) > 2 else "data/processed/mat_bien_the.npz"
j = pd.read_csv("data/processed/mat_vuong_metadata.csv", encoding="utf-8-sig"); r = np.random.default_rng(42)
o, src = [], []
for i in np.flatnonzero(j.split.isin(["train", "train_moi"])):
    im = Image.open(ROOT / j.source_path[i]).convert("L"); cx = 125
    if r.random() < .5:
        im = im.transpose(Image.FLIP_LEFT_RIGHT)
    im = im.rotate(float(r.uniform(-18, 18)), Image.BILINEAR, center=(cx, 128))
    s = 112 * r.uniform(.88, 1.15); x = cx + r.uniform(-7, 7); y = 128 + r.uniform(-7, 7)
    p = np.asarray(im.resize((24, 24), Image.BILINEAR, box=(x - s/2, y - s/2, x + s/2, y + s/2))).astype(np.float32) / 255
    g = np.linspace(-1, 1, 24) * r.uniform(-.25, .25)          # sáng lệch một bên
    p = np.clip(p ** r.uniform(.7, 1.5) * (1 + g) * r.uniform(.6, 1.15) + r.normal(0, r.uniform(0, .03), p.shape), 0, 1)
    o.append((p * 255).astype(np.uint8)); src.append(i)
np.savez_compressed(XUAT, images=np.stack(o), chi_so_mat_vuong=src); print("Đã tạo", len(o), "biến thể")
