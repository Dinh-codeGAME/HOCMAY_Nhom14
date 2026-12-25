"""Hình ghép mẫu mặt và nền 24x24 của tập train. Chạy: python hinh_mau_du_lieu.py"""
import numpy as np
from kieu_hinh import plt

a, y, tr = np.load("data/processed/images_24x24.npy"), np.load("data/processed/labels.npy"), np.load("data/processed/split_indices.npz")["train"]
rng = np.random.default_rng(42); fig, ax = plt.subplots(1, 2, figsize=(9, 3.1))
for x, c, t in zip(ax, (1, 0), ("Khuôn mặt (nhãn 1)", "Không phải khuôn mặt (nhãn 0)")):
    s = a[rng.choice(tr[y[tr] == c], 24, replace=False)]; T = np.full((4*26 - 2, 6*26 - 2), 255, np.uint8)
    for i, p in enumerate(s): T[i//6*26:i//6*26 + 24, i % 6*26:i % 6*26 + 24] = p
    x.imshow(T, cmap="gray", vmin=0, vmax=255); x.axis("off"); x.set_title(t, fontsize=10)
fig.tight_layout(); fig.savefig("bao_cao/images/eda24_mau.png")
