"""Khảo sát tập ảnh con 24x24: phân bố lớp, ảnh trung bình, quan hệ đặc trưng - nhãn.

Quan hệ đặc trưng - nhãn chỉ tính trên TẬP TRAIN để không nhìn trước validation/test.
Chạy từ thư mục gốc: python eda_anh_con.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
from haar_extractor import PATTERNS, SPECS, get_feature_names
from kieu_hinh import MAU, plt

D, OUT, HINH = Path("data/processed"), Path("reports/bosung"), Path("bao_cao/images")
X, y = np.load(D / "haar_features.npy"), np.load(D / "labels.npy")
anh, sp = np.load(D / "images_24x24.npy"), np.load(D / "split_indices.npz")
tr = sp["train"]; Xtr, ytr, atr = X[tr], y[tr], anh[tr].astype(float)

# 1. Phân bố lớp theo tập
dem = pd.DataFrame({t: [int((y[sp[k]] == c).sum()) for c in (1, 0)]
                    for t, k in (("Train", "train"), ("Validation", "val"), ("Test", "test"))},
                   index=["face", "non-face"]).T
fig, ax = plt.subplots(figsize=(6.4, 2.9))
for i, (c, ten) in enumerate((("face", "Khuôn mặt"), ("non-face", "Không phải khuôn mặt"))):
    b = ax.bar(np.arange(3) + (i - .5) * .38, dem[c], .36, color=MAU[i], label=ten)
    ax.bar_label(b, padding=2, fontsize=9)
ax.set_xticks(range(3), dem.index); ax.set_ylabel("Số mẫu"); ax.grid(axis="x", visible=False)
ax.set_ylim(0, 1500); ax.legend(loc="upper right")
fig.savefig(HINH / "eda24_phan_bo_lop.png"); plt.close(fig)

# 2. Tương quan từng đặc trưng Haar với nhãn (hệ số point-biserial = Pearson với nhãn 0/1)
r = np.array([np.corrcoef(Xtr[:, j], ytr)[0, 1] for j in range(X.shape[1])])
ten = get_feature_names()
bang = pd.DataFrame(dict(dac_trung=ten, loai=[s[0] for s in SPECS], r=r)).assign(tri_tuyet_doi=np.abs(r))
bang.sort_values("tri_tuyet_doi", ascending=False).to_csv(OUT / "tuong_quan_nhan.csv", index=False, encoding="utf-8-sig")
nhom = bang.groupby("loai").tri_tuyet_doi.agg(["count", "mean", "max"])
nhom.to_csv(OUT / "tuong_quan_theo_loai.csv", encoding="utf-8-sig")

# 3. Ảnh trung bình, hai đặc trưng tương quan mạnh nhất (lấy khác loại để dễ đọc)
s = bang.sort_values("tri_tuyet_doi", ascending=False)
j1 = s.index[0]; j2 = s.index[(s.loai != s.loai.iloc[0]).values][0]
fig, ax = plt.subplots(2, 3, figsize=(8.6, 5.2), gridspec_kw=dict(width_ratios=[1, 1, 1.9]))
tb = [atr[ytr == 1].mean(0), atr[ytr == 0].mean(0)]
for h, j in enumerate((j1, j2)):
    kind, x0, y0, b = SPECS[j]
    for c, t in enumerate(("Mặt trung bình", "Nền trung bình")):
        a = ax[h, c]; a.imshow(tb[c], cmap="gray", vmin=40, vmax=200); a.set_xticks([]); a.set_yticks([]); a.grid(False)
        a.set_title(t, fontsize=9)
        for dx, dy, w in PATTERNS[kind]:
            a.add_patch(plt.Rectangle((x0 + dx * b - .5, y0 + dy * b - .5), b, b, ec=MAU[1 if w < 0 else 0],
                                      fc="none", lw=2, hatch="//" if w < 0 else None))
    a = ax[h, 2]; lo, hi = np.percentile(Xtr[:, j], [.5, 99.5]); bins = np.linspace(lo, hi, 40)
    for c, t in ((1, "Khuôn mặt"), (0, "Không phải khuôn mặt")):
        a.hist(Xtr[ytr == c, j], bins, density=True, histtype="step", lw=2, color=MAU[1 - c], label=t)
    a.set_title(f"{ten[j]}  (r = {r[j]:.2f})".replace(".", ","), fontsize=9)
    a.set_xlabel("Giá trị đặc trưng"); a.set_ylabel("Mật độ")
ax[0, 2].legend(fontsize=8)
fig.tight_layout(); fig.savefig(HINH / "eda24_dac_trung_nhan.png"); plt.close(fig)

# 4. Độ sáng, tương phản theo lớp và mức trùng lặp giữa các đặc trưng
C = np.corrcoef(Xtr.T); u = np.abs(C[np.triu_indices(len(C), 1)])
tk = dict(sang_mat=atr[ytr == 1].mean(), sang_nen=atr[ytr == 0].mean(),
          tuong_phan_mat=atr[ytr == 1].std((1, 2)).mean(), tuong_phan_nen=atr[ytr == 0].std((1, 2)).mean(),
          r_do_sang=np.corrcoef(atr.mean((1, 2)), ytr)[0, 1], r_tuong_phan=np.corrcoef(atr.std((1, 2)), ytr)[0, 1],
          so_dt_r_tren_05=int((np.abs(r) > .5).sum()), so_dt_r_duoi_01=int((np.abs(r) < .1).sum()),
          ty_le_cap_dt_tuong_quan_tren_08=(u > .8).mean(), so_cap=len(u))
pd.Series(tk).to_csv(OUT / "eda24_thong_ke.csv", header=["gia_tri"], encoding="utf-8-sig")
print(dem, "\n", nhom, "\n", s.head(6), "\n", pd.Series(tk))
