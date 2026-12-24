"""Cắt ảnh mặt VUÔNG 24x24 từ LFW gốc (250x250), không lấy người thuộc val/test vào train.

Chạy: python tao_mat_vuong.py <thư mục chứa data/raw/faces> [thư mục xuất]
Ví dụ: python tao_mat_vuong.py C:/Users/mrddd/Documents/FaceDetection_Week4
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(sys.argv[1])
IN = Path("data/processed")
OUT = Path(sys.argv[2]) if len(sys.argv) > 2 else IN
X0, Y0, SIDE = 69, 72, 112

src = pd.read_csv("data/metadata/lfw_face_sources.csv", encoding="utf-8-sig")
src["fn"] = src.source_path.str.split("/").str[-1]
src = src.sort_values(["person_id", "fn"]).reset_index(drop=True)
# fetch_lfw_people xáo trộn ảnh bằng RandomState(42): tái tạo để biết ảnh lfw_i là tệp nào
idx = np.arange(len(src)); np.random.RandomState(42).shuffle(idx)
m = pd.read_csv(IN / "metadata.csv", encoding="utf-8-sig")
f = m[m.source == "LFW"].copy()
f["row_bo_cu"] = f.index
f["k"] = idx[f.source_id.str[4:].astype(int)]
f["pid"] = src.person_id.values[f.k]
assert (f.pid.str.replace("_", " ") == f.person_id).all()
hold = set(f[f.split != "train"].pid)
el = src[~src.person_id.isin(hold) & ~src.index.isin(f.k)]
new = el.sample(frac=1, random_state=42).groupby("person_id").head(4).head(3800)
job = pd.concat([f[["k", "pid", "split", "row_bo_cu"]],
                 pd.DataFrame(dict(k=new.index, pid=new.person_id, split="train_moi", row_bo_cu=-1))]).reset_index(drop=True)
job["source_path"] = src.source_path.values[job.k]
A = np.stack([np.asarray(Image.open(ROOT / p).convert("L")) for p in job.source_path])
sq = np.stack([np.asarray(Image.fromarray(a[Y0:Y0 + SIDE, X0:X0 + SIDE]).resize((24, 24), Image.BILINEAR)) for a in A])
ev = job.split.isin(["val", "test"]).values
job["crop_x"], job["crop_y"], job["crop_side"] = X0, Y0, SIDE
job["nguon_url"] = "http://vis-www.cs.umass.edu/lfw/"
job.rename(columns={"pid": "person_id"}).drop(columns="k").to_csv(OUT / "mat_vuong_metadata.csv", index=False, encoding="utf-8-sig")
np.savez_compressed(OUT / "mat_vuong.npz", images=sq, anh_day_du_val_test=A[ev], chi_so_val_test=np.flatnonzero(ev))
print("Đã tạo", len(job), "ảnh mặt:", job.split.value_counts().to_dict())
