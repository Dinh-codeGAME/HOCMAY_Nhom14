"""Bổ sung mẫu nền (non-face) từ Caltech-101 và đào mẫu nền khó (hard negative mining).

Chạy từ thư mục gốc dự án:  python them_du_lieu_nen.py
Đầu vào : data/metadata/caltech_nen_bosung.csv (ảnh đã lọc mặt người, đã duyệt)
Đầu ra  : data/processed/nonface_bosung.npz, nonface_bosung_metadata.csv
          reports/bosung/hard_negative.csv
Các tệp dữ liệu gốc KHÔNG bị sửa. Mẫu mới chỉ dùng để train; ảnh có
vai_tro = "danh_gia" (thuộc các nhóm ảnh khác hẳn) chỉ dùng để đo báo nhầm.
"""
from pathlib import Path
import hashlib
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from adaboost_numpy import AdaBoostNumpy
from face_detector import nms_boxes
from haar_extractor import extract_haar_features

SEED, SIZE = 42, 24
N_ROUNDS = 200            # số vòng boosting đã chọn bằng validation (khao_sat.csv)
CROPS_PER_IMAGE = 2       # mẫu nền cắt ngẫu nhiên trên mỗi ảnh
HARD_PER_IMAGE = 3        # số báo nhầm tối đa lấy từ một ảnh mỗi vòng
MINING_ROUNDS = 3
MIN_FACE, SCALE, STRIDE = 36, 1.25, 4

D, OUT = Path("data/processed"), Path("reports/bosung")
OUT.mkdir(parents=True, exist_ok=True)
X, y = np.load(D / "haar_features.npy"), np.load(D / "labels.npy")
sp = np.load(D / "split_indices.npz")
src = pd.read_csv("data/metadata/caltech_nen_bosung.csv", encoding="utf-8-sig")
src = src[src.trang_thai == "chap_nhan"]
train_src, eval_src = src[src.vai_tro == "train"], src[src.vai_tro == "danh_gia"]
assert not set(train_src.category) & set(eval_src.category)
rng = np.random.default_rng(SEED)


def gray(path):
    with Image.open(path) as im:
        return im.convert("L")


def windows(img):
    """Mọi cửa sổ 24x24 trên kim tự tháp ảnh, kèm hộp (x, y, cạnh) ở ảnh gốc."""
    patches, boxes, scale = [], [], 1.0
    while min(img.width, img.height) * scale >= SIZE:
        side = SIZE / scale
        if side >= MIN_FACE:
            a = np.asarray(img.resize((round(img.width * scale), round(img.height * scale)),
                                      Image.BILINEAR))
            if min(a.shape) < SIZE:
                break
            v = np.lib.stride_tricks.sliding_window_view(a, (SIZE, SIZE))[::STRIDE, ::STRIDE]
            gy, gx = np.mgrid[:v.shape[0], :v.shape[1]] * STRIDE
            patches.append(v.reshape(-1, SIZE, SIZE))
            boxes.append(np.c_[gx.ravel() / scale, gy.ravel() / scale,
                               np.full(gx.size, side)])
        scale /= SCALE
    if not patches:
        return np.empty((0, SIZE, SIZE), np.uint8), np.empty((0, 3))
    return np.concatenate(patches), np.concatenate(boxes)


def detect(model, img, thr=0.0):
    p, b = windows(img)
    if len(p) == 0:
        return p, b, np.empty(0), 0
    s = model.decision_function(extract_haar_features(p))
    k = s > thr
    return p[k], b[k], s[k], len(p)


def evaluate(name, model, n_added):
    r = dict(mo_hinh=name, mau_nen_them=n_added)
    sv, st = (model.decision_function(X[sp[k]]) for k in ("val", "test"))
    yv, yt = y[sp["val"]], y[sp["test"]]
    # Ngoài ngưỡng 0, so sánh ở ngưỡng giữ 95% và 85% khuôn mặt trên validation:
    # chỉ khi tỷ lệ phát hiện ngang nhau thì so sánh báo nhầm mới công bằng
    t95, t85 = (float(np.quantile(sv[yv == 1], q, method="lower")) - 1e-9 for q in (.05, .15))
    for tag, thr in (("nguong0", 0.0), ("DRval95", t95), ("DRval85", t85)):
        n_win = n_fp = n_box = 0
        for path in eval_src.source_path:
            _, b, s, n = detect(model, gray(path), thr)
            n_win += n; n_fp += len(s)
            if len(s):
                n_box += len(nms_boxes(np.c_[b, b[:, 2]], s, 0.3))
        r.update({f"DR_val_{tag}": (sv[yv == 1] > thr).mean(),
                  f"DR_test_{tag}": (st[yt == 1] > thr).mean(),
                  f"FPR_test_{tag}": (st[yt == 0] > thr).mean(),
                  f"FPR_cua_so_nen_{tag}": n_fp / n_win,
                  f"khung_bao_nham_moi_anh_{tag}": n_box / len(eval_src)})
    r["AUC_test"] = roc_auc_score(yt, st)
    print({k: round(v, 5) if isinstance(v, float) else v for k, v in r.items()}, flush=True)
    return r


def record(patch, row, box, kind):
    return dict(image=patch, source_image_id=row.source_image_id, category=row.category,
                kieu=kind, crop_x=round(float(box[0]), 1), crop_y=round(float(box[1]), 1),
                crop_side=round(float(box[2]), 1),
                sha256=hashlib.sha256(patch.tobytes()).hexdigest())


def fit(added):
    Xa = extract_haar_features(np.stack([r["image"] for r in added])) if added else X[:0]
    return AdaBoostNumpy(N_ROUNDS).fit(np.r_[X[sp["train"]], Xa],
                                       np.r_[y[sp["train"]], np.zeros(len(Xa), int)])


# Không nhận mẫu trùng pixel với bộ cũ hoặc trùng nhau
seen = {hashlib.sha256(p.tobytes()).hexdigest() for p in np.load(D / "images_24x24.npy")}
added = []


def add(rec):
    if rec["sha256"] not in seen:
        seen.add(rec["sha256"]); added.append(rec)


results = [evaluate("Ban đầu", (model := fit([])), 0)]
for row in train_src.itertuples():
    a = np.asarray(gray(row.source_path)); h, w = a.shape
    for _ in range(CROPS_PER_IMAGE):
        side = int(rng.integers(SIZE, max(SIZE, min(h, w) // 2) + 1))
        cx, cy = int(rng.integers(0, w - side + 1)), int(rng.integers(0, h - side + 1))
        add(record(cv2.resize(a[cy:cy + side, cx:cx + side], (SIZE, SIZE),
                              interpolation=cv2.INTER_AREA), row, (cx, cy, side), "ngau_nhien"))
model = fit(added)
results.append(evaluate("+ nền ngẫu nhiên", model, len(added)))
for t in range(1, MINING_ROUNDS + 1):
    for row in train_src.itertuples():
        p, b, s, _ = detect(model, gray(row.source_path))
        if len(s):
            keep = nms_boxes(np.c_[b, b[:, 2]], s, 0.3)[:HARD_PER_IMAGE]
            for i in keep:
                add(record(np.ascontiguousarray(p[i]), row, b[i], f"kho_vong{t}"))
    model = fit(added)
    results.append(evaluate(f"+ nền khó vòng {t}", model, len(added)))

images = np.stack([r.pop("image") for r in added])
np.savez_compressed(D / "nonface_bosung.npz", images=images,
                    features=extract_haar_features(images), labels=np.zeros(len(images), int))
meta = pd.DataFrame(added)
meta.insert(0, "label", 0); meta["split"] = "train"; meta["dataset"] = "Caltech-101"
meta["nguon_url"] = "https://data.caltech.edu/records/mzrjq-6wc02"
meta.to_csv(D / "nonface_bosung_metadata.csv", index=False, encoding="utf-8-sig")
pd.DataFrame(results).to_csv(OUT / "hard_negative.csv", index=False, encoding="utf-8-sig")
