"""Train lại với ảnh mặt cắt vuông + mẫu nền bổ sung, đánh giá trên ảnh đầy đủ.

Chạy từ thư mục gốc: python train_v2.py  (sau them_du_lieu_nen.py)
Ngưỡng chọn trên VALIDATION sao cho phát hiện >= 90% ảnh; test chỉ để báo cáo.
Một ảnh tính là phát hiện đúng nếu có khung với IoU >= 0,4 so với vùng mặt
chuẩn ở giữa ảnh LFW. Báo nhầm đo trên 157 ảnh nền thuộc các nhóm không dùng để train.
"""
from pathlib import Path
import time
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from adaboost_numpy import AdaBoostNumpy
from face_detector import nms_boxes
from haar_extractor import extract_haar_features

N_ROUNDS, MIN_FACE, SCALE, STRIDE, SIZE = 200, 36, 1.25, 4, 24
HARD_PER_IMAGE, MINING_ROUNDS, TARGET_DR, IOU_OK = 3, 2, 0.90, 0.4
GT = (69, 72, 112)
D, OUT = Path("data/processed"), Path("reports/bosung")
X, y = np.load(D / "haar_features.npy"), np.load(D / "labels.npy")
imgs, sp = np.load(D / "images_24x24.npy"), np.load(D / "split_indices.npz")
nen, mv = np.load(D / "nonface_bosung.npz"), np.load(D / "mat_vuong.npz")
mm = pd.read_csv(D / "mat_vuong_metadata.csv", encoding="utf-8-sig")
hold = set(mm[mm.split.isin(["val", "test"])].person_id)
assert not hold & set(mm[mm.split.isin(["train", "train_moi"])].person_id)
src = pd.read_csv("data/metadata/caltech_nen_bosung.csv", encoding="utf-8-sig")
src = src[src.trang_thai == "chap_nhan"]


def load(role):
    return [np.asarray(Image.open(p).convert("L")) for p in src[src.vai_tro == role].source_path]


bg_train, bg_eval = load("train"), load("danh_gia")
ev_split = mm.split.values[mv["chi_so_val_test"]]
full = mv["anh_day_du_val_test"]
lfw = {k: full[ev_split == k] for k in ("val", "test")}


def features(p, norm):
    """norm=True: chia cho độ lệch chuẩn của cửa sổ như Viola-Jones (bù sáng/tương phản)."""
    f = extract_haar_features(p)
    if norm:
        sd = p.reshape(len(p), -1).astype(np.float32).std(1) / 255
        f = f / np.maximum(sd, 10 / 255)[:, None]
    return f.astype(np.float32)


def windows(a):
    img = Image.fromarray(a); P, B, s = [], [], 1.0
    while min(img.size) * s >= SIZE:
        if SIZE / s >= MIN_FACE:
            r = np.asarray(img.resize((round(img.width * s), round(img.height * s)), Image.BILINEAR))
            if min(r.shape) < SIZE:
                break
            v = np.lib.stride_tricks.sliding_window_view(r, (SIZE, SIZE))[::STRIDE, ::STRIDE]
            gy, gx = np.mgrid[:v.shape[0], :v.shape[1]] * STRIDE
            P.append(v.reshape(-1, SIZE, SIZE))
            B.append(np.c_[gx.ravel() / s, gy.ravel() / s, np.full(gx.size, SIZE / s)])
        s /= SCALE
    if not P:
        return np.empty((0, SIZE, SIZE), np.uint8), np.empty((0, 3))
    return np.concatenate(P), np.concatenate(B)


def scores(m, norm, a):
    p, b = windows(a)
    return p, b, (m.decision_function(features(p, norm)) if len(p) else np.empty(0))


def iou_gt(b):
    x, yy, s = GT
    w = np.clip(np.minimum(b[:, 0] + b[:, 2], x + s) - np.maximum(b[:, 0], x), 0, None)
    h = np.clip(np.minimum(b[:, 1] + b[:, 2], yy + s) - np.maximum(b[:, 1], yy), 0, None)
    return w * h / (b[:, 2] ** 2 + s * s - w * h)


def nms(b, s):
    return b[nms_boxes(np.c_[b, b[:, 2]], s, 0.3)] if len(s) else b


def fit(face, neg, norm):
    P = np.concatenate([face, neg])
    return AdaBoostNumpy(N_ROUNDS).fit(features(P, norm), np.r_[np.ones(len(face), int), np.zeros(len(neg), int)])


def mine(face, neg, norm):
    for _ in range(MINING_ROUNDS):
        m, extra = fit(face, neg, norm), []
        for a in bg_train:
            p, b, s = scores(m, norm, a); k = np.flatnonzero(s > 0)
            if len(k):
                extra.append(p[k[nms_boxes(np.c_[b[k], b[k, 2]], s[k], 0.3)[:HARD_PER_IMAGE]]])
        if extra:
            neg = np.unique(np.concatenate([neg, *extra]), axis=0)
    return fit(face, neg, norm), neg


def evaluate(name, m, norm, nf, nn):
    best = []
    for a in lfw["val"]:
        _, b, s = scores(m, norm, a); best.append(s[iou_gt(b) >= 0.5].max())
    thr = float(np.quantile(best, 1 - TARGET_DR, method="lower")) - 1e-9
    r = dict(cau_hinh=name, so_mat=nf, so_nen=nn, nguong=thr)
    t0 = time.perf_counter()
    for tag, S in (("val", lfw["val"]), ("test", lfw["test"]), ("nen", bg_eval)):
        hit = extra = 0
        for a in S:
            _, b, s = scores(m, norm, a); k = s >= thr; q = nms(b[k], s[k])
            ok = iou_gt(q) >= IOU_OK if tag != "nen" and len(q) else np.zeros(len(q), bool)
            hit += ok.any(); extra += len(q) - ok.any()
        if tag != "nen":
            r[f"phat_hien_{tag}"] = hit / len(S); r[f"khung_thua_moi_anh_{tag}"] = extra / len(S)
        else:
            r["bao_nham_moi_anh_nen"] = extra / len(S)
    r["ms_moi_anh"] = 1000 * (time.perf_counter() - t0) / (len(full) + len(bg_eval))
    print({k: round(float(v), 4) if not isinstance(v, str) else v for k, v in r.items()}, flush=True)
    return r


tr = sp["train"]
meo, nen_cu = imgs[tr][y[tr] == 1], imgs[tr][y[tr] == 0]
vuong = mv["images"][(mm.split == "train").values]
vuong_them = mv["images"][mm.split.isin(["train", "train_moi"]).values]
nen_moi = np.concatenate([nen_cu, nen["images"]])
nen_nn = np.concatenate([nen_cu, nen["images"][(pd.read_csv(D / "nonface_bosung_metadata.csv", encoding="utf-8-sig").kieu == "ngau_nhien").values]])

res = []
for name, f, n, norm in [("1. Ban đầu (mặt méo, nền cũ)", meo, nen_cu, False),
                         ("2. Mặt méo + nền bổ sung", meo, nen_moi, False),
                         ("3. Mặt vuông + nền bổ sung", vuong, nen_moi, False),
                         ("4. Mặt vuông x4 + nền bổ sung", vuong_them, nen_moi, False)]:
    res.append(evaluate(name, fit(f, n, norm), norm, len(f), len(n)))
for name, norm in [("5. Như 4, đào lại nền khó", False), ("6. Như 5 + chuẩn hóa tương phản", True)]:
    m, neg = mine(vuong_them, nen_nn, norm)
    res.append(evaluate(name, m, norm, len(vuong_them), len(neg)))
    joblib.dump(dict(model=m, chuan_hoa=norm, nguong=res[-1]["nguong"]), f"models/demo/adaboost_v2_{name[0]}.joblib")
    if name[0] == "5":      # cấu hình được chọn, train_v3.py đọc tệp này
        joblib.dump(dict(model=m, chuan_hoa=norm, nguong=res[-1]["nguong"]), "models/demo/adaboost_v2.joblib")
pd.DataFrame(res).to_csv(OUT / "train_v2.csv", index=False, encoding="utf-8-sig")
