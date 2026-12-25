"""Đánh giá trên ẢNH THỰC: 435 ảnh nhóm Faces của Caltech-101, có khung gán sẵn.

- Không ảnh nào của nhóm này được dùng để train, chọn ngưỡng hay chọn mô hình.
- Ngưỡng và số láng giềng chọn trên validation LFW rồi GIỮ NGUYÊN.
- Khung gốc của Caltech bao cả đầu lẫn tóc, còn các bộ phát hiện trả về vùng mắt-mũi-miệng.
  Vì vậy vùng mặt chuẩn được suy ra bằng công thức cố định, đặt trước khi chạy:
  hình vuông cạnh 0,8 x rộng, tâm ở giữa theo chiều ngang và 0,63 x cao theo chiều dọc.
- Đúng nếu IoU >= 0,4 với vùng mặt chuẩn; mỗi mặt chỉ ghép một khung, khung còn lại tính là thừa.

Chạy từ thư mục gốc: python danh_gia_anh_thuc.py
"""
from pathlib import Path
import sys
import time
import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw
from adaboost_numpy import AdaBoostNumpy
from bo_phat_hien import BoPhatHien, gop, iou
from haar_extractor import PATTERNS, SPECS, extract_haar_features
from kieu_hinh import MAU, plt

D, OUT, HINH, MOD = Path("data/processed"), Path("reports/bosung"), Path("bao_cao/images"), Path("models/demo")
ANH = Path("data/raw/faces/caltech_faces")
QUET, GT_LFW, NGUONG_IOU = dict(mat_nho_nhat=60, he_so=1.1, buoc=2), np.array([69, 72, 112.0]), 0.4
cv2.setNumThreads(1)


def ngan_hang_258():
    return np.array([[(x + dx*b, y + dy*b, b, b, k / ((1 if kd in ("two_x", "two_y") else 2)*b*b)) for dx, dy, k in PATTERNS[kd]]
                     + [(0, 0, 0, 0, 0)]*(4 - len(PATTERNS[kd])) for kd, x, y, b in SPECS])


def luu_258(path, stumps, mat_val):
    """Đổi AdaBoost 258 đặc trưng sang định dạng của BoPhatHien (có mốc loại sớm như v3)."""
    F = extract_haar_features(mat_val); j = [s[0] for s in stumps]; thr, pol, al = (np.array([s[i] for s in stumps]) for i in (1, 2, 3))
    cum = np.cumsum(al * np.where(F[:, j] > thr, pol, -pol), axis=1); moc = np.array([m for m in (10, 25, 50, 100, 150) if m < len(j)])
    np.savez(path, o=ngan_hang_258()[j], thr=thr, pol=pol, alpha=al, chuan_hoa=False, moc=moc,
             nguong_moc=np.quantile(cum[:, moc - 1], .005, axis=0, method="lower") - 1e-6, nguong=0.0, lang_gieng=3)


def dem(bo, chuan, t, k):
    """bo: danh sách (hộp, điểm). Trả về số ảnh phát hiện đúng và số khung thừa."""
    dung = thua = 0
    for (b, s), g in zip(bo, chuan):
        h, _ = gop(b[s >= t], s[s >= t], k); ok = len(h) > 0 and (iou(g, h) >= NGUONG_IOU).any()
        dung += bool(ok); thua += len(h) - bool(ok)
    return dung, thua


def chon_tren_val(m, val):
    """Cùng quy tắc với chon_nguong_v3.py. Nếu không đạt 95% thì hạ mục tiêu từng 5%."""
    im = lambda a, g: np.asarray(Image.fromarray(a).rotate(g, Image.BILINEAR, center=(125, 128)))
    bo = [m.quet_doi_xung(x, nguong=-1.5, **QUET)[:2] for a in val for x in (a, im(a, 15), im(a, -15), (a*.4).astype(np.uint8))]
    chuan = [GT_LFW]*len(bo)
    for muc in (.95, .90, .85, .80):
        tot = None
        for k in (3, 5, 8, 12, 16):
            for t in np.linspace(2, -1.5, 71):
                d, e = dem(bo, chuan, t, k)
                if d / len(bo) >= muc:
                    if tot is None or e < tot[0]: tot = (e, float(t), k)
                    break
        if tot: return tot[1], tot[2], muc
    sys.exit("Không đạt 80% trên validation")


def wilson(k, n, z=1.96):
    p = k/n; c = (p + z*z/2/n)/(1 + z*z/n); h = z*np.sqrt(p*(1-p)/n + z*z/4/n/n)/(1 + z*z/n); return c - h, c + h


if __name__ == "__main__":
    X, y, sp = np.load(D/"haar_features.npy"), np.load(D/"labels.npy"), np.load(D/"split_indices.npz")
    imgs = np.load(D/"images_24x24.npy"); mv = np.load(D/"mat_vuong.npz")
    mm = pd.read_csv(D/"mat_vuong_metadata.csv", encoding="utf-8-sig"); es = mm.split.values[mv["chi_so_val_test"]]
    val = mv["anh_day_du_val_test"][es == "val"]
    luu_258(MOD/"adaboost_v1.npz", AdaBoostNumpy(200).fit(X[sp["train"]], y[sp["train"]]).stumps_, imgs[sp["val"]][y[sp["val"]] == 1])
    luu_258(MOD/"adaboost_v2.npz", joblib.load(MOD/"adaboost_v2.joblib")["model"].stumps_, mv["images"][(mm.split == "val").values])

    kh = pd.read_csv("data/metadata/caltech_faces_khung.csv", encoding="utf-8-sig")
    anh = [Image.open(ANH/t).convert("L") for t in kh.ten_anh]; A = [np.asarray(a) for a in anh]
    chuan = [np.array([r.x + r.rong/2 - .4*r.rong, r.y + .63*r.cao - .4*r.rong, .8*r.rong]) for r in kh.itertuples()]
    n, res, tung, froc = len(A), [], {}, []
    TEN = {"v1": "Ban đầu (v1)", "v2": "Thêm dữ liệu (v2)", "v3": "Cuối cùng (v3)"}
    for v, ten in TEN.items():
        m = BoPhatHien(MOD/f"adaboost_{v}.npz")
        t, k, muc = (m.nguong, m.lang_gieng, .95) if v == "v3" else chon_tren_val(m, val)
        bo, giay = [], []
        for a in A:
            t0 = time.perf_counter(); b, s, _ = m.quet_doi_xung(a, nguong=t, **QUET); h, _ = gop(b, s, k); giay.append(time.perf_counter() - t0)
            bo.append(h)
        ok = np.array([len(h) > 0 and (iou(g, h) >= NGUONG_IOU).any() for h, g in zip(bo, chuan)]); thua = np.array([len(h) for h in bo]) - ok
        tung[v] = (bo, ok, thua); lo, hi = wilson(ok.sum(), n)
        res.append(dict(phuong_phap=ten, muc_tieu_val=muc, nguong=round(t, 3), lang_gieng=k, dung=int(ok.sum()), so_anh=n, detection_rate=ok.mean(), ci_thap=lo, ci_cao=hi,
                        khung_thua=int(thua.sum()), khung_thua_moi_anh=thua.mean(), precision=ok.sum()/(ok.sum() + thua.sum()), ms_trung_vi=1000*np.median(giay)))
        tho = [m.quet_doi_xung(a, nguong=-1.5, **QUET)[:2] for a in A]
        for q in np.linspace(3, -1.5, 46):
            d, e = dem(tho, chuan, q, k); froc.append(dict(phuong_phap=ten, tham_so=q, detection_rate=d/n, khung_thua_moi_anh=e/n))
        print(res[-1], flush=True)
    c = cv2.CascadeClassifier(str(MOD/"haarcascade_frontalface_default.xml")); assert not c.empty()
    for nb in (0, 1, 2, 3, 5, 8, 12, 20, 30, 45):
        bo, giay = [], []
        for a in A:
            t0 = time.perf_counter(); h = c.detectMultiScale(a, 1.1, nb, minSize=(60, 60)); giay.append(time.perf_counter() - t0)
            bo.append(np.array(h, float).reshape(-1, 4)[:, :3])
        ok = np.array([len(h) > 0 and (iou(g, h) >= NGUONG_IOU).any() for h, g in zip(bo, chuan)]); thua = np.array([len(h) for h in bo]) - ok
        if nb: froc.append(dict(phuong_phap="OpenCV Haar Cascade", tham_so=nb, detection_rate=ok.mean(), khung_thua_moi_anh=thua.mean()))
        if nb == 5:
            tung["cv"] = (bo, ok, thua); lo, hi = wilson(ok.sum(), n)
            res.append(dict(phuong_phap="OpenCV Haar Cascade", nguong="scaleFactor=1.1", lang_gieng=5, dung=int(ok.sum()), so_anh=n, detection_rate=ok.mean(), ci_thap=lo, ci_cao=hi,
                            khung_thua=int(thua.sum()), khung_thua_moi_anh=thua.mean(), precision=ok.sum()/(ok.sum() + thua.sum()), ms_trung_vi=1000*np.median(giay))); print(res[-1])
    pd.DataFrame(res).to_csv(OUT/"anh_thuc.csv", index=False, encoding="utf-8-sig"); froc = pd.DataFrame(froc); froc.to_csv(OUT/"anh_thuc_froc.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(dict(ten_anh=kh.ten_anh, **{f"{v}_{x}": tung[v][i].astype(int) for v in tung for i, x in ((1, "dung"), (2, "thua"))})).to_csv(OUT/"anh_thuc_tung_anh.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(6.6, 3.8))
    for (ten, g), mau, kieu in zip(froc.groupby("phuong_phap", sort=False), (MAU[3], MAU[2], MAU[0], MAU[1]), ("-", "-", "-", "--")):
        g = g.sort_values("khung_thua_moi_anh"); ax.plot(g.khung_thua_moi_anh + 1e-3, 100*g.detection_rate, kieu, color=mau, label=ten)
        r = next(q for q in res if q["phuong_phap"] == ten); ax.plot(r["khung_thua_moi_anh"] + 1e-3, 100*r["detection_rate"], "o", ms=8, color=mau, mec="white")
    ax.set_xscale("log"); ax.set_xlim(1e-3, 20); ax.set_ylim(40, 101); ax.set_xlabel("Số khung thừa trung bình mỗi ảnh (thang log; 0 vẽ tại 0,001)"); ax.set_ylabel("Tỷ lệ phát hiện (%)"); ax.legend(loc="lower right")
    fig.savefig(HINH/"anh_thuc_froc.png"); plt.close(fig)

    def ve(ds, tep, cot=4):
        W, H = 420, 285; hang = -(-len(ds)//cot); S = Image.new("RGB", (cot*W, hang*H), "white")
        for q, i in enumerate(ds):
            im = Image.open(ANH/kh.ten_anh[i]).convert("RGB"); d = ImageDraw.Draw(im)
            for v, mau in (("cv", MAU[1]), ("v3", MAU[0])):
                for x, yy, w in tung[v][0][i]: d.rectangle([x, yy, x + w, yy + w], outline=mau, width=5)
            im.thumbnail((W - 8, H - 8)); S.paste(im, (q % cot*W + 4, q//cot*H + 4))
        S.save(HINH/tep)
    rng = np.random.default_rng(42); ok, thua = tung["v3"][1], tung["v3"][2]
    tot, sot, nham = np.flatnonzero(ok & (thua == 0)), np.flatnonzero(~ok), np.flatnonzero(ok & (thua > 0))
    ve(rng.choice(tot, 8, replace=False), "anh_thuc_dung.png")
    ve(np.r_[rng.choice(sot, min(4, len(sot)), replace=False), rng.choice(nham, min(4, len(nham)), replace=False)], "anh_thuc_loi.png")
    print("bỏ sót", len(sot), "có khung thừa", (thua > 0).sum(), "| OpenCV bỏ sót", (~tung["cv"][1]).sum(), "cùng bỏ sót", (~tung["cv"][1] & ~ok).sum())
