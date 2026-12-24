"""So sánh bộ phát hiện của nhóm với Haar Cascade của OpenCV trên ảnh thật.

Chạy từ thư mục gốc, sau khi đã đánh dấu bằng danh_dau.py:
  python so_sanh_opencv.py chinh   # chọn tham số CẢ HAI bộ trên tập "chinh"
  python so_sanh_opencv.py test    # đánh giá trên tập "test" với tham số đã chọn

Để công bằng: hai bộ nhận cùng một ảnh xám (cạnh dài tối đa 800), cùng cỡ mặt nhỏ nhất,
cùng được chỉnh tham số, và OpenCV chạy một luồng khi đo thời gian.

Cách chấm: IoU = diện tích phần giao / diện tích phần hợp của khung dự đoán và khung thật.
Khung đúng (TP) khi IoU >= 0.5; mỗi mặt thật chỉ ghép với một khung, khung thừa là báo nhầm (FP).
  Detection Rate = TP / số mặt thật        Precision = TP / số khung dự đoán
  FP mỗi ảnh = FP / số ảnh (thay cho FPR, vì hai bộ quét số cửa sổ khác nhau)
"""
import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import joblib
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

from danh_dau import chia_tap, doc_anh, doc_nhan, liet_ke_anh
from face_detector import FullImageFaceDetector

CANH_TOI_DA, MAT_NHO_NHAT, IOU_DUNG = 800, 36, 0.5
MO_HINH = Path("models/demo/adaboost.joblib")
NHOM, OPENCV = "AdaBoost của nhóm", "Haar Cascade OpenCV"
LUOI_NHOM = [dict(scale_factor=1.2, stride=s) for s in (4, 6)]
LUOI_NGUONG = [round(0.02 * i, 2) for i in range(31)]          # 0.00 ... 0.60
LUOI_OPENCV = [dict(scaleFactor=s, minNeighbors=n) for s in (1.1, 1.2) for n in (3, 5, 8, 12)]


def iou(a, b):
    rong = min(a[0] + a[2], b[0] + b[2]) - max(a[0], b[0])
    cao = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    if rong <= 0 or cao <= 0:
        return 0.0
    giao = rong * cao
    return giao / (a[2] * a[3] + b[2] * b[3] - giao)


def dem_dung(du_doan, that):
    """Ghép một-một, ưu tiên cặp có IoU cao nhất. Trả về số TP."""
    cap = sorted(((iou(d, t), i, j) for i, d in enumerate(du_doan)
                  for j, t in enumerate(that)), reverse=True)
    dung_d, dung_t = set(), set()
    for v, i, j in cap:
        if v < IOU_DUNG:
            break
        if i not in dung_d and j not in dung_t:
            dung_d.add(i)
            dung_t.add(j)
    return len(dung_d)


def tong_hop(ket_qua):
    """ket_qua: danh sách (tp, số khung dự đoán, số mặt thật, giây), mỗi ảnh một phần tử."""
    tp, du_doan, that, giay = np.array(ket_qua, dtype=float).sum(axis=0)
    n = len(ket_qua)
    return dict(so_anh=n, so_mat=int(that), tp=int(tp), fp=int(du_doan - tp),
                detection_rate=tp / that if that else np.nan,
                precision=tp / du_doan if du_doan else np.nan,
                f1=2 * tp / (du_doan + that) if du_doan + that else np.nan,
                fp_moi_anh=(du_doan - tp) / n, ms_moi_anh=1000 * giay / n)


def nap_tap(thu_muc, tap):
    """Trả về [(tên, ảnh xám đã thu nhỏ, khung thật theo ảnh đã thu nhỏ)]."""
    ten_anh = liet_ke_anh(thu_muc)
    if not ten_anh:
        sys.exit(f"Chưa có ảnh trong {thu_muc}/.")
    nhan, chia = doc_nhan(thu_muc), chia_tap(thu_muc, ten_anh)
    ten_tap = [t for t in ten_anh if chia[t] == tap]
    if thieu := [t for t in ten_tap if t not in nhan]:
        sys.exit(f"Còn {len(thieu)} ảnh tập '{tap}' chưa đánh dấu ({', '.join(thieu[:5])}...). "
                 "Hãy chạy python danh_dau.py.")
    du_lieu = []
    for ten in ten_tap:
        anh = doc_anh(Path(thu_muc) / ten).convert("L")
        r = min(1.0, CANH_TOI_DA / max(anh.size))
        if r < 1:
            anh = anh.resize((round(anh.width * r), round(anh.height * r)), Image.BILINEAR)
        du_lieu.append((ten, anh, [tuple(v * r for v in k) for k in nhan[ten]]))
    mat = [k for _, _, that in du_lieu for k in that]
    if not mat:
        sys.exit(f"Tập '{tap}' không có mặt nào được đánh dấu, không tính được Detection Rate.")
    nho = sum(max(k[2:]) < MAT_NHO_NHAT for k in mat)
    print(f"Tập '{tap}': {len(du_lieu)} ảnh, {len(mat)} mặt"
          + (f" ({nho} mặt nhỏ hơn {MAT_NHO_NHAT}px sau khi thu ảnh, cả hai bộ khó tìm được)"
             if nho else ""))
    return du_lieu


def chay_nhom(bo, anh):
    """Trả về ([(khung, điểm)], giây)."""
    t = time.perf_counter()
    kq = bo.detect(anh)["detections"]
    return [((d["x"], d["y"], d["w"], d["h"]), d["score"]) for d in kq], time.perf_counter() - t


def chay_opencv(cascade, anh, tham_so):
    mang = np.array(anh)
    t = time.perf_counter()
    kq = cascade.detectMultiScale(mang, minSize=(MAT_NHO_NHAT, MAT_NHO_NHAT), **tham_so)
    return [tuple(map(int, k)) for k in kq], time.perf_counter() - t


def tao_bo_nhom(mo_hinh, scale_factor, stride, nguong=0.0):
    return FullImageFaceDetector(mo_hinh, scale_factor=scale_factor, stride=stride,
                                 min_face_size=MAT_NHO_NHAT, max_image_dim=CANH_TOI_DA,
                                 score_threshold=nguong, use_threshold=True)


def tot_nhat(bang):
    """F1 cao nhất; nếu bằng nhau thì chọn ít báo nhầm hơn."""
    return max(bang, key=lambda r: (np.nan_to_num(r["f1"]), -r["fp"]))


def chinh(du_lieu, mo_hinh, cascade, ra):
    bang_nhom, bang_cv = [], []
    for ts in LUOI_NHOM:
        # Quét một lần ở ngưỡng 0 rồi lọc theo điểm. NMS luôn giữ khung điểm cao trước,
        # nên lọc sau NMS cho kết quả giống hệt đặt ngưỡng trước NMS mà nhanh hơn nhiều.
        bo = tao_bo_nhom(mo_hinh, **ts)
        quet = [(*chay_nhom(bo, anh), that) for _, anh, that in du_lieu]
        for ng in LUOI_NGUONG:
            kq = []
            for khung_diem, giay, that in quet:
                khung = [k for k, diem in khung_diem if diem >= ng]
                kq.append((dem_dung(khung, that), len(khung), len(that), giay))
            bang_nhom.append(dict(model=NHOM, **ts, nguong=ng, **tong_hop(kq)))
    for ts in LUOI_OPENCV:
        kq = []
        for _, anh, that in du_lieu:
            khung, giay = chay_opencv(cascade, anh, ts)
            kq.append((dem_dung(khung, that), len(khung), len(that), giay))
        bang_cv.append(dict(model=OPENCV, **ts, **tong_hop(kq)))
    pd.DataFrame(bang_nhom + bang_cv).to_csv(ra / "opencv_chinh.csv", index=False,
                                              encoding="utf-8-sig")
    a, b = tot_nhat(bang_nhom), tot_nhat(bang_cv)
    chon = {"nhom": {k: a[k] for k in ("scale_factor", "stride", "nguong")},
            "opencv": {k: b[k] for k in ("scaleFactor", "minNeighbors")}}
    (ra / "opencv_tham_so.json").write_text(json.dumps(chon, indent=2), encoding="utf-8")
    print("Tham số đã chọn (theo F1 trên tập chỉnh):", json.dumps(chon))
    in_bang([a, b])


def danh_gia(du_lieu, mo_hinh, cascade, ra, thu_muc):
    tep = ra / "opencv_tham_so.json"
    if not tep.exists():
        sys.exit("Chưa có tham số. Hãy chạy: python so_sanh_opencv.py chinh")
    ts = json.loads(tep.read_text(encoding="utf-8"))

    # Ghi nhật ký để báo cáo đúng số lần đã dùng tập test
    nhat_ky = ra / "opencv_nhat_ky_test.csv"
    lan = len(pd.read_csv(nhat_ky)) + 1 if nhat_ky.exists() else 1
    if lan > 1:
        print(f"CHÚ Ý: đây là lần thứ {lan} dùng tập test này, phải ghi rõ trong báo cáo.")

    bo = tao_bo_nhom(mo_hinh, **ts["nhom"])
    hinh_ra = Path(thu_muc) / "ket_qua"
    hinh_ra.mkdir(exist_ok=True)
    tung_anh, theo_bo = [], {NHOM: [], OPENCV: []}
    for ten, anh, that in du_lieu:
        khung_diem, giay_nhom = chay_nhom(bo, anh)
        khung_cv, giay_cv = chay_opencv(cascade, anh, ts["opencv"])
        hinh = anh.convert("RGB")
        ve = ImageDraw.Draw(hinh)
        ve_khung(ve, that, "lime")
        for bo_ten, khung, giay, mau in ((NHOM, [k for k, _ in khung_diem], giay_nhom, "red"),
                                         (OPENCV, khung_cv, giay_cv, "deepskyblue")):
            dong = (dem_dung(khung, that), len(khung), len(that), giay)
            theo_bo[bo_ten].append(dong)
            tung_anh.append(dict(anh=ten, model=bo_ten, so_mat=len(that), tp=dong[0],
                                 fp=len(khung) - dong[0], ms=1000 * giay))
            ve_khung(ve, khung, mau)
        # Giữ cả đuôi cũ trong tên để a.jpg và a.png không ghi đè lên nhau
        hinh.save(hinh_ra / f"{ten}.ket_qua.png")

    bang = [dict(model=k, **tong_hop(v)) for k, v in theo_bo.items()]
    pd.DataFrame(bang).to_csv(ra / "opencv_so_sanh.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame(tung_anh).to_csv(ra / "opencv_tung_anh.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([dict(lan=lan, luc=datetime.now().isoformat(timespec="seconds"),
                       so_anh=len(du_lieu), tham_so=json.dumps(ts))]).to_csv(
        nhat_ky, mode="a", header=lan == 1, index=False)
    in_bang(bang)
    print(f"Ảnh minh họa: {hinh_ra} (xanh lá = thật, đỏ = nhóm, xanh dương = OpenCV)")


def ve_khung(ve, khung, mau):
    for x, y, w, h in khung:
        ve.rectangle([x, y, x + w, y + h], outline=mau, width=2)


def in_bang(bang):
    cot = ["model", "so_anh", "so_mat", "tp", "fp", "detection_rate", "precision", "f1",
           "fp_moi_anh", "ms_moi_anh"]
    print(pd.DataFrame(bang)[cot].round(4).to_string(index=False))


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="So sánh AdaBoost của nhóm với Haar Cascade OpenCV")
    ap.add_argument("buoc", choices=["chinh", "test"])
    ap.add_argument("--thu-muc", default="anh_thu")
    ap.add_argument("--ra", default="reports/bosung", type=Path)
    a = ap.parse_args()
    a.ra.mkdir(parents=True, exist_ok=True)

    du_lieu = nap_tap(a.thu_muc, a.buoc)
    mo_hinh = joblib.load(MO_HINH)
    cv2.setNumThreads(1)
    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    # Chạy nháp một lần: lần gọi đầu luôn chậm do khởi tạo, không tính vào thời gian
    nhap = Image.new("L", (200, 200), 128)
    chay_nhom(tao_bo_nhom(mo_hinh, 1.2, 6), nhap)
    chay_opencv(cascade, nhap, LUOI_OPENCV[0])

    if a.buoc == "chinh":
        chinh(du_lieu, mo_hinh, cascade, a.ra)
    else:
        danh_gia(du_lieu, mo_hinh, cascade, a.ra, a.thu_muc)


if __name__ == "__main__":
    main()
