"""So sánh mô hình v3 với Haar Cascade của OpenCV trên cùng ảnh. Cần opencv-python<5.
Chạy từ thư mục gốc: .venv\\Scripts\\python.exe so_sanh_opencv.py"""
import csv
import time
import cv2
import numpy as np
from PIL import Image
from bo_phat_hien import BoPhatHien, iou

GT = np.array([69, 72, 112.0])


def doc(p):
    return list(csv.DictReader(open(p, encoding="utf-8-sig")))


mv = np.load("data/processed/mat_vuong.npz"); mm = doc("data/processed/mat_vuong_metadata.csv")
la_test = np.array([mm[i]["split"] == "test" for i in mv["chi_so_val_test"]])
test = mv["anh_day_du_val_test"][la_test]
nen = [np.asarray(Image.open(r["source_path"]).convert("L")) for r in doc("data/metadata/caltech_nen_bosung.csv") if r["vai_tro"] == "danh_gia"]


def bien(a, k):
    im = Image.fromarray(a)
    return {"goc": a, "toi": (a * .4).astype(np.uint8),
            "nghieng_trai": np.asarray(im.rotate(15, Image.BILINEAR, center=(125, 128))),
            "nghieng_phai": np.asarray(im.rotate(-15, Image.BILINEAR, center=(125, 128)))}[k]


nhom = BoPhatHien("models/demo/adaboost_v3.npz")
cv = cv2.CascadeClassifier("models/demo/haarcascade_frontalface_default.xml")
PP = {"Nhóm (v3)": lambda a: nhom.phat_hien(a, mat_nho_nhat=60)[0],
      "OpenCV Haar Cascade": lambda a: np.array(cv.detectMultiScale(a, 1.1, 5, minSize=(60, 60)), float).reshape(-1, 4)[:, :3]}
res = []
for ten, f in PP.items():
    r = {"phuong_phap": ten}
    for k in ("goc", "toi", "nghieng_trai", "nghieng_phai"):
        hit = ex = 0; tg = 0
        for a in test:
            b = bien(a, k); t = time.perf_counter(); h = f(b); tg += time.perf_counter() - t
            ok = bool(len(h) and (iou(GT, h) >= .4).any()); hit += ok; ex += len(h) - ok
        r["phat_hien_" + k] = round(hit / len(test), 4)
        if k == "goc":
            r["khung_thua_moi_anh"] = round(ex / len(test), 4); r["ms_moi_anh_250x250"] = round(1000 * tg / len(test), 1)
    r["bao_nham_moi_anh_nen"] = round(sum(len(f(a)) for a in nen) / len(nen), 4); res.append(r); print(r)
with open("reports/bosung/so_sanh_opencv.csv", "w", newline="", encoding="utf-8-sig") as o:
    w = csv.DictWriter(o, res[0]); w.writeheader(); w.writerows(res)
