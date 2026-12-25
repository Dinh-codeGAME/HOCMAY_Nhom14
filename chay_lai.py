"""Kiểm tra nhanh khả năng chạy lại: tính lại các chỉ số chính rồi so với số đã báo cáo.

Chạy từ thư mục gốc:  python chay_lai.py      (khoảng 1-3 phút)
Mỗi dòng in ĐẠT nếu lệch không quá sai số cho phép.
"""
from pathlib import Path
import sys
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from adaboost_numpy import AdaBoostNumpy, Cascade
from bo_phat_hien import BoPhatHien, iou

sys.stdout.reconfigure(encoding="utf-8")
D, B = Path("data/processed"), Path("reports/bosung")
CAN = [D/"haar_features.npy", D/"labels.npy", D/"split_indices.npz", Path("models/demo/adaboost_v3.npz"), B/"so_sanh.csv", B/"khao_sat.csv"]
thieu = [str(p) for p in CAN if not p.exists()]
if thieu:
    sys.exit("Thiếu tệp (xem mục 'Dữ liệu' trong README.md):\n  " + "\n  ".join(thieu))

kq = []


def so(ten, moi, cu, sai_so=0.0005):
    ok = abs(moi - cu) <= sai_so; kq.append(ok)
    print(f"{'ĐẠT ' if ok else 'LỆCH'}  {ten:<52} chạy lại {moi:.4f}   báo cáo {cu:.4f}")


X, y, sp = np.load(D/"haar_features.npy"), np.load(D/"labels.npy"), np.load(D/"split_indices.npz")
(Xtr, ytr), (Xva, yva), (Xte, yte) = [(X[sp[k]], y[sp[k]]) for k in ("train", "val", "test")]
cu = pd.read_csv(B/"so_sanh.csv").set_index("model")
print("1. Phân loại ảnh con 24x24 (538 mẫu test)")
for ten, m in (("AdaBoost NumPy", AdaBoostNumpy(100)),
               ("AdaBoost sklearn", AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=100, random_state=42))):
    m.fit(Xtr, ytr); p = m.predict(Xte)
    so(f"{ten}: Detection Rate", p[yte == 1].mean(), cu.detection_rate[ten]); so(f"{ten}: FPR", p[yte == 0].mean(), cu.fpr[ten])
    so(f"{ten}: ROC-AUC", roc_auc_score(yte, m.decision_function(Xte)), cu.auc[ten])
p = Cascade().fit(Xtr, ytr, Xva, yva).predict(Xte); c = cu.loc["Cascade 3 tầng"]
so("Cascade 3 tầng: Detection Rate", p[yte == 1].mean(), c.detection_rate); so("Cascade 3 tầng: FPR", p[yte == 0].mean(), c.fpr)

anh, tep = Path("data/raw/faces/caltech_faces"), B/"anh_thuc_tung_anh.csv"
if anh.exists() and tep.exists():
    print("2. Phát hiện trên ảnh thực (100 ảnh đầu của Caltech Faces, mô hình v3)")
    m = BoPhatHien("models/demo/adaboost_v3.npz"); cu = pd.read_csv(tep, encoding="utf-8-sig").head(100)
    kh = pd.read_csv("data/metadata/caltech_faces_khung.csv", encoding="utf-8-sig").head(100); dung = thua = 0
    for r in kh.itertuples():
        h = m.phat_hien(np.asarray(Image.open(anh/r.ten_anh).convert("L")), mat_nho_nhat=60)[0]
        g = np.array([r.x + r.rong/2 - .4*r.rong, r.y + .63*r.cao - .4*r.rong, .8*r.rong])
        ok = bool(len(h) and (iou(g, h) >= .4).any()); dung += ok; thua += len(h) - ok
    so("v3: tỷ lệ phát hiện", dung/100, cu.v3_dung.mean(), 0.01); so("v3: khung thừa mỗi ảnh", thua/100, cu.v3_thua.mean(), 0.03)
else:
    print("2. Bỏ qua phần ảnh thực vì chưa có data/raw/faces/caltech_faces")
print(f"\nKết quả: {sum(kq)}/{len(kq)} chỉ số khớp báo cáo.")
sys.exit(0 if all(kq) else 1)
