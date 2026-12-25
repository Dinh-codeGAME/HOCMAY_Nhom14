"""Khung mã để luyện phần "thực hành cá nhân tại chỗ".

Mở Python tại thư mục gốc dự án rồi:  from thuc_hanh_mau import *
Sau đó chỉ cần viết thêm vài dòng cho từng yêu cầu.
"""
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier, GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_auc_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from adaboost_numpy import AdaBoostNumpy, Cascade

X = np.load("data/processed/haar_features.npy")          # (3589, 258)
y = np.load("data/processed/labels.npy")                 # 1 = mặt, 0 = nền
sp = np.load("data/processed/split_indices.npz")
nhom = pd.read_csv("data/processed/metadata.csv", encoding="utf-8-sig").group.values
Xtr, ytr, gtr = X[sp["train"]], y[sp["train"]], nhom[sp["train"]]
Xva, yva = X[sp["val"]], y[sp["val"]]


def danh_gia(m, A, b):
    """In các chỉ số của mô hình m trên dữ liệu (A, b)."""
    p = m.predict(A)
    s = m.decision_function(A) if hasattr(m, "decision_function") else m.predict_proba(A)[:, 1]
    tn, fp, fn, tp = confusion_matrix(b, p).ravel()
    kq = dict(DR=tp / (tp + fn), FPR=fp / (fp + tn), Precision=precision_score(b, p), F1=f1_score(b, p), AUC=roc_auc_score(b, s))
    print({k: round(float(v), 4) for k, v in kq.items()}, f"| TP={tp} FN={fn} FP={fp} TN={tn}")
    return kq


def kiem_dinh_cheo(tao_mo_hinh, k=5):
    """Kiểm định chéo k fold THEO NHÓM trên tập train; tao_mo_hinh là hàm trả về mô hình mới."""
    f = []
    for a, b in StratifiedGroupKFold(k, shuffle=True, random_state=42).split(Xtr, ytr, gtr):
        f.append(danh_gia(tao_mo_hinh().fit(Xtr[a], ytr[a]), Xtr[b], ytr[b]))
    f = pd.DataFrame(f)
    print("Trung bình:", f.mean().round(4).to_dict(), "\nĐộ lệch chuẩn:", f.std(ddof=0).round(4).to_dict())
    return f
