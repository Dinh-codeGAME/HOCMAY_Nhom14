"""Đối chiếu HOG + Linear SVM với Haar + AdaBoost / Random Forest.

Dùng ĐÚNG 5 fold theo nhóm đã lưu ở tuần 6 (reports/tables/week6_cv_assignments.csv).
Chạy từ thư mục gốc: python doi_chieu_hog.py
"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from skimage.feature import hog
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import confusion_matrix, f1_score, roc_auc_score
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier
from haar_extractor import extract_haar_features

D, OUT = Path("data/processed"), Path("reports/bosung")
anh, y, sp = np.load(D / "images_24x24.npy"), np.load(D / "labels.npy"), np.load(D / "split_indices.npz")
meta = pd.read_csv(D / "metadata.csv", encoding="utf-8-sig")
fold = pd.read_csv("reports/tables/week6_cv_assignments.csv", encoding="utf-8-sig")
assert fold.source_id.is_unique and meta.source_id.is_unique
cv = meta.source_id.map(fold.set_index("source_id").cv_fold).values
tr, te = sp["train"], sp["test"]
assert not np.isnan(cv[tr]).any() and np.isnan(cv[te]).all()


def dt_hog(a):
    """9 hướng, ô 4x4 pixel, khối 2x2 ô -> 5 x 5 x 4 x 9 = 900 đặc trưng."""
    return np.stack([hog(i, orientations=9, pixels_per_cell=(4, 4), cells_per_block=(2, 2),
                         block_norm="L2-Hys") for i in a]).astype(np.float32)


CAU_HINH = {
    "HOG + Linear SVM": (dt_hog, lambda: LinearSVC(C=1.0, random_state=42, max_iter=10000)),
    "Haar + AdaBoost": (extract_haar_features, lambda: AdaBoostClassifier(
        DecisionTreeClassifier(max_depth=1, random_state=42), n_estimators=100, learning_rate=1.0, random_state=42)),
    "Haar + Random Forest": (extract_haar_features, lambda: RandomForestClassifier(
        200, min_samples_leaf=2, random_state=42, n_jobs=1)),
}


def diem(m, X):
    return m.decision_function(X) if hasattr(m, "decision_function") else m.predict_proba(X)[:, 1]


def chi_so(yy, p, s):
    tn, fp, fn, tp = confusion_matrix(yy, p).ravel()
    return dict(f1=f1_score(yy, p), dr=tp / (tp + fn), fpr=fp / (fp + tn), auc=roc_auc_score(yy, s))


kq = []
for ten, (trich, tao) in CAU_HINH.items():
    X = trich(anh); f = []
    for k in sorted(np.unique(cv[tr])):
        a, b = tr[cv[tr] != k], tr[cv[tr] == k]
        assert not set(meta.group[a]) & set(meta.group[b])
        m = tao().fit(X[a], y[a]); f.append(chi_so(y[b], m.predict(X[b]), diem(m, X[b])))
    f = pd.DataFrame(f); t0 = time.perf_counter(); m = tao().fit(X[tr], y[tr]); fit = time.perf_counter() - t0
    t = chi_so(y[te], m.predict(X[te]), diem(m, X[te]))
    tg = []
    for _ in range(5):
        t0 = time.perf_counter(); Z = trich(anh[te]); t1 = time.perf_counter(); m.predict(Z); tg.append((t1 - t0, time.perf_counter() - t1))
    tr_ms, pr_ms = 1000 * np.median(tg, axis=0) / len(te) * 1000
    kq.append(dict(mo_hinh=ten, so_dac_trung=X.shape[1], **{f"cv_{c}_tb": f[c].mean() for c in f},
                   **{f"cv_{c}_dlc": f[c].std(ddof=0) for c in f}, **{f"test_{c}": v for c, v in t.items()},
                   giay_huan_luyen=fit, ms_trich_1000_cua_so=tr_ms, ms_du_doan_1000_cua_so=pr_ms))
pd.DataFrame(kq).to_csv(OUT / "doi_chieu_hog.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(kq).T.to_string())
