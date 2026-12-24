"""Chạy từ thư mục gốc dự án: python thi_nghiem.py  (cần data/processed/)."""
import time
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import AdaBoostClassifier
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.tree import DecisionTreeClassifier
from adaboost_numpy import AdaBoostNumpy, Cascade

D, OUT = Path("data/processed"), Path("reports/bosung")
OUT.mkdir(parents=True, exist_ok=True)
X, y = np.load(D / "haar_features.npy"), np.load(D / "labels.npy")
sp = np.load(D / "split_indices.npz")
(Xtr, ytr), (Xva, yva), (Xte, yte) = [(X[sp[k]], y[sp[k]]) for k in ("train", "val", "test")]

def row(name, pred, yy, seconds):
    return dict(model=name, detection_rate=pred[yy == 1].mean(),
                fpr=pred[yy == 0].mean(), ms_per_sample=1000 * seconds / len(yy))

# 1. Khảo sát số vòng, learning rate, số đặc trưng (CHỈ dùng validation)
survey = []
rank = AdaBoostClassifier(DecisionTreeClassifier(max_depth=1), n_estimators=200,
                          random_state=42).fit(Xtr, ytr).feature_importances_.argsort()[::-1]
for k in (25, 50, 100, 258):
    for lr in (0.1, 0.5, 1.0):
        cols = rank[:k]
        m = AdaBoostNumpy(200, lr).fit(Xtr[:, cols], ytr)
        for t, s in enumerate(m.staged_decision_function(Xva[:, cols]), 1):
            if t in (10, 25, 50, 100, 200):
                survey.append(dict(n_features=k, learning_rate=lr, n_rounds=t,
                                   auc_val=roc_auc_score(yva, s),
                                   error_val=np.mean((s > 0) != yva)))
pd.DataFrame(survey).to_csv(OUT / "khao_sat.csv", index=False)

# 2. NumPy đối chiếu sklearn, và cascade (đánh giá trên test)
models = {
    "AdaBoost NumPy": AdaBoostNumpy(100).fit(Xtr, ytr),
    "AdaBoost sklearn": AdaBoostClassifier(DecisionTreeClassifier(max_depth=1),
                                           n_estimators=100, random_state=42).fit(Xtr, ytr),
}
cascade = Cascade().fit(Xtr, ytr, Xva, yva)
result = []
plt.figure(figsize=(6, 5))
for name, m in [*models.items(), ("Cascade 3 tầng", cascade)]:
    t = time.perf_counter(); pred = m.predict(Xte); dt = time.perf_counter() - t
    r = row(name, pred, yte, dt)
    if name in models:
        s = m.decision_function(Xte)
        r["auc"] = roc_auc_score(yte, s)
        fpr, tpr, _ = roc_curve(yte, s)
        plt.plot(fpr, tpr, label=f"{name} (AUC={r['auc']:.4f})")
    else:
        plt.plot(r["fpr"], r["detection_rate"], "o", label=name)
    result.append(r)
pd.DataFrame(result).to_csv(OUT / "so_sanh.csv", index=False)
plt.xlabel("False Positive Rate"); plt.ylabel("Detection Rate"); plt.legend()
plt.tight_layout(); plt.savefig(OUT / "roc.png", dpi=200)
print(pd.DataFrame(result).to_string(index=False))
