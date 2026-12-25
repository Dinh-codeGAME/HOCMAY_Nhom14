"""Phân tích AdaBoost NumPy và cascade: đường cong học tập, hàm mất mát mũ,
đặc trưng quan trọng, kết quả từng tầng và lợi ích của việc loại sớm.
Chạy từ thư mục gốc: python phan_tich_adaboost.py"""
from pathlib import Path
import time
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.metrics import roc_auc_score
from adaboost_numpy import AdaBoostNumpy, Cascade
from bo_phat_hien import BoPhatHien
from haar_extractor import PATTERNS, SPECS, extract_haar_features, get_feature_names
from kieu_hinh import MAU, XAM, plt

D, OUT, HINH = Path("data/processed"), Path("reports/bosung"), Path("bao_cao/images")
X, y = np.load(D / "haar_features.npy"), np.load(D / "labels.npy")
anh, sp = np.load(D / "images_24x24.npy"), np.load(D / "split_indices.npz")
(Xtr, ytr), (Xva, yva), (Xte, yte) = [(X[sp[k]], y[sp[k]]) for k in ("train", "val", "test")]

# 1. Đường cong học tập theo số vòng (train và validation, không dùng test)
m = AdaBoostNumpy(200).fit(Xtr, ytr); s_ = np.where(ytr == 1, 1, -1); dg = []
for t, (a, b) in enumerate(zip(m.staged_decision_function(Xtr), m.staged_decision_function(Xva)), 1):
    dg.append(dict(vong=t, mat_mat_mu=np.exp(-s_ * a).mean(), loi_train=((a > 0) != ytr).mean(),
                   loi_val=((b > 0) != yva).mean(), auc_val=roc_auc_score(yva, b)))
dg = pd.DataFrame(dg); dg.to_csv(OUT / "duong_cong_hoc_tap.csv", index=False)
fig, ax = plt.subplots(1, 2, figsize=(9, 3.3))
ax[0].plot(dg.vong, dg.mat_mat_mu, color=MAU[0], label="Mất mát mũ trung bình (train)")
ax[0].plot(dg.vong, dg.loi_train, color=MAU[1], label="Tỷ lệ lỗi (train)")
ax[0].set_ylabel("Giá trị"); ax[0].set_ylim(0, 1)
ax[1].plot(dg.vong, 100 * dg.loi_train, color=MAU[1], label="Train")
ax[1].plot(dg.vong, 100 * dg.loi_val, color=MAU[2], label="Validation")
ax[1].set_ylabel("Tỷ lệ lỗi (%)"); ax[1].set_ylim(0, None)
for a in ax: a.set_xlabel("Số vòng boosting"); a.legend(fontsize=9)
fig.tight_layout(); fig.savefig(HINH / "ada_duong_cong_hoc_tap.png"); plt.close(fig)

# 2. Năm bộ phân loại yếu đầu tiên và mức đóng góp của từng loại đặc trưng
ten = get_feature_names(); m100 = AdaBoostNumpy(100).fit(Xtr, ytr)
st = pd.DataFrame(m100.stumps_, columns=["j", "nguong", "cuc_tinh", "alpha"]).assign(ten=lambda d: [ten[j] for j in d.j], loai=lambda d: [SPECS[j][0] for j in d.j])
st.to_csv(OUT / "stump_da_chon.csv", index=False, encoding="utf-8-sig")
tb = anh[sp["train"]][ytr == 1].mean(0); fig, ax = plt.subplots(1, 5, figsize=(9, 2.3))
for a, r in zip(ax, st.head(5).itertuples()):
    kind, x0, y0, b = SPECS[r.j]; a.imshow(tb, cmap="gray"); a.set_xticks([]); a.set_yticks([]); a.grid(False)
    for dx, dy, w in PATTERNS[kind]:
        a.add_patch(plt.Rectangle((x0 + dx * b - .5, y0 + dy * b - .5), b, b, ec=MAU[1 if w < 0 else 0], fc="none", lw=2.2, hatch="//" if w < 0 else None))
    a.set_title(f"Vòng {r.Index + 1}\n" + rf"$\alpha$ = {r.alpha:.2f}".replace(".", ","), fontsize=9)
fig.tight_layout(); fig.savefig(HINH / "ada_5_stump_dau.png"); plt.close(fig)
print(st.head(5)); print("alpha theo loại:\n", (st.groupby("loai").alpha.sum() / st.alpha.sum()).round(3), "\nsố đặc trưng khác nhau:", st.j.nunique())

# 3. Cascade theo từng tầng trên test
c = Cascade().fit(Xtr, ytr, Xva, yva); con = np.ones(len(yte), bool); tang = []
for i, (md, thr) in enumerate(c.stages_, 1):
    vao = con.copy(); con = con & (md.decision_function(Xte) >= thr)
    tang.append(dict(tang=i, so_stump=len(md.stumps_), nguong=thr, mat_vao=int(vao[yte == 1].sum()), nen_vao=int(vao[yte == 0].sum()),
                     d_k=con[yte == 1].sum() / vao[yte == 1].sum(), f_k=con[yte == 0].sum() / vao[yte == 0].sum(),
                     DR_tich_luy=con[yte == 1].mean(), FPR_tich_luy=con[yte == 0].mean()))
pd.DataFrame(tang).to_csv(OUT / "cascade_tung_tang.csv", index=False); print(pd.DataFrame(tang).round(4).to_string())

# 4. Lợi ích loại sớm trên cửa sổ nền thật (cắt từ 157 ảnh nền không dùng để train)
src = pd.read_csv("data/metadata/caltech_nen_bosung.csv", encoding="utf-8-sig")
nen = [Image.open(p).convert("L") for p in src[src.vai_tro == "danh_gia"].source_path]; P = []
for im in nen:
    s = 24 / 36
    while min(im.size) * s >= 24:
        a = np.asarray(im.resize((round(im.width * s), round(im.height * s)), Image.BILINEAR))
        if min(a.shape) < 24: break
        P.append(np.lib.stride_tricks.sliding_window_view(a, (24, 24))[::4, ::4].reshape(-1, 24, 24)); s /= 1.25
P = np.concatenate(P); P = P[np.random.default_rng(42).choice(len(P), min(100000, len(P)), replace=False)]
F = np.concatenate([extract_haar_features(q) for q in np.array_split(P, 20)])


def cascade_dem(Z):
    con, dem = np.arange(len(Z)), 0; con_lai = []
    for md, thr in c.stages_:
        dem += len(con) * len(md.stumps_); con = con[md.decision_function(Z[con]) >= thr]; con_lai.append(len(con) / len(Z))
    return con, dem / len(Z), con_lai


def do(f, n=5):
    t = []
    for _ in range(n):
        t0 = time.perf_counter(); r = f(); t.append(time.perf_counter() - t0)
    return r, 1000 * np.median(t)


(con, tb_stump, con_lai), ms_c = do(lambda: cascade_dem(F)); don, ms_d = do(lambda: m100.decision_function(F) > 0)
nhanh = [dict(mo_hinh="AdaBoost 100 vòng", stump_trung_binh=len(m100.stumps_), fpr_cua_so=don.mean(), ms_100k=ms_d * 1e5 / len(F)),
         dict(mo_hinh="Cascade 10-30-100", stump_trung_binh=tb_stump, fpr_cua_so=len(con) / len(F), ms_100k=ms_c * 1e5 / len(F))]
print("cửa sổ", len(F), "còn lại sau từng tầng", np.round(con_lai, 4))

# 5. Loại sớm trong mô hình v3 (cascade mềm): cùng kết quả hay không, nhanh hơn bao nhiêu
v3 = {k: BoPhatHien("models/demo/adaboost_v3.npz") for k in ("có", "không")}; v3["không"].moc = np.array([], int)
for k, md in v3.items():
    md.so_lan_stump = 0; tong = khung = 0; t0 = time.perf_counter()
    for im in nen[:60]:
        h, _, n = md.phat_hien(np.asarray(im), mat_nho_nhat=60); tong += n; khung += len(h)
    ms = 1000 * (time.perf_counter() - t0) / 60
    nhanh.append(dict(mo_hinh=f"v3, {k} loại sớm", stump_trung_binh=md.so_lan_stump / tong, ms_moi_anh=ms, khung_bao_nham=khung))
pd.DataFrame(nhanh).assign(so_cua_so=len(F)).to_csv(OUT / "loi_ich_cascade.csv", index=False, encoding="utf-8-sig")
print(pd.DataFrame(nhanh).to_string()); print(dg.iloc[[0, 9, 24, 49, 99, 199]].round(4).to_string())
