"""Chọn ngưỡng và số láng giềng cho v3 trên validation LFW gồm cả bản nghiêng +-15 độ và bản tối.
Test (cùng cách làm khó) và ảnh nền đánh giá chỉ dùng để báo cáo."""
from pathlib import Path
import shutil
import numpy as np
import pandas as pd
from PIL import Image
from bo_phat_hien import BoPhatHien, gop, iou

QUET = dict(mat_nho_nhat=60, he_so=1.1, buoc=2)
GT = np.array([69, 72, 112.0])
mv = np.load("data/processed/mat_vuong.npz")
mm = pd.read_csv("data/processed/mat_vuong_metadata.csv", encoding="utf-8-sig")
es = mm.split.values[mv["chi_so_val_test"]]; full = mv["anh_day_du_val_test"]
src = pd.read_csv("data/metadata/caltech_nen_bosung.csv", encoding="utf-8-sig")
nen = [np.asarray(Image.open(p).convert("L")) for p in src[src.vai_tro == "danh_gia"].source_path]
if Path("models/demo/adaboost_v3_chuan.npz").exists():     # vừa chạy lại train_v3.py
    shutil.copy("models/demo/adaboost_v3_chuan.npz", "models/demo/adaboost_v3.npz")


def bien(a):
    im = Image.fromarray(a); r = lambda g: np.asarray(im.rotate(g, Image.BILINEAR, center=(125, 128)))
    return dict(goc=a, nghieng_trai=r(15), nghieng_phai=r(-15), toi=(a * .4).astype(np.uint8))


def dem(m, sets, t, k):
    hit, ex = {}, 0
    for ten, b, s in sets:
        h, _ = gop(b[s >= t], s[s >= t], k); ok = bool(len(h) and (iou(GT, h) >= .4).any())
        hit.setdefault(ten, []).append(ok); ex += len(h) - ok
    return {a: np.mean(v) for a, v in hit.items()}, ex / len(sets)


res = []
for n in ("v3",):
    p = f"models/demo/adaboost_{n}.npz"; m = BoPhatHien(p)
    q = {sp: [(ten, *m.quet_doi_xung(x, nguong=-1.5, **QUET)[:2]) for a in full[es == sp] for ten, x in bien(a).items()] for sp in ("val", "test")}
    best = None
    for k in (3, 5, 8, 12, 16):
        for t in np.linspace(2, -1.5, 71):
            h, ex = dem(m, q["val"], t, k)
            if np.mean(list(h.values())) >= .95:
                if best is None or ex < best[0]:
                    best = (ex, float(t), k)
                break
    if best is None: print(n, "khong dat"); continue
    _, t, k = best; h, ex = dem(m, q["test"], t, k)
    r = dict(mo_hinh=n, nguong=round(t, 3), lang_gieng=k, khung_thua_val=best[0], **{f"test_{a}": v for a, v in h.items()}, khung_thua_test=ex,
             bao_nham_moi_anh_nen=np.mean([len(m.phat_hien(a, lang_gieng=k, nguong=t, **QUET)[0]) for a in nen]))
    z = dict(np.load(p)); z.update(nguong=t, lang_gieng=k); np.savez(p, **z); res.append(r); print(r, flush=True)
pd.DataFrame(res).to_csv("reports/bosung/chon_nguong_v3.csv", index=False, encoding="utf-8-sig")
