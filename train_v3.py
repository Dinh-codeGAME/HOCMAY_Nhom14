"""Train v3: thêm biến thể ảnh mặt + 2.500 đặc trưng Haar + đào nền khó + cascade mềm.
Chạy từ thư mục gốc sau tao_mat_vuong.py, them_du_lieu_nen.py. Cần data/processed/mat_bien_the.npz.
Mọi ngưỡng và số láng giềng chọn trên VALIDATION; test và ảnh nền đánh giá chỉ để báo cáo."""
from pathlib import Path
import sys, time
import joblib
import numpy as np
import pandas as pd
from PIL import Image
from bo_phat_hien import BoPhatHien, gop, iou
from haar_extractor import PATTERNS, SPECS

T, N_FEAT, SUB, VONG_DAO, MOI_ANH, SEED = 300, 2500, 500, 3, 6, 42
QUET = dict(mat_nho_nhat=36, he_so=1.2, buoc=2)
GT = np.array([69, 72, 112.0])
D, OUT, MOD = Path("data/processed"), Path("reports/bosung"), Path("models/demo")
rng = np.random.default_rng(SEED)
y, imgs, sp = np.load(D/"labels.npy"), np.load(D/"images_24x24.npy"), np.load(D/"split_indices.npz")
mv, mm = np.load(D/"mat_vuong.npz"), pd.read_csv(D/"mat_vuong_metadata.csv", encoding="utf-8-sig")
nen = np.load(D/"nonface_bosung.npz")["images"]
la_train = mm.split.isin(["train", "train_moi"]).values
FACE = np.concatenate([mv["images"][la_train], np.load(D/"mat_bien_the.npz")["images"]])
VAL_FACE = mv["images"][(mm.split == "val").values]
src = pd.read_csv("data/metadata/caltech_nen_bosung.csv", encoding="utf-8-sig")
src = src[src.trang_thai == "chap_nhan"]
bg = {k: [np.asarray(Image.open(p).convert("L")) for p in src[src.vai_tro == k].source_path] for k in ("train", "danh_gia")}
es = mm.split.values[mv["chi_so_val_test"]]
lfw = {k: mv["anh_day_du_val_test"][es == k] for k in ("val", "test")}


def make_bank():
    c = []
    for kind, pat in PATTERNS.items():
        nx, ny = max(p[0] for p in pat)+1, max(p[1] for p in pat)+1
        for w in range(2, 24//nx+1):
            for h in range(2, 24//ny+1):
                for x in range(0, 24-nx*w+1, 2):
                    for yy in range(0, 24-ny*h+1, 2):
                        r = [(x+dx*w, yy+dy*h, w, h, k) for dx, dy, k in pat]
                        dt = w*h*(1 if len(pat) == 2 else 2)
                        c.append([(a, b, e, f, k/dt) for a, b, e, f, k in r] + [(0, 0, 0, 0, 0)]*(4-len(r)))
    print("tổng đặc trưng có thể:", len(c), flush=True)
    return np.array([c[i] for i in rng.choice(len(c), N_FEAT, replace=False)])


def feats(p, bank, norm):
    a = p.astype(np.float64)/255
    ii = np.pad(a, ((0, 0), (1, 0), (1, 0))).cumsum(1).cumsum(2)
    sd = np.maximum(a.reshape(len(a), -1).std(1), 10/255) if norm else 1.0
    F = np.empty((len(p), len(bank)), np.float32)
    for j, rs in enumerate(bank):
        v = 0
        for x, yy, w, h, k in rs:
            if k:
                x, yy, w, h = int(x), int(yy), int(w), int(h)
                v = v + k*(ii[:, yy+h, x+w]-ii[:, yy, x+w]-ii[:, yy+h, x]+ii[:, yy, x])
        F[:, j] = v/sd
    return F


def boost(F, lab):
    """AdaBoost + stump như adaboost_numpy.py, mỗi vòng xét SUB đặc trưng ngẫu nhiên cho nhanh."""
    yy = np.where(lab == 1, 1.0, -1.0); n = len(yy)
    order = np.argsort(F, axis=0).astype(np.int32)
    w = np.where(yy > 0, 0.5/(yy > 0).sum(), 0.5/(yy < 0).sum()); st = []
    for _ in range(T):
        js = rng.choice(F.shape[1], SUB, replace=False); o = order[:, js]
        c = np.cumsum((w*yy)[o], axis=0)[:-1]          # P(+)-P(-) phía dưới ngưỡng
        xs = np.take_along_axis(F[:, js], o, axis=0); valid = xs[1:] > xs[:-1]
        e = np.where(valid, w[yy < 0].sum()+c, np.nan)
        lo, hi = np.nanargmin(e), np.nanargmax(e)
        p, i, er = (1., lo, e.flat[lo]) if e.flat[lo] <= 1-e.flat[hi] else (-1., hi, 1-e.flat[hi])
        r, q = np.unravel_index(i, e.shape); j = js[q]
        thr = (float(xs[r, q])+float(xs[r+1, q]))/2
        al = .5*np.log((1-er)/max(er, 1e-10)); h = np.where(F[:, j] > thr, p, -p)
        w = w*np.exp(-al*yy*h); w /= w.sum(); st.append((j, thr, p, al))
    return st


def save(path, st, bank, norm):
    """Mốc loại sớm: giữ 99,5% ảnh mặt validation ở mỗi mốc."""
    j = [s[0] for s in st]; F = feats(VAL_FACE, bank[j], norm)
    thr, pol, al = (np.array([s[i] for s in st]) for i in (1, 2, 3))
    cum = np.cumsum(al*np.where(F > thr, pol, -pol), axis=1)
    moc = np.array([m for m in (10, 25, 50, 100, 150, 200) if m < len(st)])
    nm = np.quantile(cum[:, moc-1], .005, axis=0, method="lower")-1e-6
    np.savez(path, o=bank[j], thr=thr, pol=pol, alpha=al, chuan_hoa=norm, moc=moc, nguong_moc=nm, nguong=0.0, lang_gieng=3)


def evaluate(name, path):
    m = BoPhatHien(path); raw = [m.quet(a, nguong=-99., **QUET)[:2] for a in lfw["val"]]
    best = None
    for k in (1, 3, 5, 8):                              # chọn (ngưỡng, láng giềng) trên validation
        for t in np.linspace(8, -2, 101):          # hạ dần đến khi đạt 95% phát hiện
            hit = ex = 0
            for b, s in raw:
                q = s >= t; h, _ = gop(b[q], s[q], k)
                ok = len(h) and (iou(GT, h) >= .4).any(); hit += bool(ok); ex += len(h)-bool(ok)
            if hit/len(raw) >= .95:
                if best is None or ex < best[0]:
                    best = (ex, t, k, hit)
                break
    if best is None:
        print(name, "không đạt 95% trên val", flush=True); return dict(cau_hinh=name)
    ex, t, k, hit = best; z = dict(np.load(path)); z.update(nguong=t, lang_gieng=k); np.savez(path, **z)
    m = BoPhatHien(path); r = dict(cau_hinh=name, nguong=t, lang_gieng=k, phat_hien_val=hit/len(raw), khung_thua_val=ex/len(raw))
    hit = ex = 0
    for a in lfw["test"]:
        h = m.phat_hien(a, **QUET)[0]; ok = len(h) and (iou(GT, h) >= .4).any(); hit += bool(ok); ex += len(h)-bool(ok)
    r.update(phat_hien_test=hit/len(lfw["test"]), khung_thua_test=ex/len(lfw["test"]))
    t0 = time.perf_counter()
    r["bao_nham_moi_anh_nen"] = np.mean([len(m.phat_hien(a, **QUET)[0]) for a in bg["danh_gia"]])
    r["ms_moi_anh_nen"] = 1000*(time.perf_counter()-t0)/len(bg["danh_gia"])
    print({a: b if isinstance(b, str) else round(float(b), 4) for a, b in r.items()}, flush=True)
    return r


res = []
v2 = joblib.load(MOD/"adaboost_v2.joblib")
b2 = np.array([[(x+dx*b, yy+dy*b, b, b, k/((1 if kd in ("two_x", "two_y") else 2)*b*b)) for dx, dy, k in PATTERNS[kd]]
               + [(0, 0, 0, 0, 0)]*(4-len(PATTERNS[kd])) for kd, x, yy, b in SPECS])
save(MOD/"adaboost_v2.npz", v2["model"].stumps_, b2, False); res.append(evaluate("v2 (258 đặc trưng)", MOD/"adaboost_v2.npz"))
bank = make_bank(); neg0 = np.concatenate([imgs[sp["train"]][y[sp["train"]] == 0], nen])
for norm in (False, True):
    neg = neg0; path = MOD/f"adaboost_v3_{'chuan' if norm else 'tho'}.npz"; FF = feats(FACE, bank, norm)
    for v in range(VONG_DAO+1):
        t0 = time.time(); st = boost(np.r_[FF, feats(neg, bank, norm)], np.r_[np.ones(len(FACE)), np.zeros(len(neg))])
        save(path, st, bank, norm); print("vòng", v, "nền", len(neg), round(time.time()-t0), "s", flush=True)
        if v == VONG_DAO:
            break
        m, add = BoPhatHien(path), []
        for a in bg["train"]:
            for a in (a, a[:, ::-1]):
                b, s, _ = m.quet(np.ascontiguousarray(a), nguong=0., **QUET)
                if len(b):
                    h, con = [], np.argsort(-s)
                    while len(con) and len(h) < MOI_ANH:
                        h.append(b[con[0]]); con = con[iou(b[con[0]], b[con]) < .3]
                    add += [np.asarray(Image.fromarray(a).resize((24, 24), Image.BILINEAR, box=(x, yy, min(x+c, a.shape[1]), min(yy+c, a.shape[0])))) for x, yy, c in h]
        if add:
            neg = np.unique(np.concatenate([neg, np.stack(add)]), axis=0)
    res.append(evaluate(f"v3 (2.500 đặc trưng{', chuẩn hóa tương phản' if norm else ''})", path))
    pd.DataFrame(res).to_csv(OUT/"train_v3.csv", index=False, encoding="utf-8-sig")
