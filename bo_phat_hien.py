"""Bộ phát hiện khuôn mặt nhanh: đặc trưng Haar + AdaBoost, tính thẳng trên ảnh tích phân.

Mô hình lưu trong tệp .npz (chỉ gồm mảng số). Mỗi stump t:
  gia_tri = tổng(trọng số * tổng điểm ảnh trong ô) / (chuan * độ lệch chuẩn cửa sổ)
Cửa sổ được loại sớm ở một số mốc stump (cascade mềm), nên phần lớn nền chỉ tốn ít phép tính.
"""
import numpy as np
from PIL import Image

SIZE = 24


def tich_phan(a):
    return np.pad(a, ((1, 0), (1, 0))).cumsum(0).cumsum(1)


class BoPhatHien:
    def __init__(self, path):
        z = np.load(path)
        self.o, self.thr, self.pol, self.alpha = z["o"], z["thr"], z["pol"], z["alpha"]
        self.chuan_hoa, self.moc, self.nguong_moc = bool(z["chuan_hoa"]), z["moc"], z["nguong_moc"]
        self.nguong, self.lang_gieng = float(z["nguong"]), int(z["lang_gieng"])
        self.so_lan_stump = 0      # đếm số lần tính stump, để đo lợi ích của việc loại sớm

    def quet(self, gray, mat_nho_nhat=80, he_so=1.1, buoc=2, nguong=None):
        """Trả về hộp (x, y, cạnh), điểm của các cửa sổ dương, và tổng số cửa sổ đã quét."""
        nguong = self.nguong if nguong is None else nguong
        img = Image.fromarray(gray); s = SIZE / max(SIZE, mat_nho_nhat)
        B, S, tong = [], [], 0
        while min(gray.shape) * s >= SIZE:
            r = np.asarray(img.resize((round(img.width * s), round(img.height * s)),
                                      Image.BILINEAR), dtype=np.float64) / 255
            if min(r.shape) < SIZE:
                break
            gy, gx = np.mgrid[0:r.shape[0] - SIZE + 1:buoc, 0:r.shape[1] - SIZE + 1:buoc]
            gy, gx = gy.ravel(), gx.ravel(); tong += len(gx)
            ii, W = tich_phan(r), r.shape[1] + 1
            goc = gy * W + gx; f = ii.ravel()

            def tong_o(q, x, y, w, h):
                p = q + y * W + x
                return f[p + h * W + w] - f[p + w] - f[p + h * W] + f[p]
            if self.chuan_hoa:
                n = SIZE * SIZE
                tb = tong_o(goc, 0, 0, SIZE, SIZE) / n
                f2 = tich_phan(r * r).ravel(); p = goc
                bp = (f2[p + SIZE * W + SIZE] - f2[p + SIZE] - f2[p + SIZE * W] + f2[p]) / n
                sd = np.maximum(np.sqrt(np.maximum(bp - tb * tb, 0)), 10 / 255)
            else:
                sd = np.ones(len(goc))
            diem, con = np.zeros(len(goc)), np.arange(len(goc))
            for t in range(len(self.thr)):
                self.so_lan_stump += len(goc)
                v = 0.0
                for x, y, w, h, k in self.o[t]:
                    if k:
                        v = v + k * tong_o(goc, int(x), int(y), int(w), int(h))
                diem += self.alpha[t] * np.where(v / sd > self.thr[t], self.pol[t], -self.pol[t])
                m = np.flatnonzero(self.moc == t + 1)
                if len(m):
                    ok = diem >= self.nguong_moc[m[0]]
                    goc, sd, diem, con = goc[ok], sd[ok], diem[ok], con[ok]
                    if not len(goc):
                        break
            ok = diem >= nguong
            if ok.any():
                c = con[ok]
                B.append(np.c_[gx[c], gy[c], np.full(len(c), SIZE)] / s); S.append(diem[ok])
            s /= he_so
        if not B:
            return np.empty((0, 3)), np.empty(0), tong
        return np.concatenate(B), np.concatenate(S), tong

    def quet_doi_xung(self, gray, **kw):
        """Quét ảnh gốc và ảnh lật gương rồi gộp phiếu, để kết quả không phụ thuộc hướng mặt."""
        b, s, n = self.quet(gray, **kw)
        b2, s2, n2 = self.quet(np.ascontiguousarray(gray[:, ::-1]), **kw)
        b2[:, 0] = gray.shape[1] - b2[:, 0] - b2[:, 2]
        return np.concatenate([b, b2]), np.concatenate([s, s2]), n + n2

    def phat_hien(self, gray, lang_gieng=None, **kw):
        """Gộp các khung chồng nhau; chỉ giữ nhóm có đủ số khung láng giềng."""
        b, s, tong = self.quet_doi_xung(gray, **kw)
        return *gop(b, s, self.lang_gieng if lang_gieng is None else lang_gieng), tong


def iou(a, b):
    w = np.clip(np.minimum(a[0] + a[2], b[:, 0] + b[:, 2]) - np.maximum(a[0], b[:, 0]), 0, None)
    h = np.clip(np.minimum(a[1] + a[2], b[:, 1] + b[:, 2]) - np.maximum(a[1], b[:, 1]), 0, None)
    return w * h / (a[2] ** 2 + b[:, 2] ** 2 - w * h)


def gop(b, s, lang_gieng):
    hop, diem = [], []
    con = np.argsort(-s)
    while len(con):
        u = iou(b[con[0]], b[con]); nhom = con[u >= 0.4]
        if len(nhom) >= lang_gieng:
            h = b[nhom].mean(0)
            # bỏ khung nằm phần lớn trong khung đã nhận
            trong = any(max(0, min(h[0]+h[2], k[0]+k[2]) - max(h[0], k[0])) *
                        max(0, min(h[1]+h[2], k[1]+k[2]) - max(h[1], k[1])) > 0.5 * min(h[2], k[2])**2 for k in hop)
            if not trong:
                hop.append(h); diem.append(len(nhom))
        con = con[u < 0.4]
    return np.array(hop).reshape(-1, 3), np.array(diem)
