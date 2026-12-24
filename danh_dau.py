"""Đánh dấu khung mặt thật bằng chuột. Chạy từ thư mục gốc: python danh_dau.py

Chép ảnh vào anh_thu/ rồi chạy. Với mỗi ảnh, kéo chuột từ góc này sang góc kia của mặt.
QUY ƯỚC KHUNG (cả nhóm phải theo giống nhau): trên = lông mày, dưới = cằm,
hai bên = mép mặt, không tính tai. Đánh dấu MỌI mặt nhìn rõ, không chỉ mặt dễ.

Phím:  Enter / Space  lưu ảnh này, sang ảnh sau (không có khung = ảnh không có mặt)
       z  xóa khung vừa vẽ        b  quay lại ảnh trước        q / Esc  thoát

Kết quả trong anh_thu/:
  nhan.csv      anh,x,y,w,h theo pixel ảnh gốc; ảnh không có mặt có một dòng để trống x,y,w,h
  chia_tap.csv  anh,tap: khoảng 1/3 "chinh" (chọn tham số), còn lại "test"
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

DUOI = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COT = ["anh", "x", "y", "w", "h"]
CUA_SO = "Danh dau khuon mat"
MAN_HINH = (1200, 750)          # kích thước hiển thị tối đa
CANH_NHO_NHAT = 5               # bỏ qua khung do lỡ bấm chuột (pixel màn hình)


def doc_anh(duong_dan):
    """Đọc ảnh RGB, xoay đúng chiều theo EXIF (ảnh điện thoại hay bị nằm ngang)."""
    with Image.open(duong_dan) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def liet_ke_anh(thu_muc):
    return sorted(p.name for p in Path(thu_muc).iterdir() if p.suffix.lower() in DUOI)


def doc_nhan(thu_muc):
    """Trả về {tên ảnh: [(x, y, w, h), ...]}; danh sách rỗng = ảnh không có mặt."""
    tep = Path(thu_muc) / "nhan.csv"
    nhan = {}
    if tep.exists():
        for r in pd.read_csv(tep, dtype={"anh": str}).itertuples():
            khung = nhan.setdefault(r.anh, [])
            if not pd.isna(r.x):
                khung.append((int(r.x), int(r.y), int(r.w), int(r.h)))
    return nhan


def ghi_nhan(thu_muc, nhan):
    dong = []
    for ten in sorted(nhan):
        dong += [(ten, *k) for k in nhan[ten]] or [(ten, None, None, None, None)]
    bang = pd.DataFrame(dong, columns=COT).astype({c: "Int64" for c in COT[1:]})
    bang.to_csv(Path(thu_muc) / "nhan.csv", index=False, encoding="utf-8-sig")


def chia_tap(thu_muc, ten_anh, seed=42):
    """Chia ngẫu nhiên 1/3 chỉnh, 2/3 test, TRƯỚC khi xem kết quả của mô hình.

    Ảnh đã chia giữ nguyên tập cũ; chỉ ảnh mới thêm được chia tiếp.
    """
    tep = Path(thu_muc) / "chia_tap.csv"
    tap = {}
    if tep.exists():
        tap = dict(pd.read_csv(tep, dtype=str)[["anh", "tap"]].values)
    moi = [t for t in ten_anh if t not in tap]
    if moi:
        np.random.default_rng(seed + len(tap)).shuffle(moi)
        da_co = sum(tap.get(t) == "chinh" for t in ten_anh)
        can_them = max(0, round(len(ten_anh) / 3) - da_co)
        for i, t in enumerate(moi):
            tap[t] = "chinh" if i < can_them else "test"
        pd.DataFrame(sorted(tap.items()), columns=["anh", "tap"]).to_csv(
            tep, index=False, encoding="utf-8-sig")
    return tap


class Ve:
    """Giữ các khung của một ảnh và xử lý sự kiện chuột (tọa độ màn hình)."""

    def __init__(self, anh, khung):
        self.rong, self.cao = anh.size
        self.ti_le = min(MAN_HINH[0] / self.rong, MAN_HINH[1] / self.cao, 1.0)
        co = (max(1, round(self.rong * self.ti_le)), max(1, round(self.cao * self.ti_le)))
        self.nen = cv2.cvtColor(np.array(anh.resize(co)), cv2.COLOR_RGB2BGR)
        self.khung = list(khung)
        self.dau = self.cuoi = None

    def chuot(self, su_kien, x, y, *_):
        if su_kien == cv2.EVENT_LBUTTONDOWN:
            self.dau = self.cuoi = (x, y)
        elif su_kien == cv2.EVENT_MOUSEMOVE and self.dau:
            self.cuoi = (x, y)
        elif su_kien == cv2.EVENT_LBUTTONUP and self.dau:
            (x1, x2), (y1, y2) = sorted((self.dau[0], x)), sorted((self.dau[1], y))
            self.dau = self.cuoi = None
            if min(x2 - x1, y2 - y1) < CANH_NHO_NHAT:
                return
            # Đổi từ pixel màn hình về pixel ảnh gốc, cắt phần tràn ra ngoài
            x1, x2 = (min(max(round(v / self.ti_le), 0), self.rong) for v in (x1, x2))
            y1, y2 = (min(max(round(v / self.ti_le), 0), self.cao) for v in (y1, y2))
            if x2 > x1 and y2 > y1:
                self.khung.append((x1, y1, x2 - x1, y2 - y1))

    def hinh(self, chu):
        h = self.nen.copy()
        for x, y, w, c in self.khung:
            p1 = (round(x * self.ti_le), round(y * self.ti_le))
            p2 = (round((x + w) * self.ti_le), round((y + c) * self.ti_le))
            cv2.rectangle(h, p1, p2, (0, 255, 0), 2)
        if self.dau:
            cv2.rectangle(h, self.dau, self.cuoi, (0, 200, 255), 1)
        # cv2.putText không vẽ được chữ có dấu nên dùng chữ không dấu
        for mau, day in (((0, 0, 0), 4), ((255, 255, 255), 1)):
            cv2.putText(h, chu, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mau, day, cv2.LINE_AA)
        return h


def danh_dau(thu_muc, can_lam, nhan):
    cv2.namedWindow(CUA_SO, cv2.WINDOW_AUTOSIZE)
    i = 0
    try:
        while i < len(can_lam):
            ten = can_lam[i]
            ve = Ve(doc_anh(Path(thu_muc) / ten), nhan.get(ten, []))
            cv2.setMouseCallback(CUA_SO, ve.chuot)
            while True:
                cv2.imshow(CUA_SO, ve.hinh(
                    f"{i + 1}/{len(can_lam)}  {len(ve.khung)} khung | "
                    "Enter: luu  z: xoa  b: lui  q: thoat"))
                phim = cv2.waitKey(20) & 0xFF
                if cv2.getWindowProperty(CUA_SO, cv2.WND_PROP_VISIBLE) < 1:
                    return                          # bấm nút X của cửa sổ
                if phim in (13, 32):
                    nhan[ten] = ve.khung
                    ghi_nhan(thu_muc, nhan)         # lưu ngay, thoát giữa chừng không mất
                    print(f"  {ten}: {len(ve.khung)} mặt")
                    i += 1
                    break
                if phim == ord("z") and ve.khung:
                    ve.khung.pop()
                if phim == ord("b"):
                    i = max(0, i - 1)
                    break
                if phim in (27, ord("q")):
                    return
    finally:
        cv2.destroyAllWindows()


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="Đánh dấu khung mặt trong anh_thu/")
    ap.add_argument("--thu-muc", default="anh_thu")
    ap.add_argument("--sua", nargs="+", metavar="ANH", help="đánh dấu lại các ảnh này")
    a = ap.parse_args()

    ten_anh = liet_ke_anh(a.thu_muc)
    if not ten_anh:
        sys.exit(f"Chưa có ảnh nào trong {a.thu_muc}/. Hãy chép ảnh vào rồi chạy lại.")
    if a.sua and (sai := set(a.sua) - set(ten_anh)):
        sys.exit(f"Không tìm thấy ảnh: {', '.join(sorted(sai))}")
    chia_tap(a.thu_muc, ten_anh)
    nhan = doc_nhan(a.thu_muc)
    can_lam = a.sua or [t for t in ten_anh if t not in nhan]
    print(f"{len(ten_anh)} ảnh, cần đánh dấu {len(can_lam)} ảnh.")
    if can_lam:
        danh_dau(a.thu_muc, can_lam, nhan)
    xong = [t for t in ten_anh if t in nhan]
    print(f"Đã đánh dấu {len(xong)}/{len(ten_anh)} ảnh, "
          f"tổng {sum(len(nhan[t]) for t in xong)} mặt.")


if __name__ == "__main__":
    main()
