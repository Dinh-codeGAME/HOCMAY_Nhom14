"""Ứng dụng demo phát hiện khuôn mặt - Nhóm 14.  Chạy: bấm đúp CHAY_DEMO.bat"""
from pathlib import Path
import time
import tkinter as tk
from tkinter import filedialog, messagebox, ttk
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps, ImageTk
from bo_phat_hien import BoPhatHien

GOC = Path(__file__).resolve().parent
MO_HINH = GOC / "models/demo/adaboost_v3.npz"
XML = GOC / "models/demo/haarcascade_frontalface_default.xml"
RONG, CAO = 960, 600
MAU = {"nhom": "#00d26a", "opencv": "#2f8bff"}


def font(c):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, c)
        except OSError:
            pass
    return ImageFont.load_default(c)


class App:
    def __init__(self, root):
        self.root, self.cap, self.anh, self.khung = root, None, None, None
        root.title("Phát hiện khuôn mặt: Haar-like + AdaBoost (Nhóm 14)")
        self.nhom = BoPhatHien(MO_HINH)
        self.cv = None
        if XML.exists() and hasattr(cv2, "CascadeClassifier"):
            # đọc nội dung trong Python để chạy được cả khi đường dẫn có dấu tiếng Việt
            fs = cv2.FileStorage(XML.read_text(), cv2.FILE_STORAGE_READ | cv2.FILE_STORAGE_MEMORY)
            c = cv2.CascadeClassifier()
            if c.read(fs.getFirstTopLevelNode()) and not c.empty():
                self.cv = c
        thanh = ttk.Frame(root, padding=8); thanh.pack(fill="x")
        self.nut = ttk.Button(thanh, text="Bật webcam", command=self.webcam); self.nut.pack(side="left")
        ttk.Button(thanh, text="Mở ảnh...", command=self.mo_anh).pack(side="left", padx=6)
        ttk.Button(thanh, text="Lưu kết quả", command=self.luu).pack(side="left")
        self.pp = tk.StringVar(value="Mô hình của nhóm")
        chon = ["Mô hình của nhóm"] + (["OpenCV Haar Cascade", "So sánh cả hai"] if self.cv is not None else [])
        o = ttk.Combobox(thanh, textvariable=self.pp, values=chon, state="readonly", width=22)
        o.pack(side="left", padx=12); o.bind("<<ComboboxSelected>>", lambda e: self.ve_lai())
        ttk.Label(thanh, text="Độ chặt").pack(side="left")
        self.chat = tk.DoubleVar(value=0.0)
        ttk.Scale(thanh, from_=-1.5, to=1.5, variable=self.chat, length=130,
                  command=lambda e: self.ve_lai()).pack(side="left", padx=4)
        ttk.Label(thanh, text="Mặt nhỏ nhất").pack(side="left", padx=(10, 0))
        self.nho = tk.IntVar(value=80)
        s = ttk.Combobox(thanh, textvariable=self.nho, values=[40, 60, 80, 120], state="readonly", width=5)
        s.pack(side="left", padx=4); s.bind("<<ComboboxSelected>>", lambda e: self.ve_lai())
        self.man = tk.Label(root, bg="#1c1f24"); self.man.pack()
        self.tt = ttk.Label(root, padding=8, text="Bấm “Bật webcam” hoặc “Mở ảnh...” để bắt đầu."); self.tt.pack(fill="x")
        self.hien(Image.new("RGB", (RONG, CAO), "#1c1f24"))
        root.protocol("WM_DELETE_WINDOW", self.thoat)

    def xu_ly(self, img):
        """Phát hiện và vẽ khung lên ảnh PIL; trả về ảnh và dòng thông tin."""
        gray = np.asarray(img.convert("L")); ra = img.copy(); d = ImageDraw.Draw(ra)
        net = max(3, img.width // 250); chu = font(max(16, img.width // 40)); tin = []
        if self.pp.get() != "OpenCV Haar Cascade":
            t = time.perf_counter()
            h, _, tong = self.nhom.phat_hien(gray, mat_nho_nhat=self.nho.get(), nguong=self.nhom.nguong + self.chat.get())
            ms = 1000 * (time.perf_counter() - t)
            for x, y, c in h:
                d.rectangle([x, y, x + c, y + c], outline=MAU["nhom"], width=net)
                d.text((x, max(0, y - chu.size - 6)), "Mặt", fill=MAU["nhom"], font=chu)
            tin.append(f"Nhóm (xanh lá): {len(h)} mặt, {ms:.0f} ms, {tong} cửa sổ")
        if self.pp.get() != "Mô hình của nhóm":
            t = time.perf_counter()
            h = self.cv.detectMultiScale(gray, 1.1, 5, minSize=(self.nho.get(),) * 2)
            ms = 1000 * (time.perf_counter() - t)
            for x, y, w, c in h:
                x, y, w, c = map(int, (x, y, w, c))
                d.rectangle([x, y, x + w, y + c], outline=MAU["opencv"], width=net)
            tin.append(f"OpenCV (xanh dương): {len(h)} mặt, {ms:.0f} ms")
        return ra, "     ".join(tin)

    def hien(self, img):
        nen = Image.new("RGB", (RONG, CAO), "#1c1f24"); a = ImageOps.contain(img, (RONG, CAO))
        nen.paste(a, ((RONG - a.width) // 2, (CAO - a.height) // 2))
        self.tk_anh = ImageTk.PhotoImage(nen); self.man.configure(image=self.tk_anh)

    def ve_lai(self):
        if self.anh is not None and self.cap is None:
            self.khung, t = self.xu_ly(self.anh); self.hien(self.khung); self.tt.configure(text=t)

    def webcam(self):
        if self.cap is not None:
            return self.tat()
        cap = cv2.VideoCapture(0, cv2.CAP_DSHOW) if hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(0)
        if not cap.isOpened():
            cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            return messagebox.showerror("Webcam", "Không mở được webcam. Hãy tắt ứng dụng khác đang dùng camera, "
                                        "và kiểm tra quyền camera trong Cài đặt Windows.")
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640); cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        self.cap = cap; self.nut.configure(text="Tắt webcam"); self.lap()

    def lap(self):
        if self.cap is None:
            return
        ok, f = self.cap.read()
        if ok:
            f = cv2.cvtColor(cv2.flip(f, 1), cv2.COLOR_BGR2RGB)
            self.anh = Image.fromarray(f); self.khung, t = self.xu_ly(self.anh)
            self.hien(self.khung); self.tt.configure(text=t)
        self.root.after(10, self.lap)

    def tat(self):
        if self.cap is not None:
            self.cap.release(); self.cap = None; self.nut.configure(text="Bật webcam")

    def mo_anh(self):
        p = filedialog.askopenfilename(filetypes=[("Ảnh", "*.jpg *.jpeg *.png *.bmp *.webp")])
        if p:
            self.nap(p)

    def nap(self, p):
        self.tat()
        try:
            a = ImageOps.exif_transpose(Image.open(p)).convert("RGB")
        except Exception as e:
            return messagebox.showerror("Mở ảnh", f"Không đọc được ảnh: {e}")
        a.thumbnail((1280, 1280)); self.anh = a; self.ve_lai()

    def luu(self):
        if self.khung is None:
            return
        p = GOC / "ket_qua_demo"; p.mkdir(exist_ok=True)
        t = p / time.strftime("%Y%m%d_%H%M%S.png"); self.khung.save(t); self.tt.configure(text=f"Đã lưu: {t}")

    def thoat(self):
        self.tat(); self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk(); App(root); root.mainloop()
