# Phát hiện khuôn mặt người trong ảnh (Nhóm 14, CNTT K22H, ICTU)

Đồ án học phần Học máy. Nhóm dùng đặc trưng Haar-like và AdaBoost (tự cài bằng NumPy) theo hướng
Viola–Jones, đối chiếu với các thuật toán khác và với Haar Cascade của OpenCV.

## 1. Chạy nhanh

Cần Python 3.12. Trên Windows, mở Command Prompt rồi chạy lần lượt:

```bash
git clone https://github.com/Dinh-codeGAME/HOCMAY_Nhom14.git
cd HOCMAY_Nhom14
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
tar -xf du_lieu_nhom14.zip
python chay_lai.py
```

Lệnh cuối mất khoảng 1–3 phút: huấn luyện lại AdaBoost và cascade, rồi so với số liệu trong báo cáo.
Kết quả đúng là dòng `Kết quả: 10/10 chỉ số khớp báo cáo.`

Mở ứng dụng demo (không cần giải nén dữ liệu): bấm đúp `CHAY_DEMO.bat` hoặc chạy `python demo_webcam.py`.

## 2. Dữ liệu

Dữ liệu nằm trong tệp `du_lieu_nhom14.zip` (khoảng 65 MB) ở thư mục gốc. Mở Terminal tại thư mục dự án và giải nén:

```bash
tar -xf du_lieu_nhom14.zip
```

Giải nén xong sẽ có hai thư mục `data/processed/` và `data/raw/`:

| Đường dẫn | Nội dung |
|---|---|
| `data/processed/haar_features.npy`, `labels.npy`, `split_indices.npz` | 3.589 mẫu × 258 đặc trưng, nhãn, chỉ số chia tập |
| `data/processed/images_24x24.npy`, `metadata.csv` | ảnh con và nguồn của từng mẫu |
| `data/processed/mat_vuong*`, `mat_bien_the.npz`, `nonface_bosung*` | dữ liệu bổ sung cho v2, v3 |
| `data/raw/backgrounds/caltech101_bosung/` | 783 ảnh nền đã lọc |
| `data/raw/faces/caltech_faces/` | 435 ảnh thực để đánh giá độc lập (khung ở `data/metadata/caltech_faces_khung.csv`) |

Nguồn: LFW (http://vis-www.cs.umass.edu/lfw/) và Caltech-101 (https://doi.org/10.22002/D1.20086, CC BY 4.0).
Cách lọc ảnh nền: `data/metadata/NGUON_DU_LIEU_NEN.md`.

## 3. Mã nguồn

| Tệp | Vai trò |
|---|---|
| `haar_extractor.py` | 258 đặc trưng Haar-like bằng ảnh tích phân |
| `adaboost_numpy.py` | AdaBoost + Decision Stump và cascade 3 tầng, chỉ dùng NumPy |
| `bo_phat_hien.py` | cửa sổ trượt đa tỷ lệ, loại sớm, gộp khung |
| `demo_webcam.py` | ứng dụng demo |
| `thuc_hanh_mau.py` | khung mã nạp dữ liệu và đánh giá nhanh trong Python |
| `01_Week4_*.ipynb`, `02_Week6_*.ipynb`, `week8/` | khảo sát dữ liệu, huấn luyện 6 mô hình, tối ưu và ablation |

## 4. Chạy lại từng thực nghiệm

Chạy từ thư mục gốc, seed cố định 42. Kết quả ghi vào `reports/bosung/`, hình ghi vào `bao_cao/images/`.

| Lệnh | Mục trong báo cáo |
|---|---|
| `python eda_anh_con.py`, `python hinh_mau_du_lieu.py` | Khảo sát ảnh con và quan hệ đặc trưng–nhãn |
| `python doi_chieu_hog.py` | Đối chiếu HOG + Linear SVM |
| `python thi_nghiem.py` | NumPy so với Scikit-learn, khảo sát tham số, cascade |
| `python phan_tich_adaboost.py` | Đường cong học tập, đặc trưng quan trọng, từng tầng cascade |
| `python danh_gia_anh_thuc.py` (20–40 phút) | Đánh giá trên 435 ảnh thực, so với OpenCV |
| `python so_sanh_opencv_lfw.py` | So với OpenCV trên ảnh LFW |

Huấn luyện lại mô hình v3 từ đầu (khoảng 1 giờ, cần ảnh LFW gốc trong `data/raw/faces/`), chạy lần lượt:

```bash
python tao_mat_vuong.py .
python tao_bien_the.py .
python them_du_lieu_nen.py
python train_v2.py
python train_v3.py
python chon_nguong_v3.py
```
Ảnh LFW gốc không có trong tệp zip; các ô đầu của `01_Week4_EDA_FaceDetection.ipynb` sẽ tự tải về (cần mạng).
## 5. Báo cáo

`bao_cao/main_v3.tex`, biên dịch bằng XeLaTeX hai lần (trên Overleaf: Menu > Compiler > XeLaTeX).

## 6. Sử dụng công cụ AI

Nhóm có dùng ChatGPT, Gemini, Antigravity và Claude / Claude Code. Phạm vi sử dụng được khai báo ở phần Lời cam đoan của báo cáo.
