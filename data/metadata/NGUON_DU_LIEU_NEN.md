# Nguồn dữ liệu nền (non-face) bổ sung

**Nguồn:** Li, F.-F., Andreeto, M., Ranzato, M., & Perona, P. (2022). *Caltech 101* (Version 1.0) [Data set]. CaltechDATA. https://doi.org/10.22002/D1.20086
**Trang tải:** https://data.caltech.edu/records/mzrjq-6wc02
**Giấy phép:** Creative Commons Attribution 4.0 (CC BY 4.0), phải ghi nguồn khi dùng lại.

## Quy trình lọc
1. Bỏ `BACKGROUND_Google` (đã dùng ở bộ cũ, tránh rò rỉ) và `Faces`, `Faces_easy`, `buddha`, `dollar_bill`, `garfield`, `snoopy`, `cougar_face`.
2. Lấy ngẫu nhiên tối đa 10 ảnh từ mỗi nhóm trong 94 nhóm còn lại (seed 42): 940 ảnh.
3. Bộ dò mặt MTCNN (facenet-pytorch 2.6.0, ngưỡng 0,5/0,6/0,6): loại 116 ảnh nghi có mặt. Thử trên 49 ảnh nhóm `Faces`: bắt được cả 49.
4. Loại 2 ảnh gần trùng (dHash).
5. Duyệt bằng mắt (do trợ lý AI Claude thực hiện trên ảnh thu nhỏ): loại thêm 39 ảnh có người, mặt vẽ hoặc còn nghi ngờ.
6. Còn **783 ảnh**: 626 để train, 157 để đánh giá. Hai phần thuộc các nhóm ảnh khác nhau.

Trạng thái từng ảnh: `caltech_nen_bosung.csv`. Mẫu 24x24: `data/processed/nonface_bosung.npz`, nguồn từng mẫu ở `nonface_bosung_metadata.csv`.
