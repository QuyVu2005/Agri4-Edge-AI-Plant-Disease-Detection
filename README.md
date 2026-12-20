# Nhận diện vùng bệnh trên lá sử dùng Yolov11

Phần thị giác máy tính nhận ảnh lá, lọc vùng phát hiện theo độ tin cậy và xuất tọa độ để mô-đun khác đọc.YOLO11 trên Raspberry Pi với bốn nhóm bệnh gồm đốm trắng, rỉ sắt, thán thư và sương mai.

![Ví dụ đầu ra mô phỏng](examples/annotated.png) 
![Ví dụ đầu ra mô phỏng](examples/annoted2.jpg)

## Lưu đồ thuật toán phát hiện và định vị vùng bệnh

![Ví dụ đầu ra mô phỏng](examples/annoted5.png)
<p align="center">
  <i>Hình 1. Lưu đồ thuật toán phát hiện và định vị vùng bệnh trên lá dưa leo sử dụng mạng CNN.</i>
</p>

Thuật toán sử dụng mạng nơ-ron tích chập (Convolutional Neural Network – CNN)
để đồng thời thực hiện hai nhiệm vụ phân loại bệnh và định vị vùng bệnh
trên hình ảnh lá cây.

Quy trình xử lý bao gồm 6 giai đoạn chính:

1. **Image Acquisition – Thu nhận hình ảnh**
   - Thu nhận hình ảnh lá cây từ camera hoặc dữ liệu ảnh đầu vào.

2. **Image Preprocessing – Tiền xử lý hình ảnh**
   - Thay đổi kích thước ảnh về 384 × 384 pixel.
   - Chuẩn hóa giá trị pixel trước khi đưa vào mô hình.

3. **Feature Extraction – Trích xuất đặc trưng**
   - Sử dụng CNN Backbone để trích xuất các đặc trưng về màu sắc,
     hình dạng, đường biên và kết cấu của vùng bệnh.

4. **Dual-Head Prediction – Dự đoán hai nhánh**
   - **Classification Head:** Phân loại bệnh và xác định độ tin cậy.
   - **Bounding Box Regression Head:** Dự đoán tọa độ vùng bệnh (x, y, w, h).

5. **Post-processing – Hậu xử lý**
   - Kết hợp kết quả từ hai nhánh dự đoán.
   - Loại bỏ các dự đoán có độ tin cậy thấp.
   - Quy đổi tọa độ về kích thước ảnh gốc.
   - Vẽ khung định vị vùng bệnh (Bounding Box).

6. **Output – Hiển thị kết quả**
   - Hiển thị tên bệnh, độ tin cậy và vị trí vùng bệnh.
   - Cung cấp dữ liệu tọa độ phục vụ hệ thống phun thuốc có chọn lọc.

## Chạy demo chưa dùng Raspberry Pi

Dùng Python 3.11 hoặc 3.12. Tạo môi trường bằng `python -m venv .venv`, sau đó chạy `.venv\Scripts\activate.bat` trong Windows CMD hoặc `source .venv/bin/activate` trên Linux.

```bash
python -m pip install -r requirements.txt
python -m unittest -v
python detect.py --conf 0.4
```

[detect.py](detect.py) giữ hộp mẫu 0,88 và bỏ hộp 0,15. Thử tăng ngưỡng lên 0,95 để xem kết quả rỗng. Điểm tin cậy trong demo được đặt trước.

## Chạy với mô hình riêng trên CPU

![Ví dụ đầu ra mô phỏng](examples/annoted3.png)

Đặt trọng số YOLO phát hiện bệnh lá từ nguồn tin cậy và ảnh vào thư mục `private/` do bạn tạo. Tên lớp được đọc trực tiếp từ mô hình. Kiểm tra danh sách lớp trước khi diễn giải kết quả.

```bash
python -m pip install -r requirements-yolo.txt
python detect.py --weights private/best.pt --image private/leaf.jpg --conf 0.4
```

## Chạy với mô hình trên Raspberry Pi
![Ví dụ đầu ra mô phỏng](examples/annoted4.png)

```bash
python -m pip install -r requirements-yolo.txt
python detect.py --weights private/best.pt --image private/leaf.jpg --conf 0.4
```

Mỗi lần chạy ghi đè `outputs/annotated.png` và `outputs/result.json`. Chế độ dùng trọng số chưa được kiểm thử trên Raspberry Pi hoặc với mô hình gốc.

## Đọc [JSON mẫu](examples/result.json)

| Trường | Ý nghĩa |
|---|---|
| mode | mock dùng dữ liệu mẫu, model dùng dự đoán YOLO |
| size | Chiều rộng và chiều cao ảnh theo pixel |
| xyxy | Góc trái trên và phải dưới sau khi giới hạn theo kích thước ảnh |
| center_px | Tâm hộp tính từ góc trái trên, trục y hướng xuống |
| predict_ms | Thời gian của một lần gọi predict, gồm khởi động lần đầu, để trống trong demo |

Tâm hộp là tọa độ ảnh. Muốn suy ra vị trí thực cần hiệu chuẩn camera và đo khoảng cách. Chương trình không phát lệnh phun.

[Xem kiểm thử lọc hộp, giới hạn tọa độ và trường hợp không phát hiện](test_detect.py)
