# Nhận diện vùng bệnh trên lá sử dùng Yolov11

Phần thị giác máy tính nhận ảnh lá, lọc vùng phát hiện theo độ tin cậy và xuất tọa độ để mô-đun khác đọc.YOLO11 trên Raspberry Pi với bốn nhóm bệnh gồm đốm trắng, rỉ sắt, thán thư và sương mai.

![Ví dụ đầu ra mô phỏng](examples/annotated.png) 
![Ví dụ đầu ra mô phỏng](examples/annoted2.jpg)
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
