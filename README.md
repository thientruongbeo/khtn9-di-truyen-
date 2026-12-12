# Mô phỏng sàng lọc hình thái khuôn mặt – KHTN 9 (Kết nối tri thức)

Công cụ học tập minh họa Bài 46 (Đột biến NST) và Bài 47 (Di truyền học với con người).
**Không phải công cụ chẩn đoán y khoa.**

## Cài đặt và chạy
```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```
Mở địa chỉ hiện trong terminal (thường là http://localhost:8501). Không có ảnh thật? Chọn chế độ **Demo**.

Tối thiểu chỉ cần `streamlit numpy scikit-learn Pillow`. `mediapipe` và `opencv-python-headless` là tùy chọn:
thiếu cả hai thì ảnh tải lên sẽ báo không tìm thấy khuôn mặt (chế độ Demo vẫn chạy).

## Cấu trúc
| Tệp | Vai trò |
|---|---|
| `app.py` | Giao diện Streamlit (3 tab: sàng lọc, tra cứu KHTN 9, giới hạn) |
| `vision_features.py` | Điểm mốc khuôn mặt, tỷ lệ hình học, sắc độ, vẽ ảnh demo |
| `screening_model.py` | Mẫu tham chiếu, dữ liệu tổng hợp, huấn luyện, chấm điểm, giải thích |
| `khtn9_knowledge.py` | Kiến thức tóm lược và cảnh báo |
| `make_samples.py` | Tạo ảnh mẫu: `python make_samples.py samples` |
| `.streamlit/config.toml` | Bảng màu Sage & Slate |

## Cách hoạt động
1. Ảnh → 15 điểm mốc (MediaPipe; dự phòng OpenCV) → xoay theo trục trán–cằm.
2. 8 tỷ lệ hình học + 2 độ tương phản màu (tóc–da, mắt–da). Độ sáng tuyệt đối chỉ để minh họa.
3. Hồi quy logistic (scikit-learn) cho điểm tương đồng với 5 nhóm tham chiếu và nhóm đối chứng.
4. Giải thích: 4 đặc trưng đóng góp nhiều nhất = (hệ số nhóm − hệ số đối chứng) × giá trị chuẩn hóa.

## Dùng MediaPipe Face Landmarker (tùy chọn)
Tải `face_landmarker.task` từ trang MediaPipe Face Landmarker và đặt cạnh `app.py`; nếu có tệp này,
chương trình dùng Tasks API, nếu không sẽ dùng `mp.solutions.face_mesh`.

## Huấn luyện lại
`screening_model.train_from_csv("du_lieu.csv")` – CSV gồm các cột trong `MODEL_FEATURES` và cột `label`
(`control, down, turner, cdc, cleft, albino`). Chỉ dùng dữ liệu có sự đồng ý và đã ẩn danh.

## Giới hạn quan trọng
- Mô hình học từ **dữ liệu tổng hợp** do mô tả trong bài học, chưa kiểm chứng trên ảnh thật.
- Ngưỡng đối chứng (`CONTROL`, `SD`) là giá trị ước lượng; hãy hiệu chỉnh nếu muốn dùng nghiêm túc.
- Ảnh demo được vẽ từ chính các giá trị tham chiếu nên chỉ kiểm tra đường xử lý.
- Turner chủ yếu biểu hiện ngoài khuôn mặt; bạch tạng phụ thuộc ánh sáng và màu da.

## Đưa lên web host
Streamlit cần một **tiến trình Python chạy liên tục**, nên không chạy được trên hosting chia sẻ kiểu cPanel/PHP.
Chọn một trong các cách sau (các gói miễn phí và giới hạn có thể thay đổi, hãy xem trang của nhà cung cấp):

| Cách | Cần làm |
|---|---|
| **Streamlit Community Cloud** (dễ nhất) | Đưa thư mục lên GitHub → đăng nhập share.streamlit.io → chọn repo, tệp chính `app.py`, Python 3.11. Tệp `packages.txt` tự cài thư viện hệ thống. |
| **Docker** (Render, Railway, Fly.io, VPS…) | Dùng `Dockerfile` có sẵn: `docker build -t khtn9 .` rồi `docker run -p 8501:8501 khtn9`. Nền tảng cấp biến `PORT` thì Dockerfile tự nhận. |
| **Nền tảng kiểu Procfile** | Dùng `Procfile`; lệnh khởi động đã nhận `$PORT`. |

Lưu ý khi công khai:
- Camera trình duyệt chỉ hoạt động trên địa chỉ **HTTPS**.
- Máy chủ công khai sẽ nhận ảnh của người dùng. Nếu dùng cho lớp học (học sinh là trẻ vị thành niên), đặt biến môi trường
  `KHTN9_DEMO_ONLY=1` để tắt tải ảnh/camera, chỉ còn chế độ Demo. Nếu để bật, ứng dụng yêu cầu tích xác nhận đồng ý trước khi tải ảnh.
- Nếu `mediapipe` lỗi trên máy chủ (thiếu thư viện đồ họa), ứng dụng vẫn chạy và tự chuyển sang OpenCV hoặc chế độ Demo.
