# Mô phỏng sàng lọc hình thái khuôn mặt – KHTN 9 (Kết nối tri thức)

Công cụ học tập minh họa Bài 46 (Đột biến NST) và Bài 47 (Di truyền học với con người).
**Không phải công cụ chẩn đoán y khoa.** Ảnh chỉ xử lý trong bộ nhớ, không lưu.

## Chạy trên máy
```bash
python -m venv .venv
.venv\Scripts\activate           # Mac/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run app.py
```
Chỉ cần cài một lần; các lần sau chỉ kích hoạt venv rồi `streamlit run app.py`. Chế độ **Demo** không cần ảnh thật.

## Cách hoạt động
1. Ảnh → 20 điểm mốc bằng **MediaPipe Face Landmarker (Tasks API)** → xoay theo trục trán–cằm.
2. 8 tỷ lệ hình học (+ 2 độ tương phản màu, chỉ dùng ở chế độ Demo).
3. Kiểm tra chất lượng ảnh (cắt mặt, quay/nghiêng/cúi đầu, nhắm mắt, quá tối/sáng...) → **độ tin cậy phép đo**.
4. Hồi quy logistic chấm điểm tương đồng. Kết quả có 4 trạng thái: đối chứng nổi trội / chưa đủ cơ sở /
   hơi nghiêng về một nhóm / không đủ điều kiện so sánh.
5. Ảnh thật **không chấm điểm** Turner và bạch tạng (dấu hiệu không nằm trên mặt hoặc phụ thuộc ánh sáng, màu da).

Mô hình nhận diện (`face_landmarker.task`, ~4 MB) được **tự tải về lần chạy đầu** vào một thư mục tạm có quyền ghi
(thử lại tối đa 3 lần). Nếu máy chủ không có internet, tải tệp này từ trang MediaPipe Face Landmarker, đặt cạnh `app.py`
và commit lên GitHub. Tệp hỏng sẽ bị bỏ qua và báo lỗi rõ. Có thể đổi nơi lưu hoặc địa chỉ tải bằng biến môi trường
`KHTN9_MODEL_DIR` và `KHTN9_MODEL_URL`.

## Đưa lên Streamlit Cloud
1. Đẩy toàn bộ thư mục lên GitHub. Giữ `requirements.txt` và `packages.txt` ở thư mục gốc của repo
   (`packages.txt` mỗi dòng một gói, không ghi chú), cùng `.streamlit/config.toml`.
2. Trên Streamlit Cloud: **Create app** → chọn repo, nhánh, tệp `app.py`. Nên chọn cùng phiên bản Python với máy bạn
   dùng để chạy thử (Python 3.11 trở lên).
3. Khi sửa `requirements.txt` hoặc `packages.txt`, Streamlit Cloud thường tự cài lại sau khi bạn push. Nếu thấy thay đổi
   chưa được áp dụng, vào **Manage app → Reboot app** để dựng lại. Sau khi reboot, nếu giao diện vẫn hiện kết quả cũ,
   mở menu ⋮ của app và chọn **Clear cache**.
4. Lớp học: thêm secret/biến môi trường `KHTN9_DEMO_ONLY = "1"` để tắt tải ảnh và camera.

`packages.txt` cần có bốn gói: `libgl1`, `libegl1`, `libgles2`, `libglib2.0-0`. MediaPipe nạp các thư viện OpenGL/EGL
khi khởi động, kể cả khi chạy bằng CPU, nên thiếu một trong số đó sẽ báo lỗi dạng
`OSError: libEGL.so.1: cannot open shared object file`. Không thêm `opencv-python(-headless)` vào `requirements.txt`;
`mediapipe` đã kéo theo OpenCV.
Camera trình duyệt chỉ chạy trên HTTPS.

### Khi ảnh thật báo lỗi
- Mở **Chẩn đoán kỹ thuật** ở thanh bên và bấm **Chạy kiểm tra bộ đo**. Công cụ thử lần lượt: thư viện hệ thống,
  nạp MediaPipe, tải mô hình, khởi tạo bộ nhận diện, và cho biết bước nào chưa đạt.
- Báo thiếu một tệp `.so`: thêm gói tương ứng vào `packages.txt` (ví dụ `libEGL.so.1` → `libegl1`,
  `libGLESv2.so.2` → `libgles2`, `libGL.so.1` → `libgl1`), commit rồi Reboot app.
- Đã thêm gói mà vẫn thiếu: mở nhật ký trong **Manage app** và tìm dòng bắt đầu bằng `E:` ở phần cài gói hệ thống.
  Khi một gói không cài được, apt thường dừng và không cài gói nào.
- Không tải được mô hình: kiểm tra máy chủ có truy cập internet, hoặc đặt sẵn `face_landmarker.task` cạnh `app.py`.

## Chạy bằng Docker
```bash
docker build -t khtn9 .
docker run -p 8501:8501 khtn9
```

## Cấu trúc
`app.py` (giao diện) · `vision_features.py` (điểm mốc, tỷ lệ, chất lượng ảnh, ảnh demo) ·
`screening_model.py` (mẫu tham chiếu, huấn luyện, chấm điểm) · `khtn9_knowledge.py` (kiến thức, cảnh báo) ·
`make_samples.py` (ảnh mẫu tổng hợp) · `Dockerfile`, `Procfile`, `packages.txt` (triển khai).

## Giới hạn quan trọng
- Mô hình học từ **dữ liệu tổng hợp**, chưa kiểm chứng trên ảnh thật; người bình thường vẫn có thể bị nghiêng nhầm
  (mô phỏng: khoảng 4% khi độ phân tán đúng giả định, cao hơn nếu thực tế biến thiên lớn hơn).
- Giá trị đối chứng lấy từ mô hình khuôn mặt chuẩn của MediaPipe, chưa hiệu chỉnh theo dân số hay lứa tuổi.
- Ảnh demo được vẽ từ chính các giá trị tham chiếu nên chỉ kiểm tra đường xử lý.
- Huấn luyện lại: `screening_model.train_from_csv("du_lieu.csv")` (cột `MODEL_FEATURES` + `label`), chỉ với dữ liệu có đồng ý và đã ẩn danh.
  Mã huấn luyện tự chọn tham số điều chuẩn phù hợp với cả scikit-learn cũ (`C`) lẫn từ 1.10 (`alpha`), nên không phát sinh cảnh báo `FutureWarning`.
