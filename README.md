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

Mô hình nhận diện (`face_landmarker.task`, ~4 MB) được **tự tải về lần chạy đầu**. Nếu máy chủ không có internet,
tải tệp này từ trang MediaPipe Face Landmarker, đặt cạnh `app.py` và commit lên GitHub. Tệp hỏng sẽ bị bỏ qua và báo lỗi rõ.

## Đưa lên Streamlit Cloud
1. Đẩy toàn bộ thư mục lên GitHub (giữ `requirements.txt`, `packages.txt`, `.streamlit/config.toml`).
2. Trên Streamlit Cloud: **Create app** → chọn repo, nhánh, tệp `app.py`. Python 3.11 hoặc 3.12 đều dùng được.
3. Sau mỗi lần push: vào trang quản lý app → **Reboot app** để cài lại thư viện.
4. Lớp học: thêm secret/biến môi trường `KHTN9_DEMO_ONLY = "1"` để tắt tải ảnh và camera.

Lưu ý: không thêm `opencv-python(-headless)` vào `requirements.txt`; `mediapipe` đã kéo theo OpenCV và cần `libgl1` trong `packages.txt`.
Camera trình duyệt chỉ chạy trên HTTPS. Muốn xem trạng thái thật của bộ đo, mở **Chẩn đoán kỹ thuật** ở thanh bên.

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
