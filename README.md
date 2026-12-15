# Mô phỏng sàng lọc dấu hiệu hình thái khuôn mặt – KHTN 9

> **Lưu ý quan trọng:** Đây là công cụ mô phỏng trực quan phục vụ học tập môn **Khoa học tự nhiên 9** (chủ đề *Đột biến nhiễm sắc thể* và *Di truyền học với con người*). Ứng dụng **không phải** công cụ chẩn đoán y khoa; mọi chỉ số chỉ phản ánh mức độ tương đồng toán học với các mẫu tham chiếu giả lập và hoàn toàn không thay thế cho xét nghiệm hay tư vấn chuyên môn.

---

## 1. Mục tiêu và bối cảnh sử dụng

Trong chương trình KHTN 9, học sinh tìm hiểu về các dạng đột biến cấu trúc, đột biến số lượng nhiễm sắc thể cũng như một số bệnh, tật di truyền ở người (như hội chứng Down, hội chứng Turner, hội chứng Cri-du-chat, tật hở khe môi – hàm, bệnh bạch tạng). Tuy nhiên, kiến thức sách giáo khoa thường dừng ở mức mô tả lý thuyết hoặc hình ảnh tĩnh.

Dự án này được xây dựng nhằm:
- **Trực quan hóa kiến thức bài học:** Kết nối các khái niệm sinh học với các đặc điểm hình thái có thể quan sát hoặc đo lường trên khuôn mặt.
- **Minh họa quy trình phân tích dữ liệu cơ bản:** Giúp người học hình dung cách máy tính xác định điểm mốc khuôn mặt, chuẩn hóa tỷ lệ hình học và so sánh với nhóm đối chứng.
- **Phục vụ trình bày và tự học:** Hỗ trợ học sinh, giáo viên thao tác thử nghiệm ngay trên lớp hoặc tại nhà thông qua chế độ **Demo** mà không bắt buộc phải sử dụng ảnh người thật.

---

## 2. Các tính năng chính của ứng dụng

Giao diện ứng dụng được chia thành 3 khu vực rõ ràng:

1. **Sàng lọc mô phỏng:**
   - **Chế độ Demo (ảnh tổng hợp):** Tự động dựng khuôn mặt minh họa theo từng nhóm tham chiếu; cho phép điều chỉnh *mức độ biểu hiện* và *biến thể ngẫu nhiên* để quan sát sự thay đổi của các chỉ số.
   - **Chế độ ảnh thật (tải ảnh lên hoặc chụp bằng camera):** Xác định các điểm mốc trên khuôn mặt chính diện, kiểm tra điều kiện đầu vào (góc nghiêng, độ sáng, vùng mặt) và hiển thị mức độ tương đồng kèm giải thích các đặc trưng đóng góp nổi bật.
2. **Tra cứu KHTN 9:**
   - Hệ thống hóa các khái niệm nền tảng (bệnh di truyền, tật di truyền, đột biến cấu trúc NST, đột biến số lượng NST).
   - Bảng tra cứu nhanh từng hội chứng/bệnh/tật gồm: cơ chế di truyền, biểu hiện hình thái – cơ thể, phạm vi mà công cụ có thể đo lường và những giới hạn không thể quan sát qua ảnh.
3. **Giới hạn và lưu ý:**
   - Trình bày minh bạch các ràng buộc về dữ liệu, sai số của mô hình mô phỏng và nguyên tắc tôn trọng quyền riêng tư.

---

## 3. Nguyên lý hoạt động tóm tắt

1. **Nhận diện điểm mốc khuôn mặt:** Sử dụng thư viện thị giác máy tính (MediaPipe Face Landmarker) để xác định các vị trí đặc trưng trên khuôn mặt (trán, cằm, khóe mắt, khóe miệng, cánh mũi, gò má) và xoay chuẩn hóa theo trục dọc khuôn mặt.
2. **Kiểm tra điều kiện ảnh đầu vào:** Đánh giá độ thẳng của khuôn mặt, trạng thái mở mắt/miệng, độ sáng và vùng bao khung hình nhằm hạn chế sai lệch do góc chụp hoặc thiếu sáng.
3. **Tính toán tỷ lệ hình học:** Chuyển tọa độ các điểm mốc thành 8 tỷ lệ không phụ thuộc kích thước ảnh (khoảng cách hai mắt, độ xếch khe mắt, tỷ lệ rộng/cao khuôn mặt, độ cân xứng quanh trục giữa, tầng mặt dưới, độ rộng và độ hé miệng).
4. **So sánh với nhóm tham chiếu:** Mô hình phân loại tuyến tính (Logistic Regression) đối chiếu bộ tỷ lệ đo được với nhóm đối chứng và các nhóm tham chiếu đã định nghĩa sẵn, từ đó đưa ra mức độ tương đồng kèm danh sách các đặc trưng ảnh hưởng nhiều nhất.

*(Với ảnh người thật, ứng dụng tập trung vào các tỷ lệ hình học phù hợp và không chấm điểm những đặc điểm vốn phụ thuộc mạnh vào ánh sáng, màu da hoặc biểu hiện ngoài khuôn mặt).*

---

## 4. Hướng dẫn cài đặt và chạy trên máy cá nhân (Local)

### Yêu cầu hệ thống
- Python phiên bản **3.10 – 3.12**
- Kết nối Internet ở lần chạy đầu tiên (để tải tệp mô hình nhận diện khuôn mặt nếu chưa có sẵn trong thư mục dự án)

### Các bước thực hiện
1. **Tạo và kích hoạt môi trường ảo:**
   ```bash
   python -m venv .venv
   # Trên Windows:
   .venv\Scripts\activate
   # Trên macOS / Linux:
   source .venv/bin/activate
