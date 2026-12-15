"""khtn9_knowledge.py – Kiến thức tóm lược theo tinh thần KHTN 9 (Kết nối tri thức):
Bài 46 – Đột biến nhiễm sắc thể; Bài 47 – Di truyền học với con người.
Nội dung mang tính tóm lược để học tập; hãy đối chiếu với SGK và hướng dẫn của giáo viên.
"""

DISCLAIMER = ("Đây là công cụ mô phỏng phục vụ học tập (KHTN 9), không thay thế chẩn đoán y khoa. "
              "Kết quả chỉ là mức độ tương đồng với các mẫu tham chiếu do chương trình tự định nghĩa. "
              "Bất thường nhiễm sắc thể chỉ được xác định bằng xét nghiệm tại cơ sở y tế chuyên khoa.")

CONCEPTS = [
    dict(ten="Bệnh di truyền", bai="Bài 47",
         nd="Là các rối loạn về chức năng của cơ quan trong cơ thể do đột biến (gene hoặc nhiễm sắc thể) gây ra.",
         vd="Bệnh bạch tạng do gene lặn trên NST thường: sắc tố da, mắt, tóc nhạt màu."),
    dict(ten="Tật di truyền", bai="Bài 47",
         nd="Là các bất thường về hình thái cơ thể do đột biến gây ra.",
         vd="Tật hở khe môi, hàm: ảnh hưởng đến ăn uống và phát âm."),
    dict(ten="Đột biến cấu trúc NST", bai="Bài 46",
         nd="Là những biến đổi trong cấu trúc của NST, gồm: mất đoạn, lặp đoạn, đảo đoạn, chuyển đoạn.",
         vd="Hội chứng Cri-du-chat do mất đoạn trên cánh ngắn NST số 5."),
    dict(ten="Đột biến số lượng NST", bai="Bài 46",
         nd="Là những biến đổi về số lượng NST: lệch bội (thêm hoặc mất một vài NST ở một cặp) "
            "và đa bội (số NST tăng theo bội số của bộ đơn bội, lớn hơn 2n).",
         vd="Hội chứng Down (2n + 1 ở cặp 21); hội chứng Turner (2n − 1, chỉ có một NST giới tính X)."),
]

CONDITIONS = {
    "down": dict(
        ten="Hội chứng Down", loai="Hội chứng do đột biến số lượng NST (lệch bội)", bai="Bài 46",
        nguyen_nhan="Có 3 NST số 21 thay vì 2 (tổng 47 NST). Một số ít trường hợp do chuyển đoạn liên quan NST 21.",
        bieu_hien=["Cổ ngắn, gáy rộng và dẹt", "Khe mắt xếch, nét mặt đặc trưng", "Lưỡi dày, thường thè ra",
                   "Ngón tay ngắn", "Chậm phát triển trí tuệ"],
        do_duoc=["Độ xếch khe mắt", "Rộng miệng, độ hé miệng", "Tỷ lệ rộng/cao khuôn mặt"],
        han_che="Cổ ngắn, ngón tay ngắn và phát triển trí tuệ không thể đo bằng ảnh khuôn mặt."),
    "turner": dict(
        ten="Hội chứng Turner", loai="Hội chứng do đột biến số lượng NST (lệch bội)", bai="Bài 46",
        nguyen_nhan="Chỉ có 1 NST giới tính X (XO, tổng 45 NST); kiểu hình nữ.",
        bieu_hien=["Cổ ngắn", "Tuyến vú và cơ quan sinh dục kém phát triển", "Thường vô sinh",
                   "Vóc dáng thấp"],
        do_duoc=["Tầng mặt dưới (hàm nhỏ) – chỉ là dấu hiệu rất yếu"],
        han_che="Dấu hiệu chính nằm ở cổ, vóc dáng và phát triển giới tính, không nằm ở khuôn mặt. "
                "Ảnh mặt gần như không đủ thông tin nên mô hình rất kém tin cậy với nhóm này."),
    "cdc": dict(
        ten="Hội chứng Cri-du-chat (tiếng mèo kêu)", loai="Hội chứng do đột biến cấu trúc NST (mất đoạn)",
        bai="Bài 46",
        nguyen_nhan="Mất một đoạn trên cánh ngắn của NST số 5.",
        bieu_hien=["Tiếng khóc yếu, giống tiếng mèo kêu ở trẻ sơ sinh", "Đầu nhỏ, mặt tròn",
                   "Hai mắt cách xa nhau, hàm nhỏ", "Chậm phát triển trí tuệ và vận động"],
        do_duoc=["Khoảng cách hai mắt", "Tỷ lệ mặt tròn", "Tầng mặt dưới"],
        han_che="Tiếng khóc đặc trưng không thể nhận biết bằng ảnh."),
    "cleft": dict(
        ten="Tật hở khe môi, hàm", loai="Tật di truyền (bất thường hình thái)", bai="Bài 47",
        nguyen_nhan="Môi trên và/hoặc vòm miệng không khép kín khi thai hình thành; liên quan đến đột biến "
                    "và có thể chịu ảnh hưởng của môi trường.",
        bieu_hien=["Khe hở ở môi và/hoặc hàm", "Khó bú, khó ăn", "Phát âm không rõ"],
        do_duoc=["Độ lệch cân xứng quanh trục mặt", "Độ lệch hai khóe miệng"],
        han_che="Vòm miệng không nhìn thấy trong ảnh; khe môi đã phẫu thuật có thể không còn dấu hiệu rõ."),
    "albino": dict(
        ten="Bệnh bạch tạng", loai="Bệnh di truyền do gene lặn trên NST thường", bai="Bài 47",
        nguyen_nhan="Gene lặn (a) trên NST thường; người có kiểu gene aa mới biểu hiện bệnh. "
                    "Bố mẹ bình thường Aa × Aa có xác suất 1/4 sinh con bị bệnh.",
        bieu_hien=["Da, tóc, mắt nhạt màu do thiếu sắc tố", "Nhạy cảm với ánh sáng", "Thị lực kém"],
        do_duoc=["Độ sáng tóc và mống mắt so với da (độ tương phản)"],
        han_che="Màu da và ánh sáng ảnh rất khác nhau giữa mọi người, nên mô hình dùng độ tương phản "
                "tóc–da, mắt–da thay vì độ sáng tuyệt đối. Tóc bạc, tóc nhuộm, mũ hoặc ảnh quá sáng đều gây nhầm."),
}

KARYOTYPE = ("Karyotype (nhiễm sắc thể đồ) là ảnh sắp xếp các NST của một tế bào theo cặp và theo kích thước, "
             "giúp phát hiện thừa/thiếu NST (như Down, Turner) hoặc mất/chuyển đoạn lớn (như Cri-du-chat).")

NEXT_STEPS = {
    "control": "Không có nhóm tham chiếu nào nổi trội. Điều này không khẳng định ai đó “bình thường” hay “có bệnh”.",
    "unclear": "Có vài chỉ số hơi lệch nhưng chưa đủ cơ sở để nghiêng về nhóm nào. Hãy chụp lại ảnh chính diện, đủ sáng; "
               "nếu có băn khoăn thật về sức khỏe hay phát triển của trẻ, hãy hỏi bác sĩ nhi khoa.",
    "unreliable": "Ảnh chưa đủ điều kiện nên ứng dụng không so sánh với nhóm nào. Hãy chụp lại theo gợi ý ở trên.",
    "leaning": "Một số chỉ số cùng nghiêng về một nhóm tham chiếu. Đây vẫn chỉ là mô phỏng học tập, có thể sai. "
               "Nếu có lo ngại thật, hãy gặp bác sĩ để được tư vấn di truyền và chỉ định xét nghiệm karyotype; không tự kết luận qua ảnh.",
}

LIMITS = [
    "Mô hình huấn luyện trên dữ liệu tổng hợp từ mô tả trong bài học, không phải ảnh bệnh nhân thật, nên chưa có độ chính xác lâm sàng.",
    "Tư thế, ánh sáng, biểu cảm, tuổi, giới và nguồn gốc dân tộc đều làm thay đổi tỷ lệ khuôn mặt; mỗi người mắc hội chứng cũng biểu hiện khác nhau.",
    "Nhiều dấu hiệu (cổ ngắn, vóc dáng, trí tuệ, tiếng khóc) nằm ngoài khuôn mặt nên không đo được ở đây.",
    "Với ảnh thật, hội chứng Turner và bệnh bạch tạng không được chấm điểm (dấu hiệu không nằm trên mặt hoặc phụ thuộc ánh sáng, màu da); hai nhóm này chỉ có ở chế độ Demo và tab Tra cứu.",
    "Các giá trị đối chứng lấy từ mô hình khuôn mặt chuẩn của MediaPipe, không phải trung bình của một dân tộc hay lứa tuổi nào. Mô hình đã nới độ phân tán cho khác biệt giữa người với người và điều kiện chụp, nhưng người bình thường vẫn có thể bị “hơi nghiêng về” một nhóm (trong mô phỏng khoảng 1–3%, có thể gần 9% khi biến thiên rất lớn).",
    "Một số đặc điểm bình thường ở nhiều dân tộc (như khe mắt xếch nhẹ, sống mũi thấp, mặt rộng) trùng với dấu hiệu tham chiếu của vài nhóm, nên kết quả dễ lệch hơn với những khuôn mặt này. Đây là hạn chế đã biết của mọi công cụ nhận dạng hình thái bằng ảnh.",
    "Các % chỉ là điểm tương đồng trong không gian đặc trưng mô phỏng, cộng lại bằng 100%, không phải xác suất mắc bệnh. Người mắc các hội chứng này rất hiếm, nên ngay cả khi ứng dụng “hơi nghiêng về” một nhóm, khả năng đó chỉ là sai lệch của phép đo hoặc đặc điểm bình thường vẫn rất cao.",
    "Chỉ dùng ảnh của chính bạn hoặc ảnh người khác đã đồng ý; ảnh của trẻ em cần có sự đồng ý của người giám hộ. Ứng dụng không lưu ảnh.",
    "Không dùng kết quả để đánh giá, dán nhãn hay phân biệt đối xử với bất kỳ ai.",
]
