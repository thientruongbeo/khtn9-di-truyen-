"""Tạo ảnh mẫu tổng hợp (hoạt hình) cho từng nhóm tham chiếu.

Dùng:  python make_samples.py [thư_mục]      (mặc định: ./samples)
Lưu ý: ảnh hoạt hình dùng để minh hoạ/in ấn; trong ứng dụng hãy dùng chế độ "Demo"
(chế độ này đã biết sẵn điểm mốc nên không cần bộ nhận diện khuôn mặt).
"""
import sys
from pathlib import Path

from screening_model import GROUPS, demo_features
from vision_features import render_demo

out = Path(sys.argv[1] if len(sys.argv) > 1 else "samples")
out.mkdir(parents=True, exist_ok=True)
for gid in GROUPS:
    img, _ = render_demo(demo_features(gid, intensity=1.0, seed=1))
    img.save(out / f"mau_{gid}.png")
print(f"Đã tạo {len(GROUPS)} ảnh mẫu trong: {out.resolve()}")
