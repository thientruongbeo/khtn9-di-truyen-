"""app.py – Mô phỏng sàng lọc dấu hiệu hình thái khuôn mặt (KHTN 9 – Kết nối tri thức).
Chạy:  streamlit run app.py
"""
import os

import streamlit as st
from PIL import Image

from khtn9_knowledge import CONCEPTS, CONDITIONS, DISCLAIMER, KARYOTYPE, LIMITS, NEXT_STEPS
from screening_model import CONTROL, GROUPS, demo_features, screen, train
from vision_features import (FEATURE_INFO, MODEL_FEATURES, draw_overlay, extract_features,
                             prepare_image, render_demo)

st.set_page_config(page_title="Mô phỏng sàng lọc hình thái · KHTN 9", page_icon="🧬", layout="wide")

CSS = """<style>
:root{--bg:#F4F6F4;--card:#FFFFFF;--card2:#EBF0EC;--line:#D5DDD7;--ink:#1E2926;--muted:#52605B;
--primary:#3D6B5E;--sand:#8C7A6B;--slate:#5B7C8D;--amber:#B5835A;}
.stApp{background:var(--bg);color:var(--ink);}
h1,h2,h3,h4{color:var(--ink);letter-spacing:-.01em;}
section[data-testid="stSidebar"]{background:var(--card2);border-right:1px solid var(--line);}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:1rem 1.25rem;margin-bottom:.9rem;}
.card.soft{background:var(--card2);}
.card h4{margin:.1rem 0 .4rem 0;}
.note{background:#F6EEE5;border:1px solid #E3D2BF;border-left:4px solid var(--amber);border-radius:10px;
padding:.7rem 1rem;color:#5A4630;font-size:.92rem;margin-bottom:1rem;}
.muted{color:var(--muted);font-size:.92rem;}
.tag{display:inline-block;background:var(--card2);border:1px solid var(--line);color:var(--primary);
border-radius:999px;padding:.1rem .7rem;font-size:.82rem;margin-right:.35rem;}
.bar-row{margin:.6rem 0;}
.bar-top{display:flex;justify-content:space-between;gap:1rem;font-size:.92rem;margin-bottom:.2rem;}
.bar{background:var(--card2);border-radius:8px;height:10px;overflow:hidden;}
.bar>span{display:block;height:100%;border-radius:8px;background:var(--primary);}
.bar.ref>span{background:var(--slate);}
.sw{display:inline-block;width:40px;height:40px;border-radius:10px;border:1px solid var(--line);vertical-align:middle;margin-right:.5rem;}
.swrow{display:inline-block;margin-right:1.2rem;font-size:.9rem;color:var(--muted);}
.card ul{margin:.3rem 0 0 1.1rem;padding:0;}
.card li{margin:.25rem 0;}
.stTabs [aria-selected="true"]{color:var(--primary);}
.stButton>button{border-radius:10px;}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)


# Trên máy chủ công khai, đặt biến môi trường KHTN9_DEMO_ONLY=1 để tắt tải ảnh/camera (chỉ dùng ảnh demo).
DEMO_ONLY = os.getenv("KHTN9_DEMO_ONLY", "0") == "1"


@st.cache_resource
def load_model():
    return train()


def bars(probs):
    rows = ""
    for gid, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        cls = "bar ref" if gid == "control" else "bar"
        rows += (f'<div class="bar-row"><div class="bar-top"><span>{GROUPS[gid]}</span><b>{p * 100:.0f}%</b></div>'
                 f'<div class="{cls}"><span style="width:{p * 100:.1f}%"></span></div></div>')
    return f'<div class="card">{rows}</div>'


def swatch(label, v):
    g = int(max(0, min(1, v)) * 255)
    return f'<span class="swrow"><span class="sw" style="background:rgb({g},{g},{g})"></span>{label} {v:.2f}</span>'


def analyze(img, lm=None):
    feats, lm, method, notes = extract_features(img, lm)
    if feats is None:
        st.markdown(f'<div class="note">{notes[0]}</div>', unsafe_allow_html=True)
        return
    res = screen(load_model(), feats)
    top, lvl = res["top"], res["level"]

    left, right = st.columns([1, 1.15])
    left.image(draw_overlay(img, lm), caption=f"Điểm mốc và trục mặt – phương pháp: {method}")
    right.markdown(
        f'<div class="card"><span class="tag">Nhóm tham chiếu gần nhất</span><h4>{GROUPS[top]}</h4>'
        f'<span class="muted">Mức tương đồng: <b>{lvl}</b> ({res["probs"][top] * 100:.0f}%). '
        f'Đây là độ giống với mẫu mô phỏng, không phải xác suất mắc bệnh.</span></div>', unsafe_allow_html=True)
    right.markdown(bars(res["probs"]), unsafe_allow_html=True)

    for msg in notes + res["warnings"]:
        st.markdown(f'<div class="note">{msg}</div>', unsafe_allow_html=True)

    items = ""
    for c in res["contributions"]:
        arrow = "↑" if c["z"] > 0 else "↓"
        stance = "ủng hộ" if c["contrib"] > 0 else "đi ngược với"
        items += (f'<li><b>{FEATURE_INFO[c["feature"]]}</b>: {c["value"]:.3f} (đối chứng {c["control"]:.3f}; '
                  f'{arrow} {abs(c["z"]):.1f} độ lệch chuẩn) – {stance} nhóm này</li>')
    st.markdown(f'<div class="card"><h4>Đặc trưng đóng góp nhiều nhất</h4><ul>{items}</ul></div>', unsafe_allow_html=True)

    st.markdown('<div class="card"><h4>Sắc độ minh họa</h4>'
                + swatch("Da", feats["skin_bright"]) + swatch("Tóc", feats["hair_bright"])
                + swatch("Mống mắt", feats["eye_bright"])
                + '<div class="muted" style="margin-top:.5rem">Độ sáng thay đổi theo ánh sáng và màu da, '
                  'nên mô hình chỉ dùng độ tương phản giữa các vùng.</div></div>', unsafe_allow_html=True)

    with st.expander("Bảng đặc trưng đo được"):
        st.dataframe([{"Đặc trưng": FEATURE_INFO[k], "Giá trị đo": round(feats[k], 3),
                       "Mẫu đối chứng": CONTROL[k]} for k in MODEL_FEATURES], hide_index=True)

    st.markdown(f'<div class="card soft"><h4>Bước tiếp theo</h4>{NEXT_STEPS[lvl]}'
                f'<div class="muted" style="margin-top:.5rem">{KARYOTYPE}</div></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- giao diện
st.title("Mô phỏng sàng lọc dấu hiệu hình thái khuôn mặt")
st.markdown('<p class="muted">KHTN 9 – Kết nối tri thức · Bài 46: Đột biến nhiễm sắc thể · '
            'Bài 47: Di truyền học với con người</p>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Lưu ý")
    st.markdown(f'<div class="note">{DISCLAIMER}</div>', unsafe_allow_html=True)
    st.caption("Ảnh chỉ được xử lý tạm trong bộ nhớ của máy chủ chạy ứng dụng (khi chạy cục bộ là máy của bạn) và không được lưu lại.")

tab1, tab2, tab3 = st.tabs(["Sàng lọc mô phỏng", "Tra cứu KHTN 9", "Giới hạn và lưu ý"])

with tab1:
    sources = ["Demo (ảnh tổng hợp)"] + ([] if DEMO_ONLY else ["Tải ảnh lên", "Chụp bằng camera"])
    src = st.radio("Nguồn ảnh", sources, horizontal=True)
    img = lm = None
    if src.startswith("Demo"):
        c1, c2, c3 = st.columns(3)
        gid = c1.selectbox("Mẫu tham chiếu", list(GROUPS), format_func=GROUPS.get)
        inten = c2.slider("Mức biểu hiện", 0.0, 1.0, 1.0, 0.05)
        seed = c3.number_input("Hạt giống ngẫu nhiên", 0, 9999, 1)
        img, lm = render_demo(demo_features(gid, inten, int(seed)))
        st.caption("Ảnh demo được vẽ từ chính các giá trị tham chiếu, nên chế độ này chỉ kiểm tra "
                   "đường xử lý, không đo độ chính xác của mô hình.")
    elif st.checkbox("Tôi xác nhận ảnh là của mình (hoặc đã được người trong ảnh/người giám hộ đồng ý) "
                     "và hiểu đây chỉ là mô phỏng học tập."):
        if src == "Tải ảnh lên":
            up = st.file_uploader("Ảnh chính diện, đủ sáng, thấy rõ cả khuôn mặt", type=["png", "jpg", "jpeg", "webp"])
            img = prepare_image(Image.open(up)) if up else None
        else:
            cam = st.camera_input("Chụp ảnh chính diện")
            img = prepare_image(Image.open(cam)) if cam else None

    if img is None:
        st.info("Chọn một ảnh hoặc dùng chế độ Demo để bắt đầu.")
    else:
        analyze(img, lm)

with tab2:
    st.subheader("Kiến thức nền")
    for c in CONCEPTS:
        with st.expander(f'{c["ten"]} ({c["bai"]})'):
            st.write(c["nd"])
            st.caption("Ví dụ: " + c["vd"])
    st.subheader("Tra cứu nhanh")
    gid = st.selectbox("Chọn hội chứng, bệnh hoặc tật", list(CONDITIONS), format_func=lambda k: CONDITIONS[k]["ten"])
    c = CONDITIONS[gid]
    lis = lambda xs: "".join(f"<li>{x}</li>" for x in xs)
    st.markdown(
        f'<div class="card"><span class="tag">{c["loai"]}</span><span class="tag">{c["bai"]}</span>'
        f'<h4 style="margin-top:.6rem">{c["ten"]}</h4><p><b>Nguyên nhân di truyền:</b> {c["nguyen_nhan"]}</p>'
        f'<b>Biểu hiện hình thái và cơ thể</b><ul>{lis(c["bieu_hien"])}</ul></div>'
        f'<div class="card soft"><b>Công cụ này đo được</b><ul>{lis(c["do_duoc"])}</ul>'
        f'<p class="muted" style="margin-top:.5rem">{c["han_che"]}</p></div>', unsafe_allow_html=True)

with tab3:
    st.markdown(f'<div class="note">{DISCLAIMER}</div>', unsafe_allow_html=True)
    st.markdown('<div class="card"><h4>Giới hạn của mô phỏng</h4><ul>'
                + "".join(f"<li>{x}</li>" for x in LIMITS) + "</ul></div>", unsafe_allow_html=True)
