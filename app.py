"""app.py – Mô phỏng sàng lọc dấu hiệu hình thái khuôn mặt (KHTN 9 – Kết nối tri thức).
Chạy:  streamlit run app.py
"""
import os

import streamlit as st
from PIL import Image

from khtn9_knowledge import CONCEPTS, CONDITIONS, DISCLAIMER, KARYOTYPE, LIMITS, NEXT_STEPS
from screening_model import CONTROL, GROUPS, MARGIN_MIN, demo_features, normal_baseline, screen, train
from vision_features import (FEATURE_INFO, MODEL_FEATURES, backend_status, draw_overlay, explain_error,
                             extract_features, prepare_image, render_demo, run_self_check)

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
.bar{background:var(--card2);border-radius:8px;height:10px;overflow:hidden;position:relative;}
.bar>i.tick{position:absolute;top:0;bottom:0;width:2px;background:var(--sand);}
.bar>span{display:block;height:100%;border-radius:8px;background:var(--primary);}
.bar.ref>span{background:var(--slate);}
.sw{display:inline-block;width:40px;height:40px;border-radius:10px;border:1px solid var(--line);vertical-align:middle;margin-right:.5rem;}
.swrow{display:inline-block;margin-right:1.2rem;font-size:.9rem;color:var(--muted);}
.card ul{margin:.3rem 0 0 1.1rem;padding:0;}
.card li{margin:.25rem 0;}
.tag.ok{background:#E3EEE8;color:#2F5649;}
.tag.mid{background:#F3EADD;color:#7A5A38;border-color:#E3D2BF;}
.tag.low{background:#F1DFCC;color:#7A4A1F;border-color:#D9BC98;}
.card ul.tight li{margin:.15rem 0;font-size:.9rem;}
.stTabs [aria-selected="true"]{color:var(--primary);}
.stButton>button{border-radius:10px;}
</style>"""
st.markdown(CSS, unsafe_allow_html=True)

# Trên máy chủ công khai, đặt biến môi trường KHTN9_DEMO_ONLY=1 để tắt tải ảnh/camera (chỉ dùng ảnh demo).
DEMO_ONLY = os.getenv("KHTN9_DEMO_ONLY", "0") == "1"
REL_CLASS = {"tốt": "ok", "trung bình": "mid", "thấp": "low"}


@st.cache_resource
def load_model():
    return train()


@st.cache_resource
def load_baseline():
    """Mức nền của khuôn mặt bình thường mô phỏng (ảnh thật / Demo); tính một lần cho mỗi lần chạy máy chủ."""
    m = load_model()
    return {False: normal_baseline(m), True: normal_baseline(m, demo=True)}


def bars(probs, base=None):
    """Thanh % tương đồng. Vạch nâu trên mỗi nhóm khác = mức nền (90% khuôn mặt bình thường mô phỏng thấp hơn vạch)."""
    rows = ""
    for gid, p in sorted(probs.items(), key=lambda kv: -kv[1]):
        cls = "bar ref" if gid == "control" else "bar"
        tick = (f'<i class="tick" style="left:{base["other_p90"][gid] * 100:.1f}%"></i>'
                if base and gid in base["other_p90"] else "")
        rows += (f'<div class="bar-row"><div class="bar-top"><span>{GROUPS[gid]}</span><b>{p * 100:.0f}%</b></div>'
                 f'<div class="{cls}"><span style="width:{p * 100:.1f}%"></span>{tick}</div></div>')
    return f'<div class="card">{rows}</div>'


def explain_scores(base, rel, demo):
    """Giải thích cách đọc các con số %: là điểm tương đồng mô phỏng, không phải xác suất hay chẩn đoán."""
    names = "; ".join(f"{GROUPS[g].split(' (')[0]} ≤ {v * 100:.0f}%" for g, v in sorted(base["other_p90"].items(), key=lambda kv: -kv[1]))
    caution = ("" if rel == "tốt" else " Ảnh lần này chưa lý tưởng nên các con số càng dễ lệch.")
    return (
        '<div class="card soft"><h4>Cách đọc các con số %</h4><ul class="tight">'
        "<li>Mỗi % là <b>điểm tương đồng</b> giữa các chỉ số hình thái đo được và từng mẫu tham chiếu trong "
        "<b>không gian đặc trưng mô phỏng</b> của ứng dụng; các nhóm cộng lại thành 100%. "
        "Đó <b>không phải xác suất mắc bệnh</b> và không phải chẩn đoán.</li>"
        f"<li><b>Mức nền:</b> khuôn mặt bình thường trong mô phỏng vẫn có % ở các nhóm khác. Với 90% khuôn mặt bình thường, "
        f"nhóm đối chứng thường từ {base['control_p10'] * 100:.0f}% trở lên và các nhóm khác chỉ tới: {names}. "
        "Vạch nâu trên thanh là mức nền đó" + ("." if not demo else " (cả Turner và bạch tạng đều được tính ở chế độ Demo).") + "</li>"
        f"<li>Ứng dụng chỉ ghi “hơi nghiêng về” khi một nhóm hơn nhóm đối chứng ít nhất {MARGIN_MIN * 100:.0f} điểm %.</li>"
        "<li>Góc chụp, khoảng cách, ánh sáng và đặc điểm cá nhân hay dân tộc (khe mắt xếch nhẹ, sống mũi thấp, mặt rộng, "
        "mắt cách xa...) đều làm các tỷ lệ lệch mà không liên quan đến di truyền bệnh. Mô hình đã nới độ phân tán cho các "
        "biến thiên này nhưng không loại bỏ hết được." + caution + "</li></ul></div>")


def swatch(label, v):
    g = int(max(0, min(1, v)) * 255)
    return f'<span class="swrow"><span class="sw" style="background:rgb({g},{g},{g})"></span>{label} {v:.2f}</span>'


def feature_card(title, items, leaning=False, note=""):
    li = ""
    for c in items:
        arrow = "↑" if c["z"] > 0 else "↓"
        tail = (" – ủng hộ nhóm này" if c["contrib"] > 0 else " – đi ngược với nhóm này") if leaning else ""
        li += (f'<li><b>{FEATURE_INFO[c["feature"]]}</b>: {c["value"]:.3f} (đối chứng {c["control"]:.3f}; '
               f'{arrow} {abs(c["z"]):.1f} độ lệch chuẩn){tail}</li>')
    note_html = f'<div class="muted" style="margin-top:.5rem">{note}</div>' if note else ""
    st.markdown(f'<div class="card"><h4>{title}</h4><ul>{li}</ul>{note_html}</div>', unsafe_allow_html=True)


def show_failure(r):
    err, stage = r.get("error"), r.get("stage")
    st.markdown(f'<span class="tag low">Phương pháp: {r["method"]}</span>', unsafe_allow_html=True)
    if stage:  # bộ đo MediaPipe không chạy được (thiếu thư viện hệ thống, không có mô hình, ...)
        st.error("Không chạy được bộ đo điểm mốc MediaPipe, nên ứng dụng KHÔNG đưa ra kết quả "
                 "(ứng dụng không dùng khuôn mẫu ước lượng thay thế vì sẽ cho kết quả sai). "
                 f"Giai đoạn bị lỗi: {stage}.")
        st.code(err)
        hint = explain_error(err) or ("Mở mục Chẩn đoán kỹ thuật ở thanh bên và bấm “Chạy kiểm tra bộ đo” "
                                      "để xem từng bước bị lỗi ở đâu.")
        st.markdown(f'<div class="note">{hint}</div>', unsafe_allow_html=True)
    elif err:  # có khuôn mặt nhưng điểm mốc không dùng được để tính tỷ lệ
        st.warning(f"{err} Hãy chụp lại ảnh chính diện, thấy rõ cả khuôn mặt.")
    else:
        st.markdown('<div class="note">Không tìm thấy khuôn mặt người thật trong ảnh. Hãy dùng ảnh chính diện, đủ sáng, '
                    'thấy rõ cả khuôn mặt. Ảnh hoạt hình/nhân vật 3D không phù hợp.</div>', unsafe_allow_html=True)


def analyze(img, lm=None):
    with st.spinner("Đang đo điểm mốc khuôn mặt (lần đầu có thể mất vài chục giây để tải mô hình)..."):
        r = extract_features(img, lm)
    if not r["ok"]:
        show_failure(r)
        return
    demo, rel = r["demo"], r["reliability"]
    res = screen(load_model(), r["features"], demo=demo, reliability=rel)
    stt, best, p = res["status"], res["best"], res["probs"]
    base = load_baseline()[demo]

    left, right = st.columns([1, 1.15])
    left.image(draw_overlay(img, r["lm"]), caption="Điểm mốc và trục mặt")
    issues = "".join(f"<li>{m}</li>" for _, m in r["issues"])
    right.markdown(
        f'<div class="card"><span class="tag">Phương pháp: {r["method"]}</span>'
        f'<span class="tag {REL_CLASS[rel]}">Độ tin cậy phép đo: {rel}</span>'
        + (f'<ul class="tight" style="margin-top:.6rem">{issues}</ul>' if issues else "") + "</div>", unsafe_allow_html=True)

    if stt == "unreliable":
        title = "Chưa đủ điều kiện để so sánh"
        body = ("Ảnh hoặc phép đo chưa đủ tin cậy nên ứng dụng không xếp hạng nhóm nào."
                + (f" Có {res['n_extreme']} chỉ số lệch quá xa mẫu đối chứng (thường do đo sai)." if res["n_extreme"] >= 3 else ""))
    elif stt == "control":
        title, body = "Không có nhóm tham chiếu nào nổi trội", f"Nhóm đối chứng có mức tương đồng cao nhất ({p['control'] * 100:.0f}%)."
    elif stt == "unclear":
        title = "Chưa đủ cơ sở để nghiêng về nhóm nào"
        body = (f"Gần nhất là {GROUPS[best]} ({p[best] * 100:.0f}%) so với đối chứng ({p['control'] * 100:.0f}%), "
                "nhưng chênh lệch chưa đủ rõ.")
    else:
        title = f"Hơi nghiêng về: {GROUPS[best]}"
        body = (f"Mức tương đồng: <b>{res['level']}</b> ({p[best] * 100:.0f}% so với đối chứng {p['control'] * 100:.0f}%). "
                f"Mức nền của nhóm này ở người bình thường mô phỏng là ≤ {base['other_p90'][best] * 100:.0f}%. "
                "Đây là độ giống với mẫu mô phỏng, không phải xác suất mắc bệnh.")
    right.markdown(f'<div class="card"><h4>{title}</h4><span class="muted">{body}</span></div>', unsafe_allow_html=True)
    if stt != "unreliable":
        right.markdown(bars(p, base), unsafe_allow_html=True)
        right.markdown(explain_scores(base, rel, demo), unsafe_allow_html=True)
    if res["skipped"]:
        names = "; ".join(f"{GROUPS[g]} ({why})" for g, why in res["skipped"].items())
        right.markdown(f'<div class="muted">Không chấm điểm từ ảnh thật: {names}</div>', unsafe_allow_html=True)

    for msg in r["notes"] + res["warnings"]:
        st.markdown(f'<div class="note">{msg}</div>', unsafe_allow_html=True)

    if stt == "leaning":
        feature_card("Đặc trưng đóng góp nhiều nhất", res["contributions"], leaning=True,
                     note="Các chỉ số này cùng góp vào điểm tương đồng; chúng cũng có thể lệch vì góc chụp hoặc đặc điểm cá nhân, "
                          "nên hãy chụp lại vài lần ở tư thế thẳng trước khi nhận xét.")
    else:
        dev = [d for d in res["deviations"] if abs(d["z"]) >= 1.5]
        if dev:
            feature_card("Chỉ số lệch nhiều nhất so với mẫu đối chứng", dev,
                         note="Lệch ở một hai chỉ số là bình thường: có thể do góc chụp, khoảng cách hoặc đặc điểm cá nhân, "
                              "không có nghĩa là nghiêng về nhóm nào.")

    f = r["features"]
    st.markdown('<div class="card"><h4>Sắc độ minh họa</h4>'
                + swatch("Da", f["skin_bright"]) + swatch("Vùng trên trán", f["hair_bright"]) + swatch("Mống mắt", f["eye_bright"])
                + '<div class="muted" style="margin-top:.5rem">Độ sáng thay đổi theo ánh sáng, màu da, tóc/mũ; '
                  + ("ở chế độ Demo các giá trị này được dùng để chấm điểm bạch tạng." if demo else
                     "với ảnh thật chúng chỉ để minh họa và không dùng để chấm điểm.") + '</div></div>', unsafe_allow_html=True)

    with st.expander("Bảng đặc trưng đo được"):
        st.dataframe([{"Đặc trưng": FEATURE_INFO[k], "Giá trị đo": round(f[k], 3),
                       "Mẫu đối chứng": CONTROL[k]} for k in MODEL_FEATURES], hide_index=True)

    st.markdown(f'<div class="card soft"><h4>Bước tiếp theo</h4>{NEXT_STEPS[stt]}'
                f'<div class="muted" style="margin-top:.5rem">{KARYOTYPE}</div></div>', unsafe_allow_html=True)


# --------------------------------------------------------------------------- giao diện
st.title("Mô phỏng sàng lọc dấu hiệu hình thái khuôn mặt")
st.markdown('<p class="muted">KHTN 9 – Kết nối tri thức · Bài 46: Đột biến nhiễm sắc thể · '
            'Bài 47: Di truyền học với con người</p>', unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Lưu ý")
    st.markdown(f'<div class="note">{DISCLAIMER}</div>', unsafe_allow_html=True)
    st.caption("Ảnh chỉ được xử lý tạm trong bộ nhớ của máy chủ chạy ứng dụng "
               "(khi chạy cục bộ là máy của bạn) và không được lưu lại.")
    diag_slot = st.container()  # điền ở cuối script để phản ánh cả lỗi xảy ra ở lần phân tích hiện tại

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
        st.caption("Ảnh demo được vẽ từ chính các giá trị tham chiếu, nên chế độ này chỉ kiểm tra đường xử lý, "
                   "không đo độ chính xác của mô hình. Ở chế độ này cả Turner và bạch tạng đều được chấm điểm.")
        if gid == "turner":
            st.caption("Với Turner, dấu hiệu chính không nằm trên khuôn mặt nên kết quả thường là “không nổi trội”. "
                       "Đó là chủ ý: ảnh mặt không đủ để nhận ra hội chứng này.")
    elif st.checkbox("Tôi xác nhận ảnh là của mình (hoặc đã được người trong ảnh/người giám hộ đồng ý) "
                     "và hiểu đây chỉ là mô phỏng học tập."):
        st.caption("Gợi ý chụp: nhìn thẳng, mặt ngang tầm mắt ống kính, ánh sáng đều hai bên, cả đầu nằm trong khung, "
                   "tóc không che trán, không kính/khẩu trang/mũ, miệng ngậm tự nhiên.")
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

# --------------------------------------------------------------------------- chẩn đoán kỹ thuật (thanh bên)
# Vẽ sau cùng để trạng thái phản ánh cả lỗi vừa xảy ra khi nhận diện ảnh ở phía trên.
def render_diagnostics():
    if st.button("Chạy kiểm tra bộ đo",
                 help="Thử lần lượt: thư viện hệ thống, nạp MediaPipe, tải mô hình, khởi tạo bộ nhận diện."):
        with st.spinner("Đang kiểm tra (lần đầu có thể mất vài chục giây để tải mô hình)..."):
            st.session_state["self_check"] = run_self_check()
    for step, ok, detail in st.session_state.get("self_check", []):
        (st.success if ok else st.error)(f"{step}: {detail}")
    st.json(backend_status())


with diag_slot:
    with st.expander("Chẩn đoán kỹ thuật"):
        render_diagnostics()
