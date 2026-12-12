"""vision_features.py – Trích xuất đặc trưng hình thái khuôn mặt.

Luồng: ảnh -> 15 điểm mốc -> xoay chuẩn hoá theo trục mặt -> tỷ lệ hình học + sắc độ.
Tìm điểm mốc theo thứ tự: MediaPipe -> OpenCV (khuôn mẫu ước lượng) -> báo lỗi.
Ảnh chỉ được xử lý trong bộ nhớ, không lưu xuống đĩa.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

GEOM = ["eye_ratio", "eye_slant", "mouth_ratio", "mouth_open",
        "lower_face", "face_aspect", "asym", "mouth_tilt"]
MODEL_FEATURES = GEOM + ["hair_contrast", "eye_contrast"]   # đưa vào mô hình
DISPLAY_ONLY = ["skin_bright", "hair_bright", "eye_bright"]  # chỉ để minh hoạ

FEATURE_INFO = {
    "eye_ratio": "Khoảng cách hai mắt / rộng mặt",
    "eye_slant": "Độ xếch khe mắt (độ; dương = đuôi mắt cao hơn)",
    "mouth_ratio": "Rộng miệng / rộng mặt",
    "mouth_open": "Độ hé miệng / cao mặt",
    "lower_face": "Tầng mặt dưới (mũi–cằm) / cao mặt",
    "face_aspect": "Rộng mặt / cao mặt",
    "asym": "Độ lệch cân xứng quanh trục mặt (0 = cân xứng)",
    "mouth_tilt": "Độ lệch hai khóe miệng / rộng miệng",
    "hair_contrast": "Độ sáng tóc − độ sáng da",
    "eye_contrast": "Độ sáng vùng mống mắt − độ sáng da",
    "skin_bright": "Độ sáng da",
    "hair_bright": "Độ sáng tóc",
    "eye_bright": "Độ sáng vùng mống mắt",
}

# Chỉ số điểm mốc MediaPipe FaceMesh/FaceLandmarker (tên theo phía trái/phải của ẢNH).
MP_IDX = dict(face_l=234, face_r=454, top=10, chin=152,
              eL_out=33, eL_in=133, eR_in=362, eR_out=263,
              mouth_l=61, mouth_r=291, lip_top=13, lip_bot=14,
              nose_base=2, cheek_l=50, cheek_r=280)

# Khuôn mẫu theo tỷ lệ khung mặt (x, y) khi chỉ có hộp khuôn mặt của OpenCV.
TEMPLATE = dict(face_l=(0.00, 0.55), face_r=(1.00, 0.55), top=(0.50, -0.12), chin=(0.50, 1.00),
                eL_out=(0.17, 0.37), eL_in=(0.40, 0.385), eR_in=(0.60, 0.385), eR_out=(0.83, 0.37),
                mouth_l=(0.33, 0.78), mouth_r=(0.67, 0.78), lip_top=(0.50, 0.76), lip_bot=(0.50, 0.80),
                nose_base=(0.50, 0.64), cheek_l=(0.22, 0.62), cheek_r=(0.78, 0.62))

TASK_FILE = Path(__file__).with_name("face_landmarker.task")  # tùy chọn: MediaPipe Tasks API


# --------------------------------------------------------------------------- phát hiện điểm mốc
def _detect_mediapipe(arr):
    import mediapipe as mp
    h, w = arr.shape[:2]
    if TASK_FILE.exists():  # Face Landmarker (Tasks API)
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(TASK_FILE)),
            num_faces=1,
            min_face_detection_confidence=0.25,  # Hạ ngưỡng nhận diện để bắt tốt hơn khi đeo kính/thiếu sáng
            min_face_presence_confidence=0.25,
        )
        with vision.FaceLandmarker.create_from_options(opts) as det:
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(arr)))
        pts = res.face_landmarks[0] if res.face_landmarks else None
    else:  # FaceMesh (API cũ, không cần tải mô hình)
        with mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            min_detection_confidence=0.25,  # Hạ từ 0.5 xuống 0.25 để không bị bỏ sót khuôn mặt
        ) as fm:
            res = fm.process(arr)
        pts = res.multi_face_landmarks[0].landmark if res.multi_face_landmarks else None
    return None if pts is None else {k: (pts[i].x * w, pts[i].y * h) for k, i in MP_IDX.items()}


def _detect_opencv(arr):
    import cv2
    gray = cv2.cvtColor(arr, cv2.COLOR_RGB2GRAY)
    gray = cv2.equalizeHist(gray)  # Cân bằng sáng tự động giúp nhận diện tốt hơn khi ngược sáng/lóa kính
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    # Giảm minNeighbors từ 5 xuống 3 và minSize xuống (60, 60) để dễ bắt khuôn mặt hơn
    faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(60, 60))
    if len(faces) == 0:
        return None
    x, y, w, h = max(faces, key=lambda f: f[2] * f[3])
    return {k: (x + fx * w, y + fy * h) for k, (fx, fy) in TEMPLATE.items()}


def detect_landmarks(img: Image.Image):
    arr = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    for name, fn in (("mediapipe", _detect_mediapipe), ("opencv-khuôn mẫu", _detect_opencv)):
        try:
            lm = fn(arr)
            if lm:
                return lm, name
        except Exception:  # thiếu gói / lỗi mô hình -> thử phương án kế tiếp
            continue
    return None, "không có"


# --------------------------------------------------------------------------- đặc trưng
def _normalize(lm):
    """Xoay để trục trán–cằm thẳng đứng, gốc tại điểm 'top'."""
    p = {k: np.array(v, float) for k, v in lm.items()}
    v = p["chin"] - p["top"]
    phi = math.pi / 2 - math.atan2(v[1], v[0])
    R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    return {k: R @ (a - p["top"]) for k, a in p.items()}


def geometry_features(lm):
    q = _normalize(lm)
    fw = abs(q["face_r"][0] - q["face_l"][0])
    fh = abs(q["chin"][1])
    cL = (q["eL_out"] + q["eL_in"]) / 2
    cR = (q["eR_out"] + q["eR_in"]) / 2
    slants = [math.degrees(math.atan2(q[i][1] - q[o][1], abs(q[i][0] - q[o][0])))
              for o, i in (("eL_out", "eL_in"), ("eR_out", "eR_in"))]
    mw = abs(q["mouth_r"][0] - q["mouth_l"][0]) + 1e-9
    pairs = [("face_l", "face_r"), ("eL_out", "eR_out"), ("eL_in", "eR_in"), ("mouth_l", "mouth_r")]
    asym = np.mean([abs(abs(q[a][0]) - abs(q[b][0])) / (abs(q[a][0]) + abs(q[b][0]) + 1e-9)
                    for a, b in pairs])
    f = dict(
        eye_ratio=abs(cR[0] - cL[0]) / fw,
        eye_slant=float(np.mean(slants)),
        mouth_ratio=mw / fw,
        mouth_open=abs(q["lip_bot"][1] - q["lip_top"][1]) / fh,
        lower_face=(q["chin"][1] - q["nose_base"][1]) / fh,
        face_aspect=fw / fh,
        asym=float(asym),
        mouth_tilt=abs(q["mouth_l"][1] - q["mouth_r"][1]) / mw,
    )
    return f, fw, fh


def _mean(vals, default):
    vals = [v for v in vals if v is not None]
    return float(np.mean(vals)) if vals else default


def color_features(img, lm, fw, fh):
    a = np.asarray(img.convert("RGB"), float)
    lum = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) / 255.0
    H, W = lum.shape
    notes = []

    def patch(cx, cy, hw, hh):
        x0, x1, y0, y1 = int(max(0, cx - hw)), int(min(W, cx + hw)), int(max(0, cy - hh)), int(min(H, cy + hh))
        return float(lum[y0:y1, x0:x1].mean()) if (x1 - x0 >= 2 and y1 - y0 >= 2) else None

    skin = _mean([patch(*lm[k], .05 * fw, .05 * fw) for k in ("cheek_l", "cheek_r")], 0.6)
    eye = _mean([patch((lm[o][0] + lm[i][0]) / 2, (lm[o][1] + lm[i][1]) / 2, .03 * fw, .03 * fw)
                 for o, i in (("eL_out", "eL_in"), ("eR_out", "eR_in"))], 0.2)
    hair = patch(lm["top"][0], lm["top"][1] - .06 * fh, .15 * fw, .04 * fh)
    if hair is None:
        hair = skin - 0.4
        notes.append("Vùng tóc nằm ngoài khung ảnh: dùng giá trị mặc định cho đặc trưng tóc.")
    return dict(skin_bright=skin, hair_bright=hair, eye_bright=eye,
                hair_contrast=hair - skin, eye_contrast=eye - skin), notes


def extract_features(img, lm=None):
    """Trả về (features, landmarks, phương pháp, ghi chú). features = None nếu không thấy mặt."""
    method = "điểm mốc cho sẵn (ảnh demo)"
    if lm is None:
        lm, method = detect_landmarks(img)
        if lm is None:
            return None, None, method, ["Không tìm thấy khuôn mặt. Hãy dùng ảnh chính diện, đủ sáng, không che mặt."]
    f, fw, fh = geometry_features(lm)
    col, notes = color_features(img, lm, fw, fh)
    if method.startswith("opencv"):
        notes.append("OpenCV chỉ cho hộp khuôn mặt nên các tỷ lệ hình học là ước lượng theo khuôn mẫu "
                     "(gần như không phân biệt được). Cài mediapipe để đo điểm mốc thật.")
    return {**f, **col}, lm, method, notes


def prepare_image(img, max_side=720):
    img = ImageOps.exif_transpose(img).convert("RGB")
    s = max_side / max(img.size)
    return img.resize((int(img.width * s), int(img.height * s))) if s < 1 else img


def draw_overlay(img, lm):
    out = img.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    r = max(3, out.width // 140)
    d.line([tuple(lm["top"]), tuple(lm["chin"])], fill="#8C7A6B", width=max(1, r // 2))
    for a, b in (("eL_out", "eL_in"), ("eR_in", "eR_out"), ("mouth_l", "mouth_r"), ("face_l", "face_r")):
        d.line([tuple(lm[a]), tuple(lm[b])], fill="#5B7C8D", width=max(1, r // 2))
    for x, y in lm.values():
        d.ellipse([x - r, y - r, x + r, y + r], fill="#3D6B5E", outline="white")
    return out


# --------------------------------------------------------------------------- ảnh tổng hợp (demo)
def synth_landmarks(f, W=480, H=600):
    """Dựng điểm mốc từ vector đặc trưng (nghịch đảo của geometry_features)."""
    fh, top_y, cx, a = 400.0, 110.0, W / 2, f["asym"]
    fw = f["face_aspect"] * fh
    Lx = lambda d: cx - (1 - a) * d
    Rx = lambda d: cx + (1 + a) * d
    chin_y = top_y + fh
    nose_y = chin_y - f["lower_face"] * fh
    ey, ew = top_y + 0.40 * fh, 0.20 * fw
    half_c = f["eye_ratio"] * fw / 2
    d_in, d_out = half_c - ew / 2, half_c + ew / 2
    dy = math.tan(math.radians(f["eye_slant"])) * ew
    my = nose_y + 0.45 * (chin_y - nose_y)
    mh = f["mouth_ratio"] * fw / 2
    return dict(
        face_l=(Lx(fw / 2), top_y + .55 * fh), face_r=(Rx(fw / 2), top_y + .55 * fh),
        top=(cx, top_y), chin=(cx, chin_y),
        eL_out=(Lx(d_out), ey - dy / 2), eL_in=(Lx(d_in), ey + dy / 2),
        eR_in=(Rx(d_in), ey + dy / 2), eR_out=(Rx(d_out), ey - dy / 2),
        mouth_l=(Lx(mh), my - f["mouth_tilt"] * mh), mouth_r=(Rx(mh), my + f["mouth_tilt"] * mh),
        lip_top=(cx, my - f["mouth_open"] * fh / 2), lip_bot=(cx, my + f["mouth_open"] * fh / 2),
        nose_base=(cx, nose_y), cheek_l=(Lx(.30 * fw), top_y + .62 * fh), cheek_r=(Rx(.30 * fw), top_y + .62 * fh))


def _tint(L, t=(1.0, 0.86, 0.74)):
    k = max(0.02, min(0.98, L)) * 255 / (0.299 * t[0] + 0.587 * t[1] + 0.114 * t[2])
    return tuple(int(min(255, k * c)) for c in t)


def render_demo(f, W=480, H=600):
    """Vẽ khuôn mặt hoạt hình từ đặc trưng. Trả về (ảnh, điểm mốc đã biết)."""
    lm = synth_landmarks(f, W, H)
    skin = f.get("skin_bright", 0.62)
    img = Image.new("RGB", (W, H), (232, 236, 233))
    d = ImageDraw.Draw(img)
    fl, fr, top, chin = lm["face_l"], lm["face_r"], lm["top"], lm["chin"]
    fw, fh = fr[0] - fl[0], chin[1] - top[1]
    d.ellipse([fl[0] - 14, top[1] - 62, fr[0] + 14, top[1] + .5 * fh],
              fill=_tint(skin + f["hair_contrast"], (1.0, 0.9, 0.78)))
    d.ellipse([fl[0], top[1] + 8, fr[0], chin[1]], fill=_tint(skin), outline=(150, 140, 130))
    ew, ri = 0.20 * fw, 0.045 * fw
    for o, i in (("eL_out", "eL_in"), ("eR_out", "eR_in")):
        po, pi = lm[o], lm[i]
        cx, cy = (po[0] + pi[0]) / 2, (po[1] + pi[1]) / 2
        d.line([(po[0], po[1] - .5 * ew), (pi[0], pi[1] - .5 * ew)], fill=(110, 95, 85), width=5)
        d.polygon([po, (cx, cy - .2 * ew), pi, (cx, cy + .2 * ew)], fill=(250, 250, 250), outline=(90, 80, 75))
        d.ellipse([cx - ri, cy - ri, cx + ri, cy + ri], fill=_tint(skin + f["eye_contrast"], (0.85, 0.92, 1.0)))
    nb = lm["nose_base"]
    d.line([(top[0], top[1] + .38 * fh), nb], fill=(160, 140, 125), width=3)
    d.ellipse([nb[0] - 16, nb[1] - 5, nb[0] + 16, nb[1] + 7], outline=(160, 140, 125), width=3)
    ml, mr, lt, lb = lm["mouth_l"], lm["mouth_r"], lm["lip_top"], lm["lip_bot"]
    d.polygon([ml, lt, mr, lb], fill=(120, 60, 60))
    d.line([ml, (lt[0], lt[1] - 4), mr], fill=(176, 112, 108), width=6)
    d.line([ml, (lb[0], lb[1] + 4), mr], fill=(176, 112, 108), width=6)
    return img, lm
