"""vision_features.py – Đo đặc trưng hình thái khuôn mặt bằng MediaPipe Face Landmarker (Tasks API).

Luồng: ảnh -> 20 điểm mốc -> xoay chuẩn hoá theo trục trán–cằm -> tỷ lệ hình học + sắc độ
       -> đánh giá chất lượng ảnh (độ tin cậy của phép đo).
Không còn phương án dự phòng "khuôn mẫu ước lượng": nếu không đo được điểm mốc thật thì báo lỗi rõ ràng.
Ảnh chỉ được xử lý trong bộ nhớ, không lưu xuống đĩa.
"""
from __future__ import annotations

import ctypes
import importlib.metadata
import math
import os
import platform
import re
import shutil
import sys
import tempfile
import threading
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

GEOM = ["eye_ratio", "eye_slant", "mouth_ratio", "mouth_open",
        "lower_face", "face_aspect", "asym", "mouth_tilt"]
PIGMENT = ["hair_contrast", "eye_contrast"]
MODEL_FEATURES = GEOM + PIGMENT

FEATURE_INFO = {
    "eye_ratio": "Khoảng cách hai mắt / rộng mặt",
    "eye_slant": "Độ xếch khe mắt (độ; dương = đuôi mắt cao hơn)",
    "mouth_ratio": "Rộng miệng / rộng mặt",
    "mouth_open": "Độ hé miệng / cao mặt",
    "lower_face": "Tầng mặt dưới (mũi–cằm) / cao mặt",
    "face_aspect": "Rộng mặt / cao mặt",
    "asym": "Độ lệch cân xứng quanh trục mặt (0 = cân xứng)",
    "mouth_tilt": "Độ lệch hai khóe miệng / rộng miệng",
    "hair_contrast": "Độ sáng vùng trên trán − độ sáng da",
    "eye_contrast": "Độ sáng vùng mống mắt − độ sáng da",
    "skin_bright": "Độ sáng da",
    "hair_bright": "Độ sáng vùng trên trán (tóc?)",
    "eye_bright": "Độ sáng vùng mống mắt",
}

# Chỉ số điểm mốc của MediaPipe Face Landmarker (tên theo phía trái/phải của ẢNH).
MP_IDX = dict(face_l=234, face_r=454, top=10, chin=152,
              eL_out=33, eL_in=133, eL_up=159, eL_dn=145,
              eR_in=362, eR_out=263, eR_up=386, eR_dn=374,
              mouth_l=61, mouth_r=291, lip_top=13, lip_bot=14,
              nose_base=2, nose_tip=1, cheek_l=50, cheek_r=280)

# Hằng số đo trên mô hình khuôn mặt chuẩn của MediaPipe (canonical_face_model.obj), nhìn thẳng.
PITCH_REF = 0.312     # (mũi − mắt) / (cằm − mắt)
EYE_OPEN_REF = 0.259  # độ mở mắt / rộng mắt

METHOD = "MediaPipe Face Landmarker (Tasks API)"
DEMO_METHOD = "Ảnh demo (điểm mốc đã biết, không dùng bộ nhận diện)"
MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_landmarker/"
             "face_landmarker/float16/1/face_landmarker.task")
MODEL_FILENAME = "face_landmarker.task"
LOCAL_MODEL = Path(__file__).with_name(MODEL_FILENAME)                  # tùy chọn: đặt cạnh app.py


# --------------------------------------------------------------------------- trạng thái & chẩn đoán
_LOCK = threading.Lock()         # bảo vệ bộ nhận diện (khởi tạo và nhận diện)
_MODEL_LOCK = threading.Lock()   # bảo vệ việc tải mô hình
_DETECTOR = None
_MODEL_DIR = None                # thư mục ghi được đã chọn để lưu mô hình tải về
_STATE = dict(last_error=None, last_stage=None, last_error_time=None, model_path=None)

# Thư viện hệ thống mà MediaPipe (libmediapipe.so) và OpenCV nạp khi khởi động: tên tệp -> gói apt (Debian/Ubuntu).
# MediaPipe nạp libEGL/libGLESv2 ngay cả khi chạy bằng CPU, nên thiếu chúng sẽ báo OSError từ lúc khởi tạo.
SYSTEM_LIBS = {
    "libEGL.so.1": "libegl1",
    "libGLESv2.so.2": "libgles2",
    "libGL.so.1": "libgl1",
    "libglib-2.0.so.0": "libglib2.0-0",
    "libgthread-2.0.so.0": "libglib2.0-0",
}
_OTHER_LIB_PACKAGES = {"libSM.so.6": "libsm6", "libXext.so.6": "libxext6",
                       "libXrender.so.1": "libxrender1", "libgomp.so.1": "libgomp1"}
_MISSING_SO = re.compile(r"(lib[\w+.\-]+?\.so(?:\.\d+)*)\s*:\s*cannot open shared object file")


class BackendError(RuntimeError):
    """Lỗi của bộ đo, kèm tên giai đoạn bị lỗi để hiển thị và chẩn đoán."""

    def __init__(self, stage: str, exc: BaseException):
        super().__init__(f"{type(exc).__name__}: {exc}")
        self.stage = stage


def _record_error(stage: str, message: str) -> str:
    _STATE.update(last_error=message, last_stage=stage,
                  last_error_time=datetime.now(timezone.utc).strftime("%H:%M:%S %d/%m/%Y (UTC)"))
    return message


def _clear_error():
    _STATE.update(last_error=None, last_stage=None, last_error_time=None)


def missing_library(err):
    """Từ thông báo lỗi nạp thư viện, trả về (tên tệp .so, gói apt hoặc None); không khớp thì trả None."""
    m = _MISSING_SO.search(err or "")
    if not m:
        return None
    so = m.group(1)
    return so, SYSTEM_LIBS.get(so) or _OTHER_LIB_PACKAGES.get(so)


def explain_error(err):
    """Diễn giải lỗi kỹ thuật thành hướng dẫn tiếng Việt dễ hiểu; trả None nếu không nhận ra."""
    if not err:
        return None
    miss = missing_library(err)
    if miss:
        so, pkg = miss
        if pkg:
            return (f"Máy chủ thiếu thư viện hệ thống {so}. Tệp packages.txt (đặt ở thư mục gốc của repo, mỗi dòng một gói) "
                    f"cần có dòng “{pkg}”. Sau khi commit, hãy Reboot app. Nếu vẫn lỗi, mở nhật ký (Manage app) và tìm dòng "
                    "bắt đầu bằng “E:” ở phần cài gói hệ thống: khi một gói không cài được, apt thường dừng và không gói nào được cài.")
        return (f"Máy chủ thiếu thư viện hệ thống {so} nhưng chưa rõ gói apt tương ứng. Hãy tra tên tệp này trên "
                "packages.debian.org, thêm gói chứa nó vào packages.txt rồi Reboot app.")
    if "ModuleNotFound" in err or "No module" in err:
        return "Chưa cài đủ thư viện Python (mediapipe?): kiểm tra requirements.txt rồi Reboot app."
    if "face_landmarker" in err or "mô hình" in err:
        return ("Không lấy được mô hình nhận diện: máy chủ có thể không truy cập được internet. Hãy đặt tệp "
                "face_landmarker.task hợp lệ (khoảng 4 MB) cạnh app.py rồi commit (xem README).")
    return None


def check_system_libs() -> dict:
    """Thử nạp từng thư viện hệ thống cần thiết (chỉ có nghĩa trên Linux)."""
    if not sys.platform.startswith("linux"):
        return {"ghi chú": "chỉ kiểm tra trên Linux"}
    out = {}
    for so, pkg in SYSTEM_LIBS.items():
        try:
            ctypes.CDLL(so)
            out[so] = "có"
        except OSError:
            out[so] = f"THIẾU (gói apt: {pkg})"
    return out


# --------------------------------------------------------------------------- mô hình & bộ phát hiện
def _valid_model(p: Path) -> bool:
    try:  # tệp .task là một tệp zip; tệp hỏng/ trang HTML/ con trỏ Git LFS đều bị loại
        return p.is_file() and p.stat().st_size > 1_000_000 and zipfile.is_zipfile(p)
    except OSError:
        return False


def _candidate_dirs() -> list:
    """Các thư mục có thể lưu mô hình tải về, theo thứ tự ưu tiên (thư mục tạm trước)."""
    dirs = []
    if os.getenv("KHTN9_MODEL_DIR"):
        dirs.append(Path(os.environ["KHTN9_MODEL_DIR"]))
    dirs.append(Path(tempfile.gettempdir()))
    try:
        dirs.append(Path.home() / ".cache" / "khtn9")
    except RuntimeError:
        pass
    dirs.append(Path(__file__).resolve().parent)
    return dirs


def _writable_dir() -> Path:
    global _MODEL_DIR
    if _MODEL_DIR is not None:
        return _MODEL_DIR
    dirs = _candidate_dirs()
    for d in dirs:
        try:
            d.mkdir(parents=True, exist_ok=True)
            with tempfile.TemporaryFile(dir=d):  # thử ghi thật sự
                pass
            _MODEL_DIR = d
            return d
        except OSError:
            continue
    raise RuntimeError("không có thư mục nào ghi được để lưu mô hình (đã thử: " + ", ".join(map(str, dirs)) + ")")


def _find_model():
    """Trả về (đường dẫn, nguồn) của mô hình hợp lệ đã có sẵn, hoặc (None, None)."""
    if _valid_model(LOCAL_MODEL):
        return LOCAL_MODEL, "thư mục dự án"
    for d in ([_MODEL_DIR] if _MODEL_DIR else []) + _candidate_dirs():
        p = d / MODEL_FILENAME
        if _valid_model(p):
            return p, "đã tải (tạm)"
    return None, None


def ensure_model() -> Path:
    """Đảm bảo có tệp face_landmarker.task hợp lệ: ưu tiên tệp trong dự án, sau đó tệp đã tải, cuối cùng tải mới
    (tối đa 3 lần) vào thư mục tạm ghi được. Có thể đổi nguồn/thư mục bằng KHTN9_MODEL_URL, KHTN9_MODEL_DIR."""
    with _MODEL_LOCK:
        found, _ = _find_model()
        if found:
            _STATE["model_path"] = str(found)
            return found
        url = os.getenv("KHTN9_MODEL_URL", MODEL_URL)
        last_exc = None
        try:
            target = _writable_dir() / MODEL_FILENAME
            for attempt in range(1, 4):
                tmp = None
                try:
                    fd, tmp = tempfile.mkstemp(dir=target.parent, suffix=".part")
                    os.close(fd)
                    req = urllib.request.Request(url, headers={"User-Agent": "khtn9-face-demo/1.0"})
                    with urllib.request.urlopen(req, timeout=45) as r, open(tmp, "wb") as fh:
                        shutil.copyfileobj(r, fh)
                    if not _valid_model(Path(tmp)):
                        raise RuntimeError("tệp tải về không phải mô hình .task hợp lệ (sai kích thước hoặc định dạng)")
                    os.replace(tmp, target)
                    _STATE["model_path"] = str(target)
                    return target
                except Exception as e:
                    last_exc = e
                    if tmp and os.path.exists(tmp):
                        try:
                            os.remove(tmp)
                        except OSError:
                            pass
                    if attempt < 3:
                        time.sleep(1.5 * attempt)
        except Exception as e:  # không chọn được thư mục ghi
            last_exc = e
        bad = " Tệp face_landmarker.task trong thư mục dự án có nhưng bị hỏng." if LOCAL_MODEL.exists() else ""
        raise RuntimeError(f"Không có mô hình face_landmarker.task hợp lệ (tự tải về thất bại: {last_exc}).{bad} "
                           "Hãy tải tệp từ trang MediaPipe Face Landmarker và đặt cạnh app.py.") from last_exc


def _import_mediapipe():
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
    except Exception as e:  # OSError khi thiếu libEGL/libGL..., ImportError khi chưa cài
        raise BackendError("nạp thư viện", e) from e
    return mp, mpt, vision


def _base_options(mpt, model_bytes):
    # Chạy bằng CPU một cách tường minh (máy chủ không có GPU). Bản MediaPipe cũ không có tham số này thì bỏ qua.
    try:
        return mpt.BaseOptions(model_asset_buffer=model_bytes, delegate=mpt.BaseOptions.Delegate.CPU)
    except (AttributeError, TypeError):
        return mpt.BaseOptions(model_asset_buffer=model_bytes)


def _get_detector():
    global _DETECTOR
    if _DETECTOR is not None:
        return _DETECTOR
    _, mpt, vision = _import_mediapipe()
    try:
        # Nạp bằng bộ đệm (không dùng đường dẫn) để không lỗi với đường dẫn có dấu tiếng Việt trên Windows.
        model_bytes = ensure_model().read_bytes()
    except Exception as e:
        raise BackendError("tải mô hình", e) from e
    try:
        opts = vision.FaceLandmarkerOptions(
            base_options=_base_options(mpt, model_bytes),
            num_faces=2, min_face_detection_confidence=0.5, min_face_presence_confidence=0.5)
        _DETECTOR = vision.FaceLandmarker.create_from_options(opts)
    except Exception as e:
        raise BackendError("khởi tạo bộ nhận diện", e) from e
    return _DETECTOR


def backend_status() -> dict:
    """Trạng thái hiện tại của bộ đo (dùng cho mục Chẩn đoán kỹ thuật)."""
    try:
        ver = importlib.metadata.version("mediapipe")
    except Exception as e:
        ver = f"không tìm thấy gói mediapipe ({type(e).__name__})"
    if not LOCAL_MODEL.exists():
        local = "không có"
    else:
        local = "hợp lệ" if _valid_model(LOCAL_MODEL) else "CÓ NHƯNG BỊ HỎNG"
    cached = any(_valid_model(d / MODEL_FILENAME) for d in ([_MODEL_DIR] if _MODEL_DIR else []) + _candidate_dirs())
    return {
        "mediapipe": ver,
        "python": platform.python_version(),
        "hệ điều hành": platform.platform(),
        "thư viện hệ thống": check_system_libs(),
        "mô hình trong thư mục dự án": local,
        "mô hình đã tải (tạm)": cached,
        "thư mục lưu mô hình tạm": str(_MODEL_DIR) if _MODEL_DIR else "chưa chọn",
        "mô hình đang dùng": _STATE["model_path"],
        "bộ nhận diện": "sẵn sàng" if _DETECTOR is not None else "chưa khởi tạo",
        "giai đoạn lỗi gần nhất": _STATE["last_stage"],
        "lỗi gần nhất": _STATE["last_error"],
        "thời điểm lỗi gần nhất": _STATE["last_error_time"],
    }


def run_self_check() -> list:
    """Chạy lần lượt từng bước khởi động bộ đo; trả về danh sách (tên bước, đạt?, chi tiết). Không dừng ở lỗi đầu tiên."""
    steps = []
    libs = check_system_libs()
    missing = [f"{k}: {v}" for k, v in libs.items() if str(v).startswith("THIẾU")]
    steps.append(("Thư viện hệ thống", not missing, "; ".join(missing) if missing else "đủ"))

    import_ok = True
    try:
        _import_mediapipe()
        try:
            ver = importlib.metadata.version("mediapipe")
        except Exception:
            ver = "?"
        steps.append(("Nạp MediaPipe", True, f"phiên bản {ver}"))
    except BackendError as e:
        import_ok = False
        _record_error(e.stage, str(e))
        steps.append(("Nạp MediaPipe", False, str(e)))

    model_ok = True
    try:
        p = ensure_model()
        steps.append(("Mô hình face_landmarker.task", True, f"{p} ({p.stat().st_size / 1e6:.1f} MB)"))
    except Exception as e:
        model_ok = False
        _record_error("tải mô hình", f"{type(e).__name__}: {e}")
        steps.append(("Mô hình face_landmarker.task", False, f"{type(e).__name__}: {e}"))

    if import_ok and model_ok:
        try:
            with _LOCK:
                _get_detector()
            steps.append(("Khởi tạo bộ nhận diện", True, "sẵn sàng"))
        except BackendError as e:
            _record_error(e.stage, str(e))
            steps.append(("Khởi tạo bộ nhận diện", False, str(e)))
    else:
        steps.append(("Khởi tạo bộ nhận diện", False, "bỏ qua vì bước trước bị lỗi"))
    if all(ok for _, ok, _ in steps):
        _clear_error()
    return steps


def detect_landmarks(img: Image.Image):
    """Trả về (điểm mốc | None, info). info['method'] luôn cho biết phương pháp thực sự đã chạy;
    khi lỗi, info['error'] là thông báo lỗi thật và info['stage'] là giai đoạn bị lỗi."""
    global _DETECTOR
    arr = np.ascontiguousarray(np.asarray(img.convert("RGB")))
    h, w = arr.shape[:2]
    try:
        mp, _, _ = _import_mediapipe()
        with _LOCK:
            detector = _get_detector()
            try:
                res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=arr))
            except Exception as e:
                _DETECTOR = None  # lần sau tạo lại bộ nhận diện thay vì dùng một bộ có thể đã hỏng
                raise BackendError("nhận diện ảnh", e) from e
    except BackendError as e:  # báo rõ lỗi thật, KHÔNG âm thầm đổi sang phương án khác
        msg = _record_error(e.stage, str(e))
        return None, dict(method="MediaPipe bị lỗi", error=msg, stage=e.stage, n_faces=0)
    except Exception as e:
        msg = _record_error("không rõ", f"{type(e).__name__}: {e}")
        return None, dict(method="MediaPipe bị lỗi", error=msg, stage="không rõ", n_faces=0)
    _clear_error()
    faces = res.face_landmarks or []
    if not faces:
        return None, dict(method=METHOD, error=None, n_faces=0)
    pts = max(faces, key=lambda p: max(q.x for q in p) - min(q.x for q in p))  # mặt lớn nhất
    lm = {k: (pts[i].x * w, pts[i].y * h) for k, i in MP_IDX.items()}
    fw = abs(lm["face_r"][0] - lm["face_l"][0]) + 1e-6
    yaw = abs(pts[MP_IDX["face_l"]].z - pts[MP_IDX["face_r"]].z) * w / fw  # ~ sin(góc quay ngang)
    return lm, dict(method=METHOD, error=None, n_faces=len(faces), yaw=float(yaw))


# --------------------------------------------------------------------------- đặc trưng
def _normalize(lm):
    """Xoay để trục trán–cằm thẳng đứng, gốc tại điểm 'top' (triệt tiêu nghiêng đầu)."""
    p = {k: np.array(v, float) for k, v in lm.items()}
    v = p["chin"] - p["top"]
    phi = math.pi / 2 - math.atan2(v[1], v[0])
    R = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
    return {k: R @ (a - p["top"]) for k, a in p.items()}


def geometry_features(lm):
    q = _normalize(lm)
    fw = abs(q["face_r"][0] - q["face_l"][0])
    fh = abs(q["chin"][1])
    mw = abs(q["mouth_r"][0] - q["mouth_l"][0])
    if fw < 8 or fh < 8 or mw < 0.05 * fw:
        raise ValueError("Điểm mốc bị suy biến (mặt quá nhỏ hoặc phát hiện sai), không thể tính tỷ lệ.")
    cL = (q["eL_out"] + q["eL_in"]) / 2
    cR = (q["eR_out"] + q["eR_in"]) / 2
    slants = [math.degrees(math.atan2(q[i][1] - q[o][1], abs(q[i][0] - q[o][0]) + 1e-6))
              for o, i in (("eL_out", "eL_in"), ("eR_out", "eR_in"))]
    pairs = [("face_l", "face_r"), ("eL_out", "eR_out"), ("eL_in", "eR_in"), ("mouth_l", "mouth_r")]
    asym = np.mean([abs(abs(q[a][0]) - abs(q[b][0])) / (abs(q[a][0]) + abs(q[b][0]) + 1e-6)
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
    """Sắc độ chỉ mang tính MINH HOẠ: phụ thuộc ánh sáng, màu da, tóc/mũ nên không dùng chấm điểm ảnh thật."""
    a = np.asarray(img.convert("RGB"), float)
    lum = (0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]) / 255.0
    H, W = lum.shape
    notes = []

    def patch(cx, cy, hw, hh):
        x0, x1 = max(0, int(cx - hw)), min(W, int(cx + hw))
        y0, y1 = max(0, int(cy - hh)), min(H, int(cy + hh))
        if x1 - x0 < 2 or y1 - y0 < 2 or (x1 - x0) * (y1 - y0) < 0.5 * 4 * hw * hh:
            return None  # vùng lấy mẫu nằm quá nửa ngoài khung ảnh -> không đo
        return float(lum[y0:y1, x0:x1].mean())

    skin_p = [patch(*lm[k], .05 * fw, .05 * fw) for k in ("cheek_l", "cheek_r")]
    skin = _mean(skin_p, None)
    if skin is None:
        skin = 0.6
        notes.append("Không đo được vùng má (nằm ngoài khung ảnh): độ sáng da dùng giá trị mặc định.")
    eyes = []
    for o, i, u, d in (("eL_out", "eL_in", "eL_up", "eL_dn"), ("eR_out", "eR_in", "eR_up", "eR_dn")):
        eyes.append(patch((lm[o][0] + lm[i][0]) / 2, (lm[u][1] + lm[d][1]) / 2, .02 * fw, .012 * fw))
    eye = _mean(eyes, None)
    if eye is None:
        eye = skin - 0.4
        notes.append("Không đo được vùng mống mắt: dùng giá trị mặc định.")
    hair = patch(lm["top"][0], lm["top"][1] - .06 * fh, .15 * fw, .04 * fh)
    if hair is None:
        hair = skin - 0.4
        notes.append("Vùng phía trên trán nằm ngoài khung ảnh: dùng giá trị mặc định.")
    return dict(skin_bright=skin, hair_bright=hair, eye_bright=eye,
                hair_contrast=hair - skin, eye_contrast=eye - skin), notes


def assess_quality(size, lm, feats, info):
    """Trả về (độ tin cậy 'tốt'|'trung bình'|'thấp', danh sách (mức, thông báo))."""
    W, H = size
    q = _normalize(lm)
    fw = abs(q["face_r"][0] - q["face_l"][0])
    hard, soft = [], []
    if any(x < .015 * W or x > .985 * W or y < .015 * H or y > .985 * H
           for x, y in (lm[k] for k in ("top", "chin", "face_l", "face_r"))):
        hard.append("Khuôn mặt bị cắt hoặc sát mép khung hình: hãy lùi ra để thấy cả đầu và cằm.")
    frac = fw / W
    if frac < .10:
        hard.append("Khuôn mặt quá nhỏ trong ảnh.")
    elif frac < .18:
        soft.append("Khuôn mặt hơi nhỏ trong khung, độ chính xác giảm.")
    yaw = info.get("yaw", 0.0)
    if yaw > .25:
        hard.append("Đầu quay sang bên quá nhiều: hãy nhìn thẳng vào ống kính.")
    elif yaw > .12:
        soft.append("Đầu hơi quay sang bên, các chỉ số cân xứng có thể sai lệch.")
    v = np.array(lm["chin"]) - np.array(lm["top"])
    roll = abs(math.degrees(math.atan2(v[0], v[1])))
    if roll > 30:
        hard.append(f"Đầu nghiêng khoảng {roll:.0f}°: hãy giữ thẳng đầu.")
    elif roll > 12:
        soft.append(f"Đầu nghiêng khoảng {roll:.0f}° (đã xoay chuẩn, vẫn có sai số nhỏ).")
    eye_y = np.mean([q[k][1] for k in ("eL_out", "eL_in", "eR_in", "eR_out")])
    pitch = (q["nose_tip"][1] - eye_y) / (q["chin"][1] - eye_y + 1e-6)
    if abs(pitch - PITCH_REF) > .12:
        hard.append("Đầu cúi hoặc ngẩng nhiều: hãy để mặt ngang tầm mắt ống kính.")
    elif abs(pitch - PITCH_REF) > .06:
        soft.append("Đầu hơi cúi hoặc ngẩng, tỷ lệ tầng mặt có thể lệch.")
    openness = np.mean([(q[d][1] - q[u][1]) / (abs(q[i][0] - q[o][0]) + 1e-6)
                        for o, i, u, d in (("eL_out", "eL_in", "eL_up", "eL_dn"), ("eR_out", "eR_in", "eR_up", "eR_dn"))])
    if openness < .12:
        soft.append("Mắt đang nhắm hoặc nheo: hãy mở mắt tự nhiên.")
    if feats["mouth_open"] > .08:
        soft.append("Miệng há lớn: hãy ngậm miệng tự nhiên.")
    if feats["skin_bright"] < .2 or feats["skin_bright"] > .9:
        soft.append("Ảnh quá tối hoặc quá sáng: hãy chụp nơi đủ sáng, ánh sáng đều hai bên mặt.")
    if info.get("n_faces", 1) > 1:
        soft.append("Ảnh có nhiều khuôn mặt: chỉ phân tích khuôn mặt lớn nhất.")
    issues = [("hard", m) for m in hard] + [("soft", m) for m in soft]
    return ("thấp" if hard else "trung bình" if soft else "tốt"), issues


def extract_features(img, lm=None):
    """Trả về dict: ok, method, error, features, lm, reliability, issues, notes, demo."""
    demo = lm is not None
    if demo:
        info = dict(method=DEMO_METHOD, error=None, n_faces=1, yaw=0.0)
    else:
        lm, info = detect_landmarks(img)
        if lm is None:
            return dict(ok=False, method=info["method"], error=info.get("error"), stage=info.get("stage"),
                        n_faces=info.get("n_faces", 0))
    try:
        f, fw, fh = geometry_features(lm)
    except ValueError as e:
        return dict(ok=False, method=info["method"], error=str(e), stage=None, n_faces=info.get("n_faces", 1))
    col, notes = color_features(img, lm, fw, fh)
    feats = {**f, **col}
    rel, issues = assess_quality(img.size, lm, feats, info)
    return dict(ok=True, method=info["method"], features=feats, lm=lm, reliability=rel,
                issues=issues, notes=notes, demo=demo)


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
    ey, ew = top_y + 0.32 * fh, 0.20 * fw
    half_c = f["eye_ratio"] * fw / 2
    d_in, d_out = half_c - ew / 2, half_c + ew / 2
    dy = math.tan(math.radians(f["eye_slant"])) * ew
    ap = EYE_OPEN_REF * ew
    my = nose_y + 0.45 * (chin_y - nose_y)
    mh = f["mouth_ratio"] * fw / 2
    return dict(
        face_l=(Lx(fw / 2), top_y + .55 * fh), face_r=(Rx(fw / 2), top_y + .55 * fh),
        top=(cx, top_y), chin=(cx, chin_y),
        eL_out=(Lx(d_out), ey - dy / 2), eL_in=(Lx(d_in), ey + dy / 2),
        eL_up=(Lx(half_c), ey - ap / 2), eL_dn=(Lx(half_c), ey + ap / 2),
        eR_in=(Rx(d_in), ey + dy / 2), eR_out=(Rx(d_out), ey - dy / 2),
        eR_up=(Rx(half_c), ey - ap / 2), eR_dn=(Rx(half_c), ey + ap / 2),
        mouth_l=(Lx(mh), my - f["mouth_tilt"] * mh), mouth_r=(Rx(mh), my + f["mouth_tilt"] * mh),
        lip_top=(cx, my - f["mouth_open"] * fh / 2), lip_bot=(cx, my + f["mouth_open"] * fh / 2),
        nose_base=(cx, nose_y), nose_tip=(cx, ey + PITCH_REF * (chin_y - ey)),
        cheek_l=(Lx(.30 * fw), top_y + .62 * fh), cheek_r=(Rx(.30 * fw), top_y + .62 * fh))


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
    ew, ri = 0.20 * fw, 0.026 * fw
    for o, i, u, dn in (("eL_out", "eL_in", "eL_up", "eL_dn"), ("eR_out", "eR_in", "eR_up", "eR_dn")):
        po, pi, pu, pd = lm[o], lm[i], lm[u], lm[dn]
        cx, cy = (po[0] + pi[0]) / 2, (pu[1] + pd[1]) / 2
        d.line([(po[0], po[1] - .5 * ew), (pi[0], pi[1] - .5 * ew)], fill=(110, 95, 85), width=5)
        d.polygon([po, (cx, pu[1]), pi, (cx, pd[1])], fill=(250, 250, 250), outline=(90, 80, 75))
        d.ellipse([cx - ri, cy - ri, cx + ri, cy + ri], fill=_tint(skin + f["eye_contrast"], (0.85, 0.92, 1.0)))
    nb = lm["nose_base"]
    d.line([(top[0], lm["eL_up"][1]), nb], fill=(160, 140, 125), width=3)
    d.ellipse([nb[0] - 16, nb[1] - 5, nb[0] + 16, nb[1] + 7], outline=(160, 140, 125), width=3)
    ml, mr, lt, lb = lm["mouth_l"], lm["mouth_r"], lm["lip_top"], lm["lip_bot"]
    d.polygon([ml, lt, mr, lb], fill=(120, 60, 60))
    d.line([ml, (lt[0], lt[1] - 4), mr], fill=(176, 112, 108), width=6)
    d.line([ml, (lb[0], lb[1] + 4), mr], fill=(176, 112, 108), width=6)
    return img, lm
