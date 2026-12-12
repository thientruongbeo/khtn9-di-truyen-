"""screening_model.py – Mô hình chấm điểm MỨC ĐỘ TƯƠNG ĐỒNG (mô phỏng giáo dục).

LƯU Ý QUAN TRỌNG
- Mô hình được huấn luyện trên dữ liệu TỔNG HỢP, sinh từ các giá trị tham chiếu bên dưới
  (mô tả theo tinh thần SGK, do người viết đặt ra) – KHÔNG phải số liệu lâm sàng.
- Đầu ra là "mức tương đồng với mẫu tham chiếu", không phải xác suất mắc bệnh.
- Có thể huấn luyện lại bằng dữ liệu của bạn: train_from_csv("du_lieu.csv").
"""
from __future__ import annotations

import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vision_features import FEATURE_INFO, MODEL_FEATURES

GROUPS = {
    "control": "Nhóm đối chứng (không nổi trội dấu hiệu nào)",
    "down": "Hội chứng Down (thể ba NST 21)",
    "turner": "Hội chứng Turner (XO)",
    "cdc": "Hội chứng Cri-du-chat (mất đoạn NST 5)",
    "cleft": "Tật hở khe môi, hàm",
    "albino": "Bệnh bạch tạng",
}

# Giá trị trung bình của nhóm đối chứng và độ phân tán chung (đơn vị của từng đặc trưng).
CONTROL = dict(eye_ratio=0.44, eye_slant=5.0, mouth_ratio=0.36, mouth_open=0.020, lower_face=0.35,
               face_aspect=0.80, asym=0.030, mouth_tilt=0.020, hair_contrast=-0.40, eye_contrast=-0.40,
               skin_bright=0.62)
SD = dict(eye_ratio=0.025, eye_slant=2.0, mouth_ratio=0.030, mouth_open=0.012, lower_face=0.025,
          face_aspect=0.040, asym=0.025, mouth_tilt=0.020, hair_contrast=0.12, eye_contrast=0.10,
          skin_bright=0.06)

# Mẫu tham chiếu: chỉ ghi các đặc trưng khác đối chứng (giá trị minh hoạ, chưa kiểm chứng lâm sàng).
PROTOTYPES = {
    "control": CONTROL,
    "down": {**CONTROL, "eye_ratio": 0.46, "eye_slant": 9.0, "mouth_ratio": 0.32,
             "mouth_open": 0.045, "lower_face": 0.33, "face_aspect": 0.84},
    "turner": {**CONTROL, "eye_ratio": 0.45, "eye_slant": 3.0, "lower_face": 0.31},
    "cdc": {**CONTROL, "eye_ratio": 0.50, "eye_slant": 1.0, "lower_face": 0.31,
            "face_aspect": 0.86, "asym": 0.04},
    "cleft": {**CONTROL, "asym": 0.09, "mouth_tilt": 0.07, "mouth_ratio": 0.37, "mouth_open": 0.025},
    "albino": {**CONTROL, "hair_contrast": 0.05, "eye_contrast": -0.22, "skin_bright": 0.80},
}
NON_NEG = ("mouth_open", "asym", "mouth_tilt")


def synth_dataset(n=400, seed=7, spread=1.2):
    rng = np.random.default_rng(seed)
    X, y = [], []
    sd = np.array([SD[k] for k in MODEL_FEATURES]) * spread
    for gid, proto in PROTOTYPES.items():
        X.append(rng.normal([proto[k] for k in MODEL_FEATURES], sd, (n, len(sd))))
        y += [gid] * n
    X = np.vstack(X)
    for k in NON_NEG:
        j = MODEL_FEATURES.index(k)
        X[:, j] = np.maximum(X[:, j], 0)
    return X, np.array(y)


def train(X=None, y=None):
    if X is None:
        X, y = synth_dataset()
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.5, max_iter=1000)).fit(X, y)


def train_from_csv(path):
    """CSV có các cột MODEL_FEATURES và cột 'label' (control/down/turner/cdc/cleft/albino)."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return train(np.array([[float(r[k]) for k in MODEL_FEATURES] for r in rows]),
                 np.array([r["label"] for r in rows]))


def demo_features(gid, intensity=1.0, seed=0, noise=0.4):
    """Sinh đặc trưng cho ảnh demo: nội suy từ đối chứng tới mẫu tham chiếu + nhiễu."""
    rng = np.random.default_rng(seed)
    f = {k: CONTROL[k] + intensity * (PROTOTYPES[gid][k] - CONTROL[k]) + rng.normal(0, SD[k] * noise)
         for k in CONTROL}
    for k in NON_NEG:
        f[k] = max(f[k], 0.0)
    return f


def screen(model, feats, temperature=2.0):
    scaler, clf = model[0], model[-1]
    x = scaler.transform([[feats[k] for k in MODEL_FEATURES]])
    logit = clf.decision_function(x)[0] / temperature  # làm "mềm" để tránh kết quả quá chắc chắn
    p = np.exp(logit - logit.max())
    p /= p.sum()
    classes = list(clf.classes_)
    probs = dict(zip(classes, map(float, p)))
    top = max((c for c in classes if c != "control"), key=probs.get)
    # Đóng góp của từng đặc trưng vào "nhóm gần nhất" so với đối chứng (logit khác biệt).
    contrib = (clf.coef_[classes.index(top)] - clf.coef_[classes.index("control")]) * x[0]
    contributions = []
    for i in np.argsort(-np.abs(contrib))[:4]:
        k = MODEL_FEATURES[i]
        contributions.append(dict(feature=k, value=feats[k], control=CONTROL[k],
                                  contrib=float(contrib[i]), z=(feats[k] - CONTROL[k]) / SD[k]))
    pt = probs[top]
    level = "thấp" if pt < 0.30 else "trung bình" if pt < 0.50 else "cao"
    warnings = [f"“{FEATURE_INFO[k]}” lệch rất xa mẫu đối chứng – kiểm tra lại ảnh (nghiêng đầu, che mặt, thiếu sáng)."
                for k in MODEL_FEATURES if abs((feats[k] - CONTROL[k]) / SD[k]) > 4]
    return dict(probs=probs, top=top, level=level, contributions=contributions, warnings=warnings)
