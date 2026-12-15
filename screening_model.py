"""screening_model.py – Mô hình chấm điểm MỨC ĐỘ TƯƠNG ĐỒNG (mô phỏng giáo dục).

LƯU Ý QUAN TRỌNG
- Huấn luyện trên dữ liệu TỔNG HỢP sinh từ các giá trị tham chiếu bên dưới (do người viết đặt theo mô tả
  trong bài học) – KHÔNG phải số liệu lâm sàng. Đầu ra là "mức tương đồng", không phải xác suất mắc bệnh.
- CONTROL là điểm neo lấy từ mô hình khuôn mặt chuẩn của MediaPipe, KHÔNG phải trung bình của một dân tộc hay lứa tuổi nào.
  Sự khác biệt giữa người với người, giữa các dân tộc và giữa các điều kiện chụp được đưa vào độ phân tán SD (xem SD_POP).
  Hãy hiệu chỉnh lại bằng số đo của lớp bạn (đã đồng ý) nếu muốn sát hơn: xem README, mục "Hiệu chỉnh cho lớp của bạn".
"""
from __future__ import annotations

import csv

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from vision_features import FEATURE_INFO, MODEL_FEATURES, PIGMENT

GROUPS = {
    "control": "Nhóm đối chứng (không nổi trội dấu hiệu nào)",
    "down": "Hội chứng Down (thể ba NST 21)",
    "turner": "Hội chứng Turner (XO)",
    "cdc": "Hội chứng Cri-du-chat (mất đoạn NST 5)",
    "cleft": "Tật hở khe môi, hàm",
    "albino": "Bệnh bạch tạng",
}

# Điểm neo đối chứng = số đo trên mô hình khuôn mặt chuẩn của MediaPipe (asym, mouth_tilt, mouth_open
# lấy giá trị nền của người thật vì mô hình chuẩn đối xứng tuyệt đối); SD = độ phân tán ước lượng.
CONTROL = dict(eye_ratio=0.411, eye_slant=1.7, mouth_ratio=0.320, mouth_open=0.030, lower_face=0.414,
               face_aspect=0.868, asym=0.030, mouth_tilt=0.020, hair_contrast=-0.40, eye_contrast=-0.40,
               skin_bright=0.62)
# Độ phân tán gồm HAI phần độc lập (cộng theo phương sai):
#  - SD_PERSON: khác biệt tự nhiên giữa người với người ở cùng điều kiện chụp;
#  - SD_POP:    khác biệt do dân tộc/lứa tuổi và điều kiện chụp (góc, khoảng cách, ống kính) mà điểm neo CONTROL
#               (lấy từ mô hình chuẩn của MediaPipe) không phản ánh được. Sắc tố không dùng cho ảnh thật nên SD_POP = 0.
SD_PERSON = dict(eye_ratio=0.025, eye_slant=2.5, mouth_ratio=0.030, mouth_open=0.015, lower_face=0.030,
                 face_aspect=0.050, asym=0.025, mouth_tilt=0.020, hair_contrast=0.15, eye_contrast=0.12,
                 skin_bright=0.06)
SD_POP = dict(eye_ratio=0.020, eye_slant=1.5, mouth_ratio=0.025, mouth_open=0.008, lower_face=0.020,
              face_aspect=0.040, asym=0.010, mouth_tilt=0.008, hair_contrast=0.0, eye_contrast=0.0,
              skin_bright=0.0)
SD = {k: float(np.hypot(SD_PERSON[k], SD_POP[k])) for k in SD_PERSON}   # SD tổng, dùng cho huấn luyện và z-score

# Mẫu tham chiếu = đối chứng + độ lệch minh hoạ (chưa kiểm chứng lâm sàng).
DELTAS = {
    "control": {},
    "down": dict(eye_ratio=0.02, eye_slant=4.0, mouth_ratio=-0.04, mouth_open=0.025, lower_face=-0.02, face_aspect=0.04),
    "turner": dict(eye_ratio=0.01, eye_slant=-1.5, lower_face=-0.04),
    "cdc": dict(eye_ratio=0.06, eye_slant=-4.0, lower_face=-0.04, face_aspect=0.06, asym=0.01),
    "cleft": dict(asym=0.06, mouth_tilt=0.05, mouth_ratio=0.01, mouth_open=0.005),
    "albino": dict(hair_contrast=0.45, eye_contrast=0.18, skin_bright=0.18),
}
PROTOTYPES = {g: {k: CONTROL[k] + d.get(k, 0.0) for k in CONTROL} for g, d in DELTAS.items()}
NON_NEG = ("mouth_open", "asym", "mouth_tilt")

# Với ẢNH THẬT, hai nhóm này không được chấm điểm (chỉ có ở chế độ Demo) vì dữ liệu từ ảnh không đủ tin cậy.
PHOTO_SKIP = {
    "turner": "dấu hiệu chính (cổ ngắn, vóc dáng, phát triển giới tính) không nằm trên khuôn mặt.",
    "albino": "sắc tố trong ảnh phụ thuộc ánh sáng, màu da, tóc nhuộm hoặc mũ, nên không đủ tin cậy.",
}
# Các tham số quyết định (chọn bằng mô phỏng, xem README):
TEMPERATURE = 1.43     # làm mềm điểm số; 1.0 = điểm "thô" của mô hình, càng lớn càng gần đều giữa các nhóm
                       # (trước 1.5; giảm ~4,7% => độ dốc điểm số tăng ~4,9%, kết quả quyết đoán hơn một chút)
CONTROL_WEIGHT = 3     # nhóm đối chứng có số mẫu huấn luyện gấp 3 mỗi nhóm khác: người bình thường vốn đông hơn nhiều
MARGIN_MIN = 0.38      # nhóm tham chiếu phải hơn nhóm đối chứng ít nhất 38 điểm % mới gọi là "hơi nghiêng về"
                       # (trước 0.40; giảm 5%, chỉ đổi ngưỡng gắn nhãn, không đổi các % hiển thị)
LEVEL_CUTS = (0.55, 0.70)   # chênh lệch < 0.55: mức thấp; < 0.70: trung bình; còn lại: cao


def synth_dataset(n=400, seed=7, spread=1.0):
    rng = np.random.default_rng(seed)
    X, y = [], []
    sd = np.array([SD[k] for k in MODEL_FEATURES]) * spread
    for gid, proto in PROTOTYPES.items():
        m = n * (CONTROL_WEIGHT if gid == "control" else 1)
        X.append(rng.normal([proto[k] for k in MODEL_FEATURES], sd, (m, len(sd))))
        y += [gid] * m
    X = np.vstack(X)
    for k in NON_NEG:
        j = MODEL_FEATURES.index(k)
        X[:, j] = np.maximum(X[:, j], 0)
    return X, np.array(y)


# Độ mạnh điều chuẩn L2. scikit-learn < 1.10 gọi tham số này là C; từ 1.10 dùng alpha = 1/C và đánh dấu C là
# "deprecated" (gây FutureWarning). Hai cách viết cho cùng một mô hình nên chọn theo phiên bản đang cài.
C_REG = 0.5


def _make_classifier():
    if "alpha" in LogisticRegression().get_params():  # scikit-learn >= 1.10
        return LogisticRegression(alpha=1.0 / C_REG, max_iter=1000)
    return LogisticRegression(C=C_REG, max_iter=1000)


def train(X=None, y=None):
    if X is None:
        X, y = synth_dataset()
    return make_pipeline(StandardScaler(), _make_classifier()).fit(X, y)


def train_from_csv(path):
    """CSV có các cột MODEL_FEATURES và cột 'label' (control/down/turner/cdc/cleft/albino)."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    return train(np.array([[float(r[k]) for k in MODEL_FEATURES] for r in rows]),
                 np.array([r["label"] for r in rows]))


def demo_features(gid, intensity=1.0, seed=0, noise=0.4):
    """Sinh đặc trưng cho ảnh demo: nội suy từ đối chứng tới mẫu tham chiếu + nhiễu."""
    rng = np.random.default_rng(seed)
    f = {k: CONTROL[k] + intensity * (PROTOTYPES[gid][k] - CONTROL[k]) + rng.normal(0, SD_PERSON[k] * noise)
         for k in CONTROL}
    for k in NON_NEG:
        f[k] = max(f[k], 0.0)
    return f


def screen(model, feats, demo=False, reliability="tốt"):
    """Chấm điểm tương đồng.
    status: 'control' (đối chứng cao nhất) | 'unclear' (chưa đủ cơ sở) | 'leaning' (hơi nghiêng về 1 nhóm)
            | 'unreliable' (ảnh/phép đo không đủ điều kiện nên không so sánh).
    """
    scaler, clf = model[0], model[-1]
    f = dict(feats)
    skipped = {}
    if not demo:  # ảnh thật: sắc tố đặt về mức trung tính, bỏ các nhóm không đánh giá được từ ảnh mặt
        for k in PIGMENT:
            f[k] = CONTROL[k]
        skipped = dict(PHOTO_SKIP)
    x = scaler.transform([[f[k] for k in MODEL_FEATURES]])
    logit = clf.decision_function(x)[0] / TEMPERATURE
    classes = list(clf.classes_)
    keep = [i for i, c in enumerate(classes) if c not in skipped]
    p = np.exp(logit[keep] - logit[keep].max())
    p /= p.sum()
    probs = {classes[i]: float(v) for i, v in zip(keep, p)}
    refs = {c: v for c, v in probs.items() if c != "control"}
    best = max(refs, key=refs.get)
    margin = refs[best] - probs["control"]

    z = {k: (f[k] - CONTROL[k]) / SD[k] for k in MODEL_FEATURES}
    n_ext = sum(abs(v) > 4 for v in z.values())
    if reliability == "thấp" or n_ext >= 3:
        status = "unreliable"
    elif probs["control"] >= refs[best]:
        status = "control"
    elif margin < MARGIN_MIN:
        status = "unclear"
    else:
        status = "leaning"
    level = "thấp" if margin < LEVEL_CUTS[0] else "trung bình" if margin < LEVEL_CUTS[1] else "cao"
    if reliability == "trung bình" and level != "thấp":  # ảnh chưa lý tưởng -> hạ một bậc
        level = "thấp" if level == "trung bình" else "trung bình"

    contrib = (clf.coef_[classes.index(best)] - clf.coef_[classes.index("control")]) * x[0]
    contributions = [dict(feature=MODEL_FEATURES[i], value=f[MODEL_FEATURES[i]], control=CONTROL[MODEL_FEATURES[i]],
                          contrib=float(contrib[i]), z=z[MODEL_FEATURES[i]])
                     for i in np.argsort(-np.abs(contrib))[:4]]
    pool = [k for k in MODEL_FEATURES if demo or k not in PIGMENT]
    deviations = [dict(feature=k, value=f[k], control=CONTROL[k], z=z[k])
                  for k in sorted(pool, key=lambda k: -abs(z[k]))[:4]]
    warnings = [f"“{FEATURE_INFO[k]}” lệch rất xa mẫu đối chứng: kiểm tra lại ảnh (nghiêng đầu, che mặt, thiếu sáng)."
                for k in pool if abs(z[k]) > 4]
    return dict(probs=probs, skipped=skipped, best=best, status=status, level=level, margin=margin,
                contributions=contributions, deviations=deviations, warnings=warnings, n_extreme=n_ext)


def normal_baseline(model, demo=False, n=2000, seed=11):
    """"Mức nền": với n khuôn mặt bình thường mô phỏng (đối chứng, biến thiên SD tổng) thì % đối chứng thường gặp
    là bao nhiêu và % của từng nhóm khác thường chạm tới đâu (phân vị 90). Dùng cùng quy tắc với screen()."""
    rng = np.random.default_rng(seed)
    X = rng.normal([CONTROL[k] for k in MODEL_FEATURES], [SD[k] for k in MODEL_FEATURES], (n, len(MODEL_FEATURES)))
    for k in NON_NEG:
        X[:, MODEL_FEATURES.index(k)] = np.maximum(X[:, MODEL_FEATURES.index(k)], 0)
    skipped = {} if demo else PHOTO_SKIP
    if not demo:  # ảnh thật: sắc tố đặt về mức trung tính (giống screen)
        for k in PIGMENT:
            X[:, MODEL_FEATURES.index(k)] = CONTROL[k]
    scaler, clf = model[0], model[-1]
    classes = list(clf.classes_)
    keep = [i for i, c in enumerate(classes) if c not in skipped]
    lg = clf.decision_function(scaler.transform(X))[:, keep] / TEMPERATURE
    P = np.exp(lg - lg.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    names = [classes[i] for i in keep]
    return dict(control_median=float(np.median(P[:, names.index("control")])),
                control_p10=float(np.percentile(P[:, names.index("control")], 10)),
                other_p90={c: float(np.percentile(P[:, j], 90)) for j, c in enumerate(names) if c != "control"})
