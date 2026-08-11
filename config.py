# File: config.py

import os

# Nạp file .env nếu có (không bắt buộc phải cài python-dotenv; nếu chưa
# cài thì bỏ qua và chỉ dùng biến môi trường hệ thống như trước).
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def _abs_path(path: str) -> str:
    return path if os.path.isabs(path) else os.path.join(BASE_DIR, path)


# =====================================================================
# CAMERA
# =====================================================================
CAMERA_INDEX = int(os.getenv("CAMERA_INDEX", "0"))
CAM_WIDTH = int(os.getenv("CAM_WIDTH", "1280"))
CAM_HEIGHT = int(os.getenv("CAM_HEIGHT", "720"))
CAM_FPS = int(os.getenv("CAM_FPS", "30"))
CAM_RECONNECT_DELAY = float(os.getenv("CAM_RECONNECT_DELAY", "2"))

# =====================================================================
# POSE MODEL - hệ thống hỗ trợ NHIỀU model, chọn qua Dashboard, nhưng chỉ
# 1 model được load vào bộ nhớ tại 1 thời điểm (đổi model = unload model
# cũ rồi load model mới, tốn vài giây nhưng đỡ tốn RAM/VRAM).
#
# Cả 2 model đều tự trả thẳng NHÃN LỚP (fall/sitting/standing) ở đầu ra
# detect, KHÔNG dùng 17 keypoint COCO.
# =====================================================================

# ---- Model 1: YOLO26n-FB.pt (train dựa trên YOLO26) ----
CUSTOM_MODEL_PATH = _abs_path(os.getenv("CUSTOM_MODEL_PATH", "models/YOLO26n-FB.pt"))
CUSTOM_MODEL_IMGSZ = int(os.getenv("CUSTOM_MODEL_IMGSZ", "640"))
CUSTOM_MODEL_IOU = float(os.getenv("CUSTOM_MODEL_IOU", "0.45"))
CUSTOM_MODEL_CONF = float(os.getenv("CUSTOM_MODEL_CONF", "0.35"))
CUSTOM_MODEL_LABEL_MAP = {"fall": "FALL", "sitting": "SITTING", "standing": "STANDING"}

# ---- Model 2: YOLOv8n-FB.pt ----
FB_MODEL_PATH = _abs_path(os.getenv("FB_MODEL_PATH", "models/YOLOv8n-FB.pt"))
FB_MODEL_IMGSZ = int(os.getenv("FB_MODEL_IMGSZ", "640"))
FB_MODEL_IOU = float(os.getenv("FB_MODEL_IOU", "0.45"))
FB_MODEL_CONF = float(os.getenv("FB_MODEL_CONF", "0.35"))
# TODO: chỉnh lại nếu nhãn gốc của YOLOv8n-FB khác với YOLO26n-FB.pt
FB_MODEL_LABEL_MAP = {"fall": "FALL", "sitting": "SITTING", "standing": "STANDING"}

# ---- Registry: key dùng để chọn model qua API /switch_model ----
MODEL_REGISTRY = {
    "YOLO26n-FB": {
        "label": "YOLO26n-FB.pt (YOLO26)",
        "path": CUSTOM_MODEL_PATH,
        "imgsz": CUSTOM_MODEL_IMGSZ,
        "iou": CUSTOM_MODEL_IOU,
        "conf": CUSTOM_MODEL_CONF,
        "label_map": CUSTOM_MODEL_LABEL_MAP,
    },
    "YOLOv8n-FB": {
        "label": "YOLOv8n-FB.pt (YOLOv8)",
        "path": FB_MODEL_PATH,
        "imgsz": FB_MODEL_IMGSZ,
        "iou": FB_MODEL_IOU,
        "conf": FB_MODEL_CONF,
        "label_map": FB_MODEL_LABEL_MAP,
    },
}

# Model được load đầu tiên khi hệ thống khởi động
DEFAULT_MODEL_KEY = os.getenv("DEFAULT_MODEL_KEY", "YOLO26n-FB")
if DEFAULT_MODEL_KEY not in MODEL_REGISTRY:
    raise ValueError(
        f"DEFAULT_MODEL_KEY='{DEFAULT_MODEL_KEY}' không tồn tại trong MODEL_REGISTRY "
        f"(các key hợp lệ: {list(MODEL_REGISTRY.keys())})"
    )

# =====================================================================
# INFERENCE DEVICE
# =====================================================================
INFERENCE_DEVICE_OVERRIDE = os.getenv("INFERENCE_DEVICE")  # vd cuda/cpu/intel:cpu/intel:gpu
