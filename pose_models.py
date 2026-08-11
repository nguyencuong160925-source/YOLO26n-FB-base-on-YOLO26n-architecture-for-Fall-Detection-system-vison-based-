# File: pose_models.py


from __future__ import annotations

import os
import threading
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import torch
from ultralytics import YOLO

import config


def pick_device(model_path: str) -> Tuple[str, bool]:
    """Chọn device chạy inference cho model tại `model_path`.
    Trả về (device, half) — half chỉ bật khi device là "cuda".
    - INFERENCE_DEVICE env override nếu có.
    - CUDA nếu máy có GPU NVIDIA.
    - "intel:cpu" nếu model_path là thư mục export OpenVINO
      (*_openvino_model), phù hợp máy chỉ có GPU tích hợp Intel.
    - Mặc định "cpu".
    """
    override = config.INFERENCE_DEVICE_OVERRIDE
    if override:
        return override, override == "cuda"
    if torch.cuda.is_available():
        return "cuda", True
    normalized = model_path.rstrip("/\\")
    if os.path.isdir(model_path) and normalized.endswith("_openvino_model"):
        return "intel:cpu", False
    return "cpu", False


@dataclass
class PersonDetection:
    """Kết quả phân loại 1 người trong frame."""
    bbox: Tuple[float, float, float, float]
    status: str
    conf: float
    # YOLO26n-FB.pt không xuất keypoint -> luôn None; camera_engine tự fallback
    # dùng tâm bbox để theo dõi bất động (immobile).
    keypoints: Optional[np.ndarray] = None


class CustomPoseModel:
    """Class dùng chung cho mọi model trong `config.MODEL_REGISTRY` - model
    tự trả thẳng nhãn lớp (fall/sitting/standing), KHÔNG dùng 17 keypoint."""

    model_type = "custom"

    def __init__(self, model_path: str, imgsz: int, iou: float, conf: float,
                 label_map: dict):
        self.model_path = model_path
        self.imgsz = imgsz
        self.iou = iou
        self.conf = conf
        self.label_map = label_map
        if not os.path.exists(model_path):
            print(f"[WARN] CustomPoseModel: model path không tồn tại: {model_path}")
        print(f"[INFO] Đang load model (YOLO26n-FB.pt): {model_path}")
        # task="pose" chỉ định rõ ràng, KHÔNG để ultralytics tự đoán: khi
        # export sang OpenVINO, ultralytics có thể đọc sai task từ metadata
        # và mặc định "assuming task=detect", khiến việc parse output sai
        # hoàn toàn (class index vô nghĩa vì LABEL_MAP chỉ có 3 nhãn).
        self.model = YOLO(model_path, task="pose")
        self.device, self.half = pick_device(model_path)
        self.quantize = 16 if self.half else 32
        self._warm_up()
        print(f"[INFO] Model sẵn sàng. device={self.device} half={self.half}")

    def _warm_up(self):
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.model(dummy, imgsz=self.imgsz, device=self.device,
                    quantize=self.quantize, verbose=False)

    def infer(self, frame: np.ndarray) -> List[PersonDetection]:
        results = self.model(
            source=frame, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            device=self.device, quantize=self.quantize, verbose=False,
        )
        detections: List[PersonDetection] = []
        if not results or results[0].boxes is None or len(results[0].boxes) == 0:
            return detections

        boxes_xyxy = results[0].boxes.xyxy.cpu().numpy()
        confs = results[0].boxes.conf.cpu().numpy()
        classes = results[0].boxes.cls.cpu().numpy().astype(int)

        for box, conf_val, cls_idx in zip(boxes_xyxy, confs, classes):
            cls_name = self.model.names[cls_idx]
            # Không fallback "UNKNOWN": nếu tên class không có trong
            # label_map của model, vẫn hiện thẳng tên class gốc mà model
            # trả về (viết hoa) thay vì che bằng UNKNOWN.
            status = self.label_map.get(cls_name, cls_name.upper())
            detections.append(PersonDetection(
                bbox=tuple(box), status=status, conf=float(conf_val), keypoints=None,
            ))
        return detections


class PoseModelManager:
    """Quản lý model ĐANG ACTIVE trong số các model khai báo ở
    `config.MODEL_REGISTRY`. Chỉ 1 model được load vào bộ nhớ tại 1 thời
    điểm. `switch_model()` unload model cũ TRƯỚC rồi mới load model mới
    (ưu tiên tiết kiệm RAM/VRAM hơn tốc độ chuyển đổi).

    Dùng `self._lock` để `infer()` (gọi liên tục từ thread xử lý AI trong
    camera_engine) và `switch_model()` (gọi từ thread xử lý request HTTP
    của Flask khi người dùng đổi model trên Dashboard) không bao giờ đụng
    vào `self.model` cùng lúc.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self.active_key = config.DEFAULT_MODEL_KEY
        self.model = self._load_model(self.active_key)

    @staticmethod
    def _load_model(key: str) -> CustomPoseModel:
        cfg = config.MODEL_REGISTRY[key]
        return CustomPoseModel(
            model_path=cfg["path"], imgsz=cfg["imgsz"], iou=cfg["iou"],
            conf=cfg["conf"], label_map=cfg["label_map"],
        )

    @property
    def model_path(self) -> str:
        return self.model.model_path

    @property
    def model_info(self) -> dict:
        with self._lock:
            return {
                "pose_model": os.path.basename(self.model_path),
                "pose_model_path": self.model_path,
                "pose_model_type": self.model.model_type,
                "pose_model_key": self.active_key,
            }

    def models_status(self) -> dict:
        """Trả về danh sách TẤT CẢ model khai báo trong registry (kèm cờ
        active) để Dashboard vẽ dropdown chọn model."""
        with self._lock:
            active_key = self.active_key
        return {
            "active": active_key,
            "models": [
                {
                    "key": key,
                    "name": os.path.basename(cfg["path"]),
                    "role": cfg["label"],
                    "active": key == active_key,
                }
                for key, cfg in config.MODEL_REGISTRY.items()
            ],
        }

    def switch_model(self, key: str) -> dict:
        """Đổi sang model `key`. Unload model đang active trước, sau đó
        mới load model mới. Nếu load model mới lỗi (vd sai path), tự động
        load lại model cũ để hệ thống không bị "treo" không có model nào."""
        if key not in config.MODEL_REGISTRY:
            raise ValueError(
                f"Model '{key}' không tồn tại (các key hợp lệ: "
                f"{list(config.MODEL_REGISTRY.keys())})"
            )
        with self._lock:
            if key == self.active_key:
                return self.model_info

            old_key = self.active_key
            print(f"[INFO] Đang chuyển model: {old_key} -> {key}")

            # 1) Unload model cũ TRƯỚC để giải phóng RAM/VRAM.
            self.model = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            # 2) Load model mới. Nếu lỗi, cố gắng khôi phục lại model cũ
            #    thay vì để hệ thống chạy mà không có model nào.
            try:
                self.model = self._load_model(key)
                self.active_key = key
            except Exception as exc:
                print(f"[LỖI] Không load được model '{key}': {exc}. "
                      f"Khôi phục lại model cũ '{old_key}'...")
                self.model = self._load_model(old_key)
                self.active_key = old_key
                raise

            print(f"[INFO] Đã chuyển sang model: {key}")
            return self.model_info

    def infer(self, frame: np.ndarray) -> List[PersonDetection]:
        with self._lock:
            model = self.model
        if model is None:
            # Đang trong lúc chuyển model (khoảng vài giây) -> bỏ qua frame.
            return []
        return model.infer(frame)
