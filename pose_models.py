# File: pose_models.py


from __future__ import annotations

import os
import threading
import time
from typing import List, Tuple

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.engine.results import Boxes

import config
from tracking import DETECTION_CONFIDENCE_FLOOR, PersonDetection, PersonTracker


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


class CustomPoseModel:
    """Đọc khung và nhãn tư thế từ model trong `config.MODEL_REGISTRY`."""

    model_type = "custom"

    def __init__(self, model_path: str, imgsz: int, iou: float, label_map: dict):
        self.model_path = model_path
        self.imgsz = imgsz
        self.iou = iou
        self.person_tracker = PersonTracker()
        if not os.path.exists(model_path):
            print(f"[WARN] CustomPoseModel: model path không tồn tại: {model_path}")
        print(f"[INFO] Đang load model: {model_path}")
        # task="pose" chỉ định rõ ràng, KHÔNG để ultralytics tự đoán: khi
        # export sang OpenVINO, ultralytics có thể đọc sai task từ metadata
        # và mặc định "assuming task=detect", khiến việc parse output sai
        # hoàn toàn (class index vô nghĩa vì LABEL_MAP chỉ có 3 nhãn).
        self.model = YOLO(model_path, task="pose")
        self.device, self.half = pick_device(model_path)
        self.quantize = 16 if self.half else 32
        self._warm_up()
        self.labels = {
            index: label_map.get(name, name.upper())
            for index, name in self.model.names.items()
        }
        print(f"[INFO] Model sẵn sàng. device={self.device} half={self.half}")

    def _warm_up(self):
        dummy = np.zeros((self.imgsz, self.imgsz, 3), dtype=np.uint8)
        self.model(dummy, imgsz=self.imgsz, device=self.device,
                    quantize=self.quantize, verbose=False)

    def infer(self, frame: np.ndarray, thresholds: dict, timestamp: float) -> List[PersonDetection]:
        results = self.model(
            source=frame, conf=DETECTION_CONFIDENCE_FLOOR, iou=self.iou, imgsz=self.imgsz,
            device=self.device, quantize=self.quantize, verbose=False,
        )
        boxes = results[0].boxes if results else None
        observations = (
            boxes.cpu().numpy() if boxes is not None
            else Boxes(np.empty((0, 6), dtype=np.float32), frame.shape[:2])
        )
        return self.person_tracker.update(observations, timestamp, self.labels, thresholds)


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
        self.confidence_thresholds = {}
        self.active_key = config.DEFAULT_MODEL_KEY
        self.model = self._load_model(self.active_key)

    def _load_model(self, key: str) -> CustomPoseModel:
        cfg = config.MODEL_REGISTRY[key]
        model = CustomPoseModel(
            model_path=cfg["path"], imgsz=cfg["imgsz"], iou=cfg["iou"],
            label_map=cfg["label_map"],
        )
        default = round(100 * cfg["conf"])
        default = max(config.MIN_CONFIDENCE_PERCENT, min(config.MAX_CONFIDENCE_PERCENT, default))
        previous = self.confidence_thresholds.get(key, {})
        self.confidence_thresholds[key] = {
            label: previous.get(label, default) for label in model.labels.values()
        }
        return model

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
            confidence = self.confidence_thresholds[active_key].copy()
        return {
            "active": active_key,
            "confidence_thresholds": confidence,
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

    def set_confidence_threshold(self, key: str, label: str, percent: int) -> None:
        if not isinstance(key, str) or key not in config.MODEL_REGISTRY:
            raise ValueError("Model không hợp lệ.")
        if type(percent) is not int or not config.MIN_CONFIDENCE_PERCENT <= percent <= config.MAX_CONFIDENCE_PERCENT:
            raise ValueError(f"Confidence phải là số nguyên từ {config.MIN_CONFIDENCE_PERCENT} đến {config.MAX_CONFIDENCE_PERCENT}%.")
        with self._lock:
            thresholds = self.confidence_thresholds.get(key, {})
            if not isinstance(label, str) or label not in thresholds:
                raise ValueError("Nhãn trạng thái không có trong model này.")
            thresholds[label] = percent

    def reset_tracking(self) -> None:
        with self._lock:
            if self.model is not None:
                self.model.person_tracker.reset()

    def infer(self, frame: np.ndarray, timestamp: float | None = None) -> List[PersonDetection]:
        if timestamp is None:
            timestamp = time.monotonic()
        with self._lock:
            if self.model is None:
                return []
            thresholds = {
                label: percent / 100
                for label, percent in self.confidence_thresholds[self.active_key].items()
            }
            return self.model.infer(frame, thresholds, timestamp)
