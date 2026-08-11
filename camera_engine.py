# File: camera_engine.py

import threading
import time

import cv2

import config
from pose_models import PoseModelManager, PersonDetection

STATUS_COLOR = {
    "SITTING": (0, 255, 255),
    "BENDING": (0, 165, 255),
    "FALL": (0, 0, 255),
}
DEFAULT_COLOR = (0, 255, 0)
 

class PoseDetectionSystem:
    def __init__(self):
        # --- Pose model (YOLO26n-FB.pt) ---
        self.pose_manager = PoseModelManager()

        # --- Frame pipeline (2 thread) ---
        self.raw_frame = None
        self.raw_frame_lock = threading.Lock()
        self.current_frame = None
        self.processing_fps = 0.0

        self.camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self.process_thread = threading.Thread(target=self._process_loop, daemon=True)
        self.camera_thread.start()
        self.process_thread.start()

    # ==================================================================
    # Compatibility layer cho dashboard.py
    # ==================================================================
    @property
    def model_info(self) -> dict:
        return self.pose_manager.model_info

    def models_status(self) -> dict:
        return self.pose_manager.models_status()

    def switch_model(self, key: str) -> dict:
        """Đổi model AI đang xử lý. `pose_manager.switch_model()` đã tự
        khoá lock nên không ảnh hưởng tới `_process_loop` đang chạy song
        song ở thread khác — frame trong lúc đổi model sẽ tạm thời bị bỏ
        qua (xem `PoseModelManager.infer`) thay vì làm crash hệ thống."""
        return self.pose_manager.switch_model(key)

    # ==================================================================
    # Pose pipeline + vẽ frame
    # ==================================================================
    def process_frame(self, frame):
        detections = self.pose_manager.infer(frame)
        for det in detections:
            self._draw_detection(frame, det)
        return frame

    @staticmethod
    def _draw_detection(frame, det: PersonDetection) -> None:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        color = STATUS_COLOR.get(det.status, DEFAULT_COLOR)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        label = f"{det.status} {det.conf * 100:.0f}%"
        cv2.putText(frame, label, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    # ==================================================================
    # Threads: đọc camera / chạy AI
    # ==================================================================
    def _open_camera(self) -> cv2.VideoCapture:
        cap = cv2.VideoCapture(config.CAMERA_INDEX)
        # QUAN TRỌNG: nhiều webcam USB mặc định trả ảnh thô YUYV ở 720p,
        # băng thông USB không đủ nên driver tự hạ FPS -> nguyên nhân
        # "giật/lag" phổ biến nhất, không liên quan gì tới tốc độ AI. Ép
        # webcam nén sẵn bằng MJPG trước khi set độ phân giải/FPS.
        # Thứ tự set quan trọng: FOURCC trước, rồi mới tới WIDTH/HEIGHT/FPS,
        # BUFFERSIZE set sau cùng vì 1 số backend reset lại buffer mỗi khi
        # đổi định dạng/độ phân giải.
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAM_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAM_HEIGHT)
        cap.set(cv2.CAP_PROP_FPS, config.CAM_FPS)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _camera_loop(self):
        """Thread NÀY chỉ làm 1 việc: đọc camera càng nhanh càng tốt và
        luôn ghi đè vào self.raw_frame. Không chạy bất kỳ model AI nào ở
        đây, nên tốc độ đọc camera không bao giờ bị chậm lại bởi AI."""
        print(f"Bắt đầu luồng Camera chạy ngầm (Index: {config.CAMERA_INDEX})...")
        cap = self._open_camera()
        if not cap.isOpened():
            print("LỖI: Không thể kết nối webcam!")
            return

        actual_w = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        actual_h = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        actual_fps = cap.get(cv2.CAP_PROP_FPS)
        print(f"[INFO] Camera thực tế: {actual_w:.0f}x{actual_h:.0f} @ {actual_fps:.1f}fps "
              f"(yêu cầu: {config.CAM_WIDTH}x{config.CAM_HEIGHT} @ {config.CAM_FPS}fps)")

        while True:
            success, frame = cap.read()
            if not success:
                print(f"Mất kết nối webcam, thử lại sau {config.CAM_RECONNECT_DELAY}s...")
                cap.release()
                time.sleep(config.CAM_RECONNECT_DELAY)
                cap = self._open_camera()
                continue

            # Luôn ghi đè frame mới nhất, KHÔNG xếp hàng đợi -> nếu luồng
            # xử lý AI đang chậm, các frame cũ tự động bị bỏ qua thay vì bị
            # dồn lại, tránh hiện tượng giật/lag do "đuổi theo" quá khứ.
            with self.raw_frame_lock:
                self.raw_frame = frame

    def _process_loop(self):
        """Thread NÀY liên tục lấy frame mới nhất hiện có (raw_frame) và
        chạy model AI. Nếu xử lý chậm hơn tốc độ camera thì đơn giản là bỏ
        bớt frame, không ảnh hưởng tới việc camera có bị "đơ" hay không."""
        last_fps_time = time.monotonic()
        frame_count = 0

        while True:
            with self.raw_frame_lock:
                frame = None if self.raw_frame is None else self.raw_frame.copy()

            if frame is None:
                time.sleep(0.01)
                continue

            self.current_frame = self.process_frame(frame)

            frame_count += 1
            now = time.monotonic()
            if now - last_fps_time >= 1.0:
                self.processing_fps = frame_count / (now - last_fps_time)
                frame_count = 0
                last_fps_time = now


# --- Khởi tạo hệ thống trực tiếp tại đây ---
# Khi main.py import file này, hệ thống sẽ tự động bật camera.
system = PoseDetectionSystem()


def generate_frames():
    last_sent = None
    while True:
        frame = system.current_frame
        # Chỉ encode + gửi khi có frame MỚI (khác lần trước) thay vì ngủ
        # cố định rồi gửi lại frame cũ -> giảm độ trễ hiển thị và không
        # gửi trùng frame khi luồng xử lý đang chậm.
        if frame is not None and frame is not last_sent:
            last_sent = frame
            ret, buffer = cv2.imencode('.jpg', frame, [int(cv2.IMWRITE_JPEG_QUALITY), 100])
            if ret:
                yield (b'--frame\r\n'
                       b'Content-Type: image/jpeg\r\n\r\n' + buffer.tobytes() + b'\r\n')
        time.sleep(0.01)
