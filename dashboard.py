from flask import render_template, Response, jsonify, request

import config


def _model_status_payload(system):
    """Tổng hợp trạng thái model hiện tại từ đối tượng `system` (đọc trực
    tiếp thuộc tính mỗi lần gọi, để Dashboard luôn thấy dữ liệu mới nhất)."""
    return {
        "models": system.model_info,
        "models_status": system.models_status(),
    }


def register_dashboard_routes(app, generate_frames, system):
    """
    Đăng ký các API/Route cho Dashboard giám sát hệ thống.

    `system` là đối tượng PoseDetectionSystem (camera_engine.system) — truyền
    thẳng đối tượng thay vì snapshot dữ liệu riêng lẻ, để mọi route luôn đọc
    được trạng thái mới nhất (bao gồm model info).
    """

    @app.route("/")
    def index():
        """Render giao diện Web chính của Dashboard."""
        return render_template(
            "dashboard.html",
            min_confidence=config.MIN_CONFIDENCE_PERCENT,
            max_confidence=config.MAX_CONFIDENCE_PERCENT,
        )

    @app.route("/video_feed")
    def video_feed():
        """Cung cấp luồng stream video MJPEG liên tục từ Camera."""
        return Response(
            generate_frames(),
            mimetype="multipart/x-mixed-replace; boundary=frame"
        )

    @app.route("/status")
    def status():
        """API trả về trạng thái model hiện tại dưới dạng JSON cho Ajax/Fetch."""
        return jsonify(
            model_status=_model_status_payload(system),
        )

    @app.route("/models_status")
    def models_status():
        """API riêng cho ô 'Model AI đang xử lý' trên Dashboard: liệt kê
        model hiện tại và trạng thái active của nó."""
        return jsonify(system.models_status())

    @app.post("/confidence")
    def set_confidence():
        data = request.get_json(silent=True)
        if not isinstance(data, dict):
            return jsonify(success=False, error="Dữ liệu confidence không hợp lệ."), 400
        try:
            system.set_confidence_threshold(data.get("model"), data.get("label"), data.get("percent"))
        except ValueError as exc:
            return jsonify(success=False, error=str(exc)), 400
        return jsonify(success=True)

    @app.route("/switch_model", methods=["POST"])
    def switch_model():
        """API để Dashboard đổi model AI đang xử lý.

        Body JSON: {"model": "<key trong config.MODEL_REGISTRY>"}.
        Việc đổi model chạy đồng bộ (blocking) ngay trong request này —
        unload model cũ + load model mới có thể mất vài giây, nên
        Dashboard nên hiện trạng thái "đang đổi model..." trong lúc chờ.
        """
        data = request.get_json(silent=True) or {}
        key = data.get("model")
        if not key:
            return jsonify(success=False, error="Thiếu tham số 'model'"), 400
        try:
            system.switch_model(key)
        except ValueError as exc:
            # key không tồn tại trong MODEL_REGISTRY
            return jsonify(success=False, error=str(exc)), 400
        except Exception as exc:
            # Lỗi load model (vd sai path YOLO26n-FB.pt/YOLOv8n-FB.pt) — hệ thống
            # đã tự khôi phục lại model cũ bên trong PoseModelManager.
            return jsonify(success=False, error=f"Lỗi khi đổi model: {exc}"), 500
        return jsonify(success=True, model_status=_model_status_payload(system))
