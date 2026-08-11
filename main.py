# File: main.py
from flask import Flask

# Import Dashboard và Động cơ Camera đã được module hóa
from dashboard import register_dashboard_routes
from camera_engine import system, generate_frames

# Khởi tạo Web Server
app = Flask(__name__)

# Đăng ký các giao diện web, truyền dữ liệu từ AI sang Web
register_dashboard_routes(
    app=app,
    generate_frames=generate_frames,
    system=system,
)

if __name__ == "__main__":
    print("Đang khởi động hệ thống Giám sát An ninh...")
    app.run(host="0.0.0.0", port=5000, threaded=True)
