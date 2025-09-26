from flask import Flask, render_template, Response, redirect, url_for, session
import cv2
from ultralytics import YOLO
import os

app = Flask(__name__)
app.secret_key = "rahasia"  # ganti sesuai kebutuhan

# Load YOLO model
model = YOLO("best.pt")

# Ganti sesuai kamera:
# 0 = USB Camera, atau "http://192.168.1.101:8080/video" untuk kamera HP
camera_url = 0
cap = cv2.VideoCapture(camera_url)

# Folder upload untuk data gambar
UPLOAD_FOLDER = os.path.join("static", "uploads")
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def generate_frames():
    while True:
        success, frame = cap.read()
        if not success:
            break
        else:
            # Jalankan YOLO
            results = model.predict(frame, verbose=False)
            frame = results[0].plot()

            # Encode ke JPEG
            ret, buffer = cv2.imencode('.jpg', frame)
            frame = buffer.tobytes()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/live')
def live():
    return render_template('live.html')

@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/data_gambar')
def data_gambar():
    files = os.listdir(UPLOAD_FOLDER)
    return render_template('data_gambar.html', files=files)

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
