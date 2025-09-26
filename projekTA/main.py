
from ultralytics import YOLO
import cv2
import datetime
import os
import hashlib

def hash_crop(crop):
    """Hash sederhana dari isi bounding box."""
    return hashlib.md5(crop.tobytes()).hexdigest()

def deteksi_video(model_path='best.pt', video_path='uploads/vid.mp4', save_folder='uploads'):
    if not os.path.exists(model_path):
        return f"❌ Model tidak ditemukan: {model_path}"
    if not os.path.exists(video_path):
        return f"❌ Video tidak ditemukan: {video_path}"
    if not os.path.exists(save_folder):
        os.makedirs(save_folder)

    try:
        model = YOLO(model_path)
        cap = cv2.VideoCapture(video_path)

        if not cap.isOpened():
            return "❌ Gagal membuka video."

        names = ['Helm', 'Non-Helm', 'Plat Nomor']
        saved_hashes = set()
        saved_count = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = model.predict(source=frame, conf=0.4, verbose=False)
            boxes = results[0].boxes

            for box in boxes:
                cls_id = int(box.cls[0])
                label = names[cls_id]

                if label == 'Non-Helm':
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    crop = frame[y1:y2, x1:x2]
                    if crop.size == 0:
                        continue
                    crop_hash = hash_crop(crop)

                    if crop_hash not in saved_hashes:
                        filename = f"nonhelm_{crop_hash[:6]}_{datetime.datetime.now().strftime('%H%M%S')}.jpg"
                        filepath = os.path.join(save_folder, filename)
                        cv2.imwrite(filepath, frame)
                        saved_hashes.add(crop_hash)
                        saved_count += 1

        cap.release()

        if saved_count > 0:
            return f"✅ {saved_count} gambar pelanggaran disimpan ke folder '{save_folder}'."
        else:
            return "✅ Tidak ada pelanggaran helm yang terdeteksi."

    except Exception as e:
        return f"❌ Terjadi error: {str(e)}"
