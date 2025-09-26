# main_tracker.py
from ultralytics import YOLO
import cv2
import os
import time
import datetime
from typing import List, Tuple, Dict


# =========================
# Konfigurasi default
# =========================
CONF_NONHELM = 0.60      # ambang Non-Helm (lebih tinggi = lebih ketat)
CONF_HELM    = 0.50      # ambang Helm
IOU_SUPPRESS = 0.40      # jika Non-Helm overlap Helm >= nilai ini & conf_helm >= conf_nonhelm - MARGIN → buang
MARGIN       = 0.00      # toleransi kecil untuk membandingkan conf helm vs non-helm
PERSIST_FR   = 4         # butuh bertahan minimal N frame sebelum disimpan
MAX_MISS_FR  = 8         # hapus track bila tidak terlihat > N frame
IMG_SIZE     = 768       # imgsz YOLO, bantu objek kecil
SAVE_PREFIX  = "nonhelm" # prefix nama file hasil


# =========================
# Utilitas
# =========================
def iou_xyxy(a, b) -> float:
    """IoU antara dua bbox (x1,y1,x2,y2)."""
    xA = max(a[0], b[0]); yA = max(a[1], b[1])
    xB = min(a[2], b[2]); yB = min(a[3], b[3])
    inter = max(0, xB - xA) * max(0, yB - yA)
    if inter <= 0:
        return 0.0
    areaA = max(0, a[2]-a[0]) * max(0, a[3]-a[1])
    areaB = max(0, b[2]-b[0]) * max(0, b[3]-b[1])
    return inter / float(areaA + areaB - inter + 1e-6)


def clamp_bbox(b, w, h):
    x1, y1, x2, y2 = b
    x1 = max(0, min(int(x1), w-1))
    y1 = max(0, min(int(y1), h-1))
    x2 = max(0, min(int(x2), w-1))
    y2 = max(0, min(int(y2), h-1))
    if x2 <= x1: x2 = min(w-1, x1+1)
    if y2 <= y1: y2 = min(h-1, y1+1)
    return (x1, y1, x2, y2)


# =========================
# Tracker sederhana (IoU)
# =========================
class SimpleTracker:
    """
    Tracker ringan berbasis IoU antar-frame.
    - Membuat ID baru untuk bbox yang tidak cocok IoU dengan track sebelumnya.
    - Track disimpan jika muncul berturut-turut >= PERSIST_FR frame.
    """
    def __init__(self, persist_frames=PERSIST_FR, max_miss=MAX_MISS_FR, iou_match=0.3):
        self.tracks: Dict[int, dict] = {}
        self.next_id = 1
        self.persist_frames = persist_frames
        self.max_miss = max_miss
        self.iou_match = iou_match
        self.frame_idx = 0

    def update(self, detections: List[Tuple[Tuple[int,int,int,int], float]]):
        """
        detections: list of (bbox, conf)
        Return: list of track dicts yang aktif: {id, bbox, conf, frames, saved}
        """
        self.frame_idx += 1
        used = set()
        # Cocokkan ke track lama
        for tid, tr in list(self.tracks.items()):
            tr['miss'] += 1

        for bbox, conf in detections:
            # cari track dengan IoU terbesar di atas ambang
            best_tid, best_iou = None, 0.0
            for tid, tr in self.tracks.items():
                iou = iou_xyxy(bbox, tr['bbox'])
                if iou > best_iou and iou >= self.iou_match and tid not in used:
                    best_iou = iou
                    best_tid = tid
            if best_tid is not None:
                # perbarui track
                tr = self.tracks[best_tid]
                tr['bbox'] = bbox
                tr['conf'] = max(tr['conf'], conf)
                tr['last_frame'] = self.frame_idx
                tr['miss'] = 0
                tr['frames'] += 1
                used.add(best_tid)
            else:
                # buat track baru
                self.tracks[self.next_id] = {
                    'id': self.next_id,
                    'bbox': bbox,
                    'conf': conf,
                    'first_frame': self.frame_idx,
                    'last_frame': self.frame_idx,
                    'frames': 1,
                    'miss': 0,
                    'saved': False
                }
                used.add(self.next_id)
                self.next_id += 1

        # buang track yang lama tidak terlihat
        to_del = [tid for tid, tr in self.tracks.items() if tr['miss'] > self.max_miss]
        for tid in to_del:
            self.tracks.pop(tid, None)

        # kembalikan daftar track aktif
        return list(self.tracks.values())

    def eligible_to_save(self, tr) -> bool:
        return (not tr.get('saved', False)) and (tr['frames'] >= self.persist_frames)


# =========================
# Fungsi utama dipanggil Flask
# =========================
def deteksi_dengan_tracking(
    model_path: str,
    video_path: str,
    save_folder: str,
    conf: float = 0.3,          # ambang global minimal untuk prediksi awal
    return_files: bool = True,
    imgsz: int = IMG_SIZE,
) -> Tuple[str, List[str]]:
    """
    Jalankan deteksi + tracking Non-Helm dari video.
    Simpan 1 foto per pelanggar (ketika persist >= PERSIST_FR).
    """
    if not os.path.exists(video_path):
        return ("❌ Video tidak ditemukan.", []) if return_files else "❌ Video tidak ditemukan."

    os.makedirs(save_folder, exist_ok=True)

    # Load model & nama kelas dari model (hindari salah urutan)
    model = YOLO(model_path)
    names = model.names  # dict: {id: 'class'}
    # Temukan ID kelas
    HELM_ID = None
    NONH_ID = None
    for k, v in names.items():
        name = str(v).lower()
        if name in ('helm', 'helmet'):
            HELM_ID = int(k)
        if name in ('non-helm', 'non_helm', 'nonhelm', 'no-helmet', 'no_helmet', 'nohelmet'):
            NONH_ID = int(k)
    # fallback jika tidak ketemu
    if HELM_ID is None or NONH_ID is None:
        # asumsikan urutan 0:Helm, 1:Non-Helm
        HELM_ID = 0 if HELM_ID is None else HELM_ID
        NONH_ID = 1 if NONH_ID is None else NONH_ID

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return ("❌ Gagal membuka video.", []) if return_files else "❌ Gagal membuka video."

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25

    tracker = SimpleTracker(persist_frames=PERSIST_FR, max_miss=MAX_MISS_FR, iou_match=0.3)
    saved_files: List[str] = []
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    start_t = time.time()

    min_conf_for_model = min(conf, CONF_HELM, CONF_NONHELM)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Inference
        res = model.predict(source=frame, conf=min_conf_for_model, imgsz=imgsz, verbose=False)
        boxes = res[0].boxes

        helmets = []
        nonhelm = []

        # Kumpulkan helm & non-helm
        for b in boxes:
            cls_id = int(b.cls[0])
            score  = float(b.conf[0])
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            bb = clamp_bbox((x1, y1, x2, y2), w, h)

            if cls_id == HELM_ID and score >= CONF_HELM:
                helmets.append({'bbox': bb, 'conf': score})

            elif cls_id == NONH_ID and score >= CONF_NONHELM:
                nonhelm.append({'bbox': bb, 'conf': score})

        # Filter Non-Helm yang overlap dengan Helm percaya diri
        filtered = []
        for nh in nonhelm:
            keep = True
            for hh in helmets:
                if iou_xyxy(nh['bbox'], hh['bbox']) >= IOU_SUPPRESS and (hh['conf'] >= nh['conf'] - MARGIN):
                    keep = False
                    break
            if keep:
                filtered.append(nh)

        # Update tracker dengan bbox Non-Helm yang lolos filter
        dets = [(d['bbox'], d['conf']) for d in filtered]
        active_tracks = tracker.update(dets)

        # Simpan 1x per pelanggar setelah persist
        for tr in active_tracks:
            if tracker.eligible_to_save(tr):
                x1, y1, x2, y2 = tr['bbox']
                crop = frame[y1:y2, x1:x2]
                if crop.size > 0:
                    ts = datetime.datetime.now().strftime('%Y%m%d_%H%M%S')
                    fname = f"{SAVE_PREFIX}_{ts}_{tr['id']}.jpg"
                    fpath = os.path.join(save_folder, fname)
                    cv2.imwrite(fpath, crop)
                    tr['saved'] = True
                    saved_files.append(fname)

        # (Opsional) jika ingin melihat progress di terminal:
        # print(f"Frame {int(cap.get(cv2.CAP_PROP_POS_FRAMES))}/{total_frames} | "
        #       f"nonhelm: {len(filtered)} | saved_total: {len(saved_files)}")

    cap.release()
    dur = time.time() - start_t

    if return_files:
        if saved_files:
            msg = f"✅ Selesai. Tersimpan {len(saved_files)} pelanggar dalam {dur:.1f}s."
        else:
            msg = "✅ Selesai. Tidak ada pelanggar yang disimpan."
        return msg, saved_files
    else:
        return "✅ Selesai."
