from flask import (
    Flask, render_template, request, redirect, url_for,
    session, send_from_directory, flash, jsonify
)
from werkzeug.utils import secure_filename
import os
import datetime

from main_tracker import deteksi_dengan_tracking

app = Flask(__name__)
app.secret_key = 'rahasia123'  # ganti dengan secret key lebih aman

VIDEO_FOLDER = 'uploads'
IMAGE_FOLDER = os.path.join(app.static_folder, 'uploads')
os.makedirs(VIDEO_FOLDER, exist_ok=True)
os.makedirs(IMAGE_FOLDER, exist_ok=True)

ALLOWED_VIDEO_EXT = {'mp4', 'mov', 'mkv', 'avi'}

def allowed_video(filename: str) -> bool:
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXT


# ==============================
# ROUTES
# ==============================

@app.route('/')
def home():
    if 'username' not in session:
        return redirect(url_for('login'))

    files = []
    if os.path.exists(IMAGE_FOLDER):
        files = [f for f in os.listdir(IMAGE_FOLDER)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]

    return render_template('index.html', total_pelanggar=len(files))


@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        user = request.form.get('username', '')
        pwd  = request.form.get('password', '')
        if user == 'admin' and pwd == '123':
            session['username'] = user
            return redirect(url_for('home'))
        return render_template('login.html', error='Username atau password salah')
    return render_template('login.html')


@app.route('/logout')
def logout():
    session.pop('username', None)
    return redirect(url_for('login'))


@app.route('/upload', methods=['POST'])
def upload():
    if 'username' not in session:
        return redirect(url_for('login'))

    if 'video' not in request.files:
        flash("❌ Tidak ada file video.", "error")
        return redirect(url_for('home'))

    file = request.files['video']
    if not file or file.filename == '':
        flash("❌ Nama file kosong.", "error")
        return redirect(url_for('home'))

    if not allowed_video(file.filename):
        flash("❌ Format tidak didukung. Gunakan mp4/mov/mkv/avi.", "error")
        return redirect(url_for('home'))

    video_path = os.path.join(VIDEO_FOLDER, secure_filename('vid.mp4'))
    file.save(video_path)

    try:
        hasil, saved_files = deteksi_dengan_tracking(
            model_path='best.pt',
            video_path=video_path,
            save_folder=IMAGE_FOLDER,
            conf=0.3,
            return_files=True
        )
        flash(hasil, "ok")
    except Exception as e:
        flash(f"❌ Gagal memproses: {e}", "error")

    return redirect(url_for('home'))


@app.route('/data-gambar')
def data_gambar():
    if 'username' not in session:
        return redirect(url_for('login'))

    files = []
    if os.path.exists(IMAGE_FOLDER):
        files = [f for f in os.listdir(IMAGE_FOLDER)
                 if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
        files.sort(reverse=True)
    return render_template('data_gambar.html', files=files)


@app.route('/data-gambar/<path:fname>')
def data_gambar_detail(fname):
    if 'username' not in session:
        return redirect(url_for('login'))
    full_path = os.path.join(IMAGE_FOLDER, fname)
    if not os.path.exists(full_path):
        return "❌ File tidak ditemukan", 404
    return render_template('image_detail.html', fname=fname)


@app.route('/download/<path:fname>')
def download_file(fname):
    if 'username' not in session:
        return redirect(url_for('login'))
    full_path = os.path.join(IMAGE_FOLDER, fname)
    if not os.path.exists(full_path):
        return "❌ File tidak ditemukan", 404
    return send_from_directory(IMAGE_FOLDER, fname, as_attachment=True)


# ==============================
# Fitur hapus foto
# ==============================

@app.route('/hapus/<path:fname>', methods=['POST'])
def hapus_file(fname):
    if 'username' not in session:
        return redirect(url_for('login'))
    full_path = os.path.join(IMAGE_FOLDER, fname)
    if os.path.exists(full_path):
        os.remove(full_path)
        flash(f"✅ {fname} berhasil dihapus.", "ok")
    else:
        flash("❌ File tidak ditemukan.", "error")
    return redirect(url_for('data_gambar'))


@app.route('/hapus-semua', methods=['POST'])
def hapus_semua():
    if 'username' not in session:
        return redirect(url_for('login'))
    count = 0
    if os.path.exists(IMAGE_FOLDER):
        for f in os.listdir(IMAGE_FOLDER):
            if f.lower().endswith(('.jpg', '.jpeg', '.png')):
                try:
                    os.remove(os.path.join(IMAGE_FOLDER, f))
                    count += 1
                except:
                    pass
    flash(f"✅ {count} file berhasil dihapus.", "ok")
    return redirect(url_for('data_gambar'))


if __name__ == '__main__':
    print("✅ Server berjalan di http://127.0.0.1:5000")
    app.run(debug=True)
