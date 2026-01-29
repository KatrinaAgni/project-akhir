from flask import Flask, render_template, request, url_for
import os
import subprocess
import time
from detector import process_video

app = Flask(__name__)

# Konfigurasi Path
BASE_DIR = os.path.abspath(os.path.dirname(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "static/uploads")
RESULT_DIR = os.path.join(BASE_DIR, "static/results")

# Buat folder jika belum ada
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload():
    if 'video' not in request.files:
        return "No video uploaded", 400
        
    video = request.files["video"]
    if video.filename == '':
        return "No filename", 400

    # Simpan file asli
    input_filename = "input_" + str(int(time.time())) + ".mp4"
    input_path = os.path.join(UPLOAD_DIR, input_filename)
    video.save(input_path)

    # Path untuk output sementara (dari OpenCV) dan final (untuk Browser)
    temp_output = os.path.join(RESULT_DIR, "temp_output.mp4")
    final_output_name = "final_" + str(int(time.time())) + ".mp4"
    final_output_path = os.path.join(RESULT_DIR, final_output_name)

    # 1. Jalankan Deteksi (Video ditulis ke temp_output)
    total_violations, _ = process_video(input_path, temp_output)

    # 2. KONVERSI VIDEO UNTUK BROWSER (Fix Codec Issue)
    # Kita ubah output OpenCV (mp4v) menjadi H.264 (libx264) + AAC Audio (optional)
    # -y: overwrite, -an: remove audio (opsional, biar tidak error jika input gak ada suara)
    subprocess.run([
        "ffmpeg", "-y",
        "-i", temp_output,
        "-vcodec", "libx264",
        "-acodec", "aac", 
        "-f", "mp4",
        final_output_path
    ], check=True)

    # Hapus file input dan temp jika mau hemat space
    if os.path.exists(temp_output):
        os.remove(temp_output)

    return render_template(
        "result.html",
        total=total_violations,
        video_filename=final_output_name 
    )

if __name__ == "__main__":
    app.run(debug=True)