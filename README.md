# FaceID Studio — MediaPipe Face Recognition & Attendance

Aplikasi pengenalan wajah (*face recognition*) dan pencatatan presensi otomatis berbasis **MediaPipe FaceLandmarker** dengan dukungan multi-sumber input video:
1. **Webcam Lokal** (langsung via browser WebRTC)
2. **HTTP MJPEG Stream** (misalnya dari server `CamStream Node` `/video_feed`)
3. **RTSP Stream** (otomatis diterjemahkan melalui proxy FastAPI `/video_feed?rtsp=...` agar bebas hambatan CORS dan kompatibel dengan browser)

## Struktur Folder

```text
faceid-presensi-studio/
├── app.py                  # FastAPI server & RTSP-to-MJPEG proxy
├── templates/
│   └── index.html          # UI Dashboard (MediaPipe FaceLandmarker + Presensi)
├── requirements.txt        # Dependensi Python
├── Dockerfile              # Image Docker siap deploy
├── docker-compose.yml      # Konfigurasi container
├── .gitignore              # Git ignore
└── README.md               # Dokumentasi
```

## Cara Menjalankan di Lokal (IDE / AGY)

```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

Buka `http://localhost:8000` di browser.

## Cara Menjalankan via Docker

```bash
docker compose up -d --build
```
