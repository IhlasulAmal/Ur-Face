# FaceID Studio (`Ur-Face`) — Deskripsi & Ringkasan Proyek

## 1. Deskripsi Proyek
**FaceID Studio (`Ur-Face`)** adalah aplikasi web *real-time face recognition* dan sistem presensi berbasis kamera/CCTV yang berjalan secara lokal menggunakan **FastAPI** dan **ONNXRuntime**. Sistem ini menggabungkan model *deep learning* ringan **InsightFace `buffalo_s`** (SCRFD-500M untuk deteksi wajah + ArcFace W600K 512-dim untuk ekstraksi fitur wajah), **MiniFASNetV2** untuk deteksi keaslian wajah (*anti-spoofing*), serta verifikasi tahap kedua berbasis **Multi-Provider Vision AI** (Gemini, endpoint OpenAI-compatible, atau Ollama) khusus untuk wajah yang belum dikenali (*unknown*).

---

## 2. Tujuan
- Menghadirkan sistem presensi dan identifikasi wajah *real-time* yang **akurat, cepat, dan ringan dijalankan di CPU lokal**.
- Mencegah kecurangan presensi (*spoofing*) menggunakan foto cetak atau layar ponsel.
- Mendukung berbagai sumber video (Webcam, CCTV RTSP, HTTP MJPEG, hingga file video uji) dalam satu dashboard terpadu.
- Menjaga **privasi data biometrik** karena pemrosesan utama dan database wajah tersimpan secara lokal.

---

## 3. Alasan / Latar Belakang (Kenapa Dibikin)
- **Keterbatasan metode berbasis landmark browser:** Deteksi landmark geometri sederhana (seperti MediaPipe) mudah salah mengenali wajah antar-individu dan rentan tertipu foto dari layar ponsel.
- **Tantangan kondisi CCTV nyata:** Pencahayaan redup/berbayang, jarak subjek agak jauh, sudut wajah miring, dan wajah tertutup sebagian sering membuat detektor biasa gagal atau memunculkan *false positive*. Karena itu dibangun pipeline lokal dengan normalisasi pencahayaan (*CLAHE*), *Flip-TTA*, filter geometris 2 tahap, *Pose-Aware Guard*, dan *IoU Face Tracker*.
- **Efisiensi biaya & latensi:** Memanggil AI Vision/VLM di setiap frame terlalu lambat dan mahal. Dengan skema **2 tahap**, pengenalan utama tetap instan & offline (~35–50 ms/frame), sedangkan Vision AI hanya dipanggil saat wajah berstatus `UNKNOWN` untuk verifikasi lanjutan.

---

## 4. Lingkup Proyek (Scope)
- **Camera Streaming:** Input dari Webcam, IP Camera **RTSP** (*low-latency*), **HTTP MJPEG** (+ proxy), dan **File Video Uji** (play/pause, seek, speed, loop).
- **Face Register (Multi-Pose):** Wizard pendaftaran 5 pose (*Depan, Kiri, Kanan, Atas, Bawah*) yang menyimpan hingga 5 vektor *embedding* 512-dim + foto referensi per pose, dilengkapi fitur tambah pose dan backup/restore JSON.
- **Face Recognition & Anti-Spoof:** Deteksi & pencocokan wajah *real-time* dengan *threshold* fleksibel, pemeriksaan *liveness* (`REAL`/`SPOOF`), peringatan posisi wajah (*pose-aware*), dan pelacakan stabil (*IoU tracker*).
- **Stage-2 Multi-Provider Vision AI:** Pengaturan API multi-provider (Gemini, OpenAI-compatible, Ollama) dengan *auto-detect* model untuk membandingkan snapshot wajah `UNKNOWN` dengan foto referensi multi-pose di database.
- **Auto-Log Presensi:** Pencatatan kehadiran otomatis dengan *cooldown* anti-duplikasi.

---

## 5. Gambaran Singkat Output
- **Dashboard Web Interaktif (`http://localhost:8000`):** Terdiri dari 3 modul (*Camera Streaming*, *Face Register*, *Face Recognition*) dan kartu KPI real-time.
- **Overlay Video Real-Time:** Menampilkan kotak wajah (*bounding box*), nama/ID, skor kemiripan, status keaslian (`REAL`/`SPOOF`), arahan pose (`ARAHKAN WAJAH`/`MUNDUR SEDIKIT`), serta hasil analisis Vision AI.
- **Database & Log Terstruktur:** Riwayat presensi (waktu, nama, ID, skor, thumbnail referensi & tangkapan langsung) di `data/faceid_db.json` (bisa diekspor/impor), serta log telemetri evaluasi di `data/telemetry_session.jsonl`.
