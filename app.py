import asyncio
import base64
import json
import os
import re
import socket
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from urllib.parse import urlparse

import cv2
import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, StreamingResponse
from pydantic import BaseModel

from face_engine import FaceEngine

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
DB_PATH = os.path.join(DATA_DIR, "faceid_db.json")
VISION_CFG_PATH = os.path.join(DATA_DIR, "vision_config.json")
TELEMETRY_PATH = os.path.join(DATA_DIR, "telemetry_session.jsonl")
os.makedirs(DATA_DIR, exist_ok=True)

app = FastAPI(title="FaceID Studio // InsightFace SCRFD + ArcFace + Anti-Spoof")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

RTSP_LOW_LATENCY_OPTS = (
    "rtsp_transport;tcp|"
    "fflags;nobuffer|"
    "flags;low_delay|"
    "max_delay;0|"
    "reorder_queue_size;0|"
    "stimeout;6000000"
)

# ============================================================
# PERSISTENT JSON DATABASE (Enrolled Faces & Attendance Logs)
# ============================================================
_db_lock = threading.Lock()
_db: dict = {"enrolled": [], "attendance": []}


def _load_db():
    global _db
    if os.path.exists(DB_PATH):
        try:
            with open(DB_PATH, "r", encoding="utf-8") as f:
                loaded = json.load(f)
            if isinstance(loaded, dict):
                _db["enrolled"] = loaded.get("enrolled", [])
                _db["attendance"] = loaded.get("attendance", [])
        except Exception:
            pass


def _save_db():
    tmp_path = DB_PATH + ".tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(_db, f, ensure_ascii=False)
    os.replace(tmp_path, DB_PATH)


_load_db()

# ============================================================
# FACE AI ENGINE (SCRFD-500M + ArcFace-512d + MiniFASNetV2)
# ============================================================
_engine_lock = threading.Lock()
_face_engine: FaceEngine | None = None
_engine_error: str | None = None

try:
    _face_engine = FaceEngine()
except Exception as exc:
    _engine_error = str(exc)


def decode_base64_image(data_url: str) -> np.ndarray:
    if "," in data_url:
        data_url = data_url.split(",", 1)[1]
    raw = base64.b64decode(data_url)
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Gagal mendekode gambar JPEG/PNG.")
    return img


def make_face_thumbnail(img_bgr: np.ndarray, bbox: list[float], size: int = 96) -> str:
    h, w = img_bgr.shape[:2]
    x1, y1, x2, y2 = bbox
    bw, bh = x2 - x1, y2 - y1
    pad = max(bw, bh) * 0.25
    cx1 = max(0, int(x1 - pad))
    cy1 = max(0, int(y1 - pad))
    cx2 = min(w, int(x2 + pad))
    cy2 = min(h, int(y2 + pad))
    crop = img_bgr[cy1:cy2, cx1:cx2]
    if crop.size == 0:
        crop = img_bgr
    thumb = cv2.resize(crop, (size, size), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", thumb, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
    if not ok:
        return ""
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


# ============================================================
# REQUEST SCHEMAS
# ============================================================
class StreamTestRequest(BaseModel):
    url: str


class AnalyzeFrameRequest(BaseModel):
    image: str
    mode: str = "recognition"
    threshold: float = 0.40
    det_thresh: float = 0.38
    check_liveness: bool = True
    liveness_threshold: float = 0.35


class EnrollRequest(BaseModel):
    id: str
    name: str
    image: str
    pose_label: str | None = None
    check_liveness: bool = True
    liveness_threshold: float = 0.35


class AttendanceRecordRequest(BaseModel):
    id: str
    name: str
    similarity: str
    liveness: str = "REAL"
    source: str = ""
    status: str = "HADIR"
    live_thumbnail: str = ""


class ImportEnrolledRequest(BaseModel):
    enrolled: list[dict]


class VisionConfigRequest(BaseModel):
    provider: str = "gemini"  # 'gemini' | 'openai_compatible'
    endpoint: str = ""
    api_key: str = ""
    model: str = "gemini-2.5-flash"


class VisionModelsRequest(BaseModel):
    provider: str = "gemini"
    endpoint: str = ""
    api_key: str = ""


class VisionVerifyRequest(BaseModel):
    image: str
    bbox_norm: list[float] | None = None
    arcface_score: float = 0.0


VISION_SYSTEM_PROMPT = (
    "Anda adalah sistem verifikasi biometrik wajah tingkat lanjut (tahap eskalasi untuk wajah UNKNOWN).\n"
    "Tugas: bandingkan FOTO TARGET (gambar pertama) dengan FOTO DATASET TERDAFTAR berikut.\n"
    "Aturan KETAT:\n"
    "1. Fokus HANYA pada fitur wajah (bentuk mata, alis, kelopak, dahi, batang hidung, bentuk wajah, telinga). "
    "ABAIKAN kesamaan pakaian/kaos atau latar belakang.\n"
    "2. Jika FOTO TARGET terlihat seperti foto di layar HP, monitor, atau kertas cetak (spoof), set is_spoof=true dan matched=false.\n"
    "3. Wajah target mungkin memakai masker, berdiri jauh, menunduk, atau miring. "
    "Set matched=true HANYA jika kecocokan fitur wajah jelas dan confidence >= 70.\n"
    "4. Jika ragu atau jelas orang berbeda, set matched=false, id=\"-\", name=\"UNKNOWN\".\n"
    "5. Kembalikan HANYA JSON valid dengan format:\n"
    "{\"matched\": boolean, \"id\": string, \"name\": string, \"confidence\": integer (0-100), "
    "\"is_spoof\": boolean, \"reason\": string (maks 1 kalimat bahasa Indonesia)}."
)


def _is_local_endpoint(url: str) -> bool:
    host = (urlparse(url).hostname or "").lower()
    return host in ("localhost", "127.0.0.1", "0.0.0.0") or host.startswith(("192.168.", "10.", "172."))


def _is_vision_configured(cfg: dict) -> bool:
    provider = cfg.get("provider", "gemini")
    endpoint = cfg.get("endpoint", "").strip()
    model = cfg.get("model", "").strip()
    api_key = cfg.get("api_key", "").strip()
    if not model:
        return False
    if provider == "gemini":
        return bool(api_key)
    # OpenAI-compatible: needs endpoint + model; api_key is optional for local servers (Ollama/LM Studio)
    return bool(endpoint) and (bool(api_key) or _is_local_endpoint(endpoint))


def _load_vision_config() -> dict:
    cfg = {
        "provider": "gemini",
        "endpoint": "https://generativelanguage.googleapis.com/v1beta",
        "api_key": os.environ.get("GEMINI_API_KEY", "").strip(),
        "model": "gemini-2.5-flash",
    }
    if os.path.exists(VISION_CFG_PATH):
        try:
            with open(VISION_CFG_PATH, "r", encoding="utf-8") as f:
                saved = json.load(f)
            if saved.get("provider") in ("gemini", "openai_compatible"):
                cfg["provider"] = saved["provider"]
            if "endpoint" in saved and saved["endpoint"] is not None:
                cfg["endpoint"] = str(saved["endpoint"]).strip()
            if saved.get("api_key"):
                cfg["api_key"] = str(saved["api_key"]).strip()
            if saved.get("model"):
                cfg["model"] = str(saved["model"]).strip()
        except Exception:
            pass
    return cfg


def _save_vision_config(provider: str, endpoint: str, api_key: str, model: str) -> dict:
    cur = _load_vision_config()
    cur["provider"] = provider if provider in ("gemini", "openai_compatible") else "gemini"
    cur["endpoint"] = endpoint.strip() or (
        "https://generativelanguage.googleapis.com/v1beta"
        if cur["provider"] == "gemini"
        else "https://api.openai.com/v1/chat/completions"
    )
    if api_key.strip():
        cur["api_key"] = api_key.strip()
    elif api_key == "__CLEAR__":
        cur["api_key"] = ""
    if model.strip():
        cur["model"] = model.strip()
    with open(VISION_CFG_PATH, "w", encoding="utf-8") as f:
        json.dump(cur, f, ensure_ascii=False, indent=2)
    return cur


def _parse_vision_json_result(text: str, valid_ids: dict[str, str]) -> dict:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()
    # Extract first JSON object if model wrapped it in prose
    m = re.search(r"\{.*\}", cleaned, flags=re.S)
    if m:
        cleaned = m.group(0)
    parsed = json.loads(cleaned)

    cid = str(parsed.get("id", "-"))
    conf = int(float(parsed.get("confidence", 0)))
    is_spoof = bool(parsed.get("is_spoof", False))
    matched = bool(parsed.get("matched", False)) and (not is_spoof) and (conf >= 70) and (cid in valid_ids)

    return {
        "matched": matched,
        "id": cid if matched else "-",
        "name": valid_ids[cid] if matched else ("SPOOF" if is_spoof else "UNKNOWN"),
        "confidence": max(0, min(100, conf)),
        "is_spoof": is_spoof,
        "reason": str(parsed.get("reason", ""))[:220],
    }


def _crop_unknown_snapshot(img_bgr: np.ndarray, bbox_norm: list[float] | None) -> tuple[str, str]:
    """Crop unknown face with generous 45% context padding; returns (raw_b64, data_url)."""
    h, w = img_bgr.shape[:2]
    if bbox_norm and len(bbox_norm) == 4:
        x1 = bbox_norm[0] * w
        y1 = bbox_norm[1] * h
        x2 = bbox_norm[2] * w
        y2 = bbox_norm[3] * h
        bw, bh = max(1.0, x2 - x1), max(1.0, y2 - y1)
        pad_x, pad_y = bw * 0.45, bh * 0.45
        cx1 = max(0, int(x1 - pad_x))
        cy1 = max(0, int(y1 - pad_y))
        cx2 = min(w, int(x2 + pad_x))
        cy2 = min(h, int(y2 + pad_y))
        crop = img_bgr[cy1:cy2, cx1:cx2]
    else:
        crop = img_bgr

    if crop.size == 0:
        crop = img_bgr

    ch, cw = crop.shape[:2]
    if max(ch, cw) > 384:
        scale = 384.0 / max(ch, cw)
        crop = cv2.resize(crop, (max(1, int(cw * scale)), max(1, int(ch * scale))), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", crop, [int(cv2.IMWRITE_JPEG_QUALITY), 88])
    if not ok:
        raise ValueError("Gagal meng-encode snapshot wajah.")
    raw_b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return raw_b64, "data:image/jpeg;base64," + raw_b64


def _collect_candidate_images(cand: dict, max_per_person: int = 3) -> list[tuple[str, str]]:
    """Return list of (pose_label, raw_b64) preferring 224x224 multi-pose refs (DEPAN, KIRI, KANAN)."""
    pose_thumbs = cand.get("pose_thumbnails") or {}
    picked: list[tuple[str, str]] = []
    priority = ["DEPAN", "KIRI", "KANAN", "ATAS", "BAWAH"]
    for pose in priority:
        data_url = pose_thumbs.get(pose)
        if data_url:
            raw = data_url.split(",", 1)[1] if "," in data_url else data_url
            if raw:
                picked.append((pose, raw))
        if len(picked) >= max_per_person:
            break
    if not picked:
        thumb = cand.get("thumbnail") or ""
        raw = thumb.split(",", 1)[1] if "," in thumb else thumb
        if raw:
            picked.append(("DEPAN", raw))
    return picked


def _call_gemini_vision(base_url: str, api_key: str, model: str, unknown_b64: str, candidates: list[dict]) -> dict:
    parts: list[dict] = [
        {"text": VISION_SYSTEM_PROMPT},
        {"text": "=== FOTO TARGET (UNKNOWN) ==="},
        {"inline_data": {"mime_type": "image/jpeg", "data": unknown_b64}},
        {"text": "=== FOTO DATASET TERDAFTAR ==="},
    ]

    valid_ids: dict[str, str] = {}
    for cand in candidates[:8]:
        imgs = _collect_candidate_images(cand, max_per_person=3)
        if not imgs:
            continue
        cid = str(cand["id"])
        cname = str(cand["name"])
        valid_ids[cid] = cname
        for pose_lbl, raw_b64 in imgs:
            parts.append({"text": f"Kandidat -> ID: {cid} | Nama: {cname} | Pose: {pose_lbl}"})
            parts.append({"inline_data": {"mime_type": "image/jpeg", "data": raw_b64}})

    if not valid_ids:
        return {
            "matched": False,
            "id": "-",
            "name": "UNKNOWN",
            "confidence": 0,
            "is_spoof": False,
            "reason": "Belum ada foto dataset terdaftar untuk dibandingkan.",
        }

    base = (base_url or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
    if ":generateContent" in base:
        endpoint = f"{base}?key={api_key}" if "key=" not in base else base
    else:
        endpoint = f"{base}/models/{model}:generateContent?key={api_key}"

    body = {
        "contents": [{"parts": parts}],
        "generationConfig": {
            "temperature": 0.1,
            "responseMimeType": "application/json",
        },
    }
    req = urllib.request.Request(
        endpoint,
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=25) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))

    text = raw_resp["candidates"][0]["content"]["parts"][0]["text"]
    return _parse_vision_json_result(text, valid_ids)


def _call_openai_compatible_vision(endpoint: str, api_key: str, model: str, unknown_b64: str, candidates: list[dict]) -> dict:
    content: list[dict] = [
        {"type": "text", "text": VISION_SYSTEM_PROMPT},
        {"type": "text", "text": "=== FOTO TARGET (UNKNOWN) ==="},
        {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{unknown_b64}"}},
        {"type": "text", "text": "=== FOTO DATASET TERDAFTAR ==="},
    ]

    valid_ids: dict[str, str] = {}
    for cand in candidates[:8]:
        imgs = _collect_candidate_images(cand, max_per_person=3)
        if not imgs:
            continue
        cid = str(cand["id"])
        cname = str(cand["name"])
        valid_ids[cid] = cname
        for pose_lbl, raw_b64 in imgs:
            content.append({"type": "text", "text": f"Kandidat -> ID: {cid} | Nama: {cname} | Pose: {pose_lbl}"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{raw_b64}"}})

    if not valid_ids:
        return {
            "matched": False,
            "id": "-",
            "name": "UNKNOWN",
            "confidence": 0,
            "is_spoof": False,
            "reason": "Belum ada foto dataset terdaftar untuk dibandingkan.",
        }

    url = endpoint.strip().rstrip("/")
    if not url.endswith("/chat/completions"):
        url = url + "/chat/completions"

    headers = {"Content-Type": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    body = {
        "model": model,
        "temperature": 0.1,
        "messages": [{"role": "user", "content": content}],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        raw_resp = json.loads(resp.read().decode("utf-8"))

    msg_content = raw_resp["choices"][0]["message"]["content"]
    if isinstance(msg_content, list):
        text = "\n".join(p.get("text", "") for p in msg_content if isinstance(p, dict))
    else:
        text = str(msg_content)
    return _parse_vision_json_result(text, valid_ids)


# ============================================================
# STREAM INGEST & LOW-LATENCY READER
# ============================================================
def mask_credentials(url: str) -> str:
    return re.sub(r"(://[^:/@]+):([^@]+)@", r"\1:***@", url)


def open_capture(source: str) -> cv2.VideoCapture:
    cam_source = int(source) if source.isdigit() else source

    if isinstance(cam_source, str) and cam_source.lower().startswith("rtsp://"):
        os.environ["OPENCV_FFMPEG_CAPTURE_OPTIONS"] = RTSP_LOW_LATENCY_OPTS
        cap = cv2.VideoCapture(cam_source, cv2.CAP_FFMPEG)
    elif isinstance(cam_source, int):
        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        cap = cv2.VideoCapture(cam_source)
        if not cap.isOpened() and os.name == "nt":
            cap.release()
            cap = cv2.VideoCapture(cam_source, cv2.CAP_DSHOW)
    else:
        os.environ.pop("OPENCV_FFMPEG_CAPTURE_OPTIONS", None)
        cap = cv2.VideoCapture(cam_source)

    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    return cap


class LatestFrameReader:
    """Continuously drains frames on a dedicated thread so RTSP/MJPEG never builds backlog."""

    def __init__(self, source: str):
        self.source = source
        self.safe_source = mask_credentials(source)
        self._stop_event = threading.Event()
        self._lock = threading.Lock()
        self._cond = threading.Condition(self._lock)

        self._latest_frame = None
        self._frame_seq = 0
        self._width = 0
        self._height = 0
        self._source_fps = 0.0
        self._served_fps = 0.0
        self._dropped_frames = 0
        self._status = "connecting"

        self._thread = threading.Thread(target=self._reader_loop, daemon=True)
        self._thread.start()

    def _reader_loop(self):
        cap = open_capture(self.source)
        if not cap.isOpened():
            with self._cond:
                self._status = "error"
                self._cond.notify_all()
            cap.release()
            return

        fps_window_start = time.monotonic()
        fps_count = 0

        try:
            while not self._stop_event.is_set() and cap.isOpened():
                ret, frame = cap.read()
                if not ret or frame is None:
                    time.sleep(0.03)
                    continue

                now = time.monotonic()
                fps_count += 1
                elapsed = now - fps_window_start
                if elapsed >= 1.0:
                    measured = fps_count / elapsed
                    fps_window_start = now
                    fps_count = 0
                else:
                    measured = None

                h, w = frame.shape[:2]
                with self._cond:
                    self._latest_frame = frame
                    self._frame_seq += 1
                    self._width = int(w)
                    self._height = int(h)
                    self._status = "live"
                    if measured is not None:
                        self._source_fps = round(measured, 1)
                    self._cond.notify_all()
        finally:
            cap.release()
            with self._cond:
                if self._status != "error":
                    self._status = "stopped"
                self._cond.notify_all()

    def wait_next_frame(self, last_seq: int, timeout: float = 0.5):
        with self._cond:
            if self._frame_seq == last_seq and not self._stop_event.is_set():
                self._cond.wait(timeout=timeout)
            if self._frame_seq == last_seq or self._latest_frame is None:
                return None, last_seq, 0
            skipped = max(0, (self._frame_seq - last_seq) - 1)
            self._dropped_frames += skipped
            return self._latest_frame, self._frame_seq, skipped

    def update_served_fps(self, fps_val: float):
        with self._lock:
            self._served_fps = round(fps_val, 1)

    def get_stats(self) -> dict:
        with self._lock:
            return {
                "active": not self._stop_event.is_set() and self._status in ("connecting", "live"),
                "status": self._status,
                "source": self.safe_source,
                "width": self._width,
                "height": self._height,
                "source_fps": self._source_fps,
                "served_fps": self._served_fps,
                "dropped_frames": self._dropped_frames,
            }

    def stop(self):
        self._stop_event.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=1.5)


_active_reader_lock = threading.Lock()
_active_reader: LatestFrameReader | None = None


def replace_active_reader(source: str) -> LatestFrameReader:
    global _active_reader
    old_reader = None
    with _active_reader_lock:
        old_reader = _active_reader
        new_reader = LatestFrameReader(source)
        _active_reader = new_reader
    if old_reader is not None:
        old_reader.stop()
    return new_reader


def release_reader(reader: LatestFrameReader):
    global _active_reader
    reader.stop()
    with _active_reader_lock:
        if _active_reader is reader:
            _active_reader = None


def probe_rtsp_handshake(url: str, timeout: float = 4.0) -> tuple[bool, str]:
    parsed = urlparse(url)
    host = parsed.hostname
    port = parsed.port or 554
    if not host:
        return False, "Format URL RTSP tidak valid (host kosong)."

    try:
        with socket.create_connection((host, port), timeout=timeout) as sock:
            clean_netloc = f"{host}:{port}" if parsed.port else host
            clean_path = parsed.path or "/"
            if parsed.query:
                clean_path += f"?{parsed.query}"
            clean_url = f"rtsp://{clean_netloc}{clean_path}"

            req = (
                f"DESCRIBE {clean_url} RTSP/1.0\r\n"
                f"CSeq: 1\r\n"
                f"User-Agent: FaceID-Studio\r\n"
                f"Accept: application/sdp\r\n\r\n"
            )
            sock.sendall(req.encode("utf-8"))
            sock.settimeout(timeout)
            resp = sock.recv(2048).decode("utf-8", errors="replace")
            first_line = resp.splitlines()[0] if resp else ""

            if "401" in first_line and not parsed.username:
                return False, "Kamera memerlukan autentikasi (401 Unauthorized). Isi Username & Password."
            if "404" in first_line:
                return False, f"Path stream tidak ditemukan di kamera (404 Not Found): {clean_path}"
            return True, first_line or "TCP terhubung"
    except socket.timeout:
        return False, f"Koneksi ke {host}:{port} timeout. Pastikan IP/port kamera benar & satu jaringan."
    except OSError as exc:
        return False, f"Gagal menjangkau {host}:{port} ({exc})."


async def low_latency_mjpeg_stream(
    request: Request,
    source: str,
    max_w: int = 0,
    quality: int = 80,
):
    reader = replace_active_reader(source)
    last_seq = 0
    served_count = 0
    served_window_start = time.monotonic()
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), quality]

    try:
        while True:
            if await request.is_disconnected():
                break

            frame, new_seq, _ = await asyncio.to_thread(reader.wait_next_frame, last_seq, 0.4)
            if frame is None:
                stats = reader.get_stats()
                if stats["status"] in ("error", "stopped"):
                    break
                continue

            last_seq = new_seq

            if max_w > 0 and frame.shape[1] > max_w:
                scale = max_w / frame.shape[1]
                new_h = max(1, int(frame.shape[0] * scale))
                frame_out = cv2.resize(frame, (max_w, new_h), interpolation=cv2.INTER_AREA)
            else:
                frame_out = frame

            ret_enc, buffer = await asyncio.to_thread(cv2.imencode, ".jpg", frame_out, encode_params)
            if not ret_enc:
                continue

            served_count += 1
            now = time.monotonic()
            elapsed = now - served_window_start
            if elapsed >= 1.0:
                reader.update_served_fps(served_count / elapsed)
                served_count = 0
                served_window_start = now

            yield (
                b"--frame\r\n"
                b"Content-Type: image/jpeg\r\n\r\n"
                + buffer.tobytes()
                + b"\r\n"
            )
    finally:
        release_reader(reader)


# ============================================================
# ROUTES: UI & AI ENGINE
# ============================================================
@app.get("/", response_class=HTMLResponse)
def index():
    with open(os.path.join(BASE_DIR, "templates", "index.html"), "r", encoding="utf-8") as f:
        return f.read()


@app.get("/api/engine_status")
def engine_status():
    with _db_lock:
        enrolled_count = len(_db["enrolled"])
        att_count = len(_db["attendance"])
    return {
        "ready": _face_engine is not None,
        "error": _engine_error,
        "detector": "SCRFD-500M",
        "recognizer": "ArcFace-W600K-512d",
        "antispoof": "MiniFASNetV2" if (_face_engine and _face_engine.antispoof) else "DISABLED",
        "enrolled_count": enrolled_count,
        "attendance_count": att_count,
    }


@app.post("/api/analyze_frame")
async def analyze_frame(payload: AnalyzeFrameRequest):
    if _face_engine is None:
        raise HTTPException(status_code=503, detail=f"AI Engine belum siap: {_engine_error}")

    try:
        img = decode_base64_image(payload.image)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=str(exc))

    with _db_lock:
        enrolled_snapshot = list(_db["enrolled"]) if payload.mode == "recognition" else []

    def _run():
        t0 = time.perf_counter()
        with _engine_lock:
            faces = _face_engine.analyze(
                img,
                enrolled=enrolled_snapshot,
                threshold=payload.threshold,
                check_liveness=payload.check_liveness,
                liveness_threshold=payload.liveness_threshold,
                det_thresh=payload.det_thresh,
                include_embedding=False,
            )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return faces, ms

    faces, ms = await asyncio.to_thread(_run)
    h, w = img.shape[:2]
    try:
        rec = {
            "ts": round(time.time(), 2),
            "mode": payload.mode,
            "threshold": payload.threshold,
            "inference_ms": ms,
            "res": [int(w), int(h)],
            "faces": [
                {
                    "det": f["det_score"],
                    "matched": f["matched"],
                    "id": f["id"],
                    "name": f["name"],
                    "sim": f["score"],
                    "is_real": f["is_real"],
                    "live": f["liveness_score"],
                    "pose": f["pose"],
                    "yaw": f.get("yaw"),
                    "pitch": f.get("pitch"),
                    "ratio": f["face_ratio"],
                }
                for f in faces
            ],
        }
        with open(TELEMETRY_PATH, "a", encoding="utf-8") as tf:
            tf.write(json.dumps(rec, ensure_ascii=False) + "\n")
    except Exception:
        pass
    return {"faces": faces, "inference_ms": ms, "width": int(w), "height": int(h)}


@app.post("/api/enroll")
async def enroll_face(payload: EnrollRequest):
    if _face_engine is None:
        raise HTTPException(status_code=503, detail=f"AI Engine belum siap: {_engine_error}")

    pid = payload.id.strip()
    pname = payload.name.strip()
    if not pid or not pname:
        return {"ok": False, "message": "Isi Nomor ID dan Nama Lengkap terlebih dahulu."}

    try:
        img = decode_base64_image(payload.image)
    except Exception as exc:
        return {"ok": False, "message": f"Gagal membaca gambar: {exc}"}

    def _extract():
        with _engine_lock:
            return _face_engine.analyze(
                img,
                enrolled=[],
                check_liveness=payload.check_liveness,
                liveness_threshold=payload.liveness_threshold,
                det_thresh=0.40,
                include_embedding=True,
            )

    faces = await asyncio.to_thread(_extract)
    if len(faces) != 1:
        return {
            "ok": False,
            "message": f"Terdeteksi {len(faces)} wajah. Pastikan tepat 1 wajah terlihat jelas saat mendaftar.",
        }

    face = faces[0]
    if payload.check_liveness and not face["is_real"]:
        return {
            "ok": False,
            "message": f"Registrasi ditolak: terdeteksi SPOOF / foto layar (skor liveness {face['liveness_score']*100:.1f}%).",
        }

    thumb = make_face_thumbnail(img, face["bbox"], size=96)
    hd_thumb = make_face_thumbnail(img, face["bbox"], size=224)
    emb = face["embedding"]
    pose = (payload.pose_label or face["pose"]).upper()
    now_iso = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    with _db_lock:
        existing = next((p for p in _db["enrolled"] if p["id"] == pid), None)
        if existing is not None:
            embs = list(existing.get("embeddings") or [])
            poses = list(existing.get("poses") or [])
            pose_thumbs = dict(existing.get("pose_thumbnails") or {})
            # Replace same pose slot if already present, otherwise append up to 5 poses
            if pose in poses:
                idx = poses.index(pose)
                embs[idx] = emb
            else:
                if len(embs) >= 5:
                    embs = embs[-4:]
                    poses = poses[-4:]
                embs.append(emb)
                poses.append(pose)
            if hd_thumb:
                pose_thumbs[pose] = hd_thumb
            existing["name"] = pname
            existing["embeddings"] = embs
            existing["poses"] = poses
            existing["pose_thumbnails"] = pose_thumbs
            if thumb and pose == "DEPAN":
                existing["thumbnail"] = thumb
            elif thumb and not existing.get("thumbnail"):
                existing["thumbnail"] = thumb
            existing["updated_at"] = now_iso
            sample_count = len(embs)
        else:
            _db["enrolled"].append(
                {
                    "id": pid,
                    "name": pname,
                    "embeddings": [emb],
                    "poses": [pose],
                    "thumbnail": thumb,
                    "pose_thumbnails": {pose: hd_thumb} if hd_thumb else {},
                    "created_at": now_iso,
                    "updated_at": now_iso,
                }
            )
            sample_count = 1
        _save_db()

    return {
        "ok": True,
        "id": pid,
        "name": pname,
        "pose": pose,
        "samples": sample_count,
        "message": f"Berhasil mendaftarkan {pname} ({pid}) — pose {pose} (total {sample_count}/5 sampel).",
    }


@app.get("/api/enrolled")
def list_enrolled():
    with _db_lock:
        items = [
            {
                "id": p["id"],
                "name": p["name"],
                "thumbnail": p.get("thumbnail", ""),
                "samples": len(p.get("embeddings") or []),
                "poses": p.get("poses") or [],
                "updated_at": p.get("updated_at", ""),
            }
            for p in _db["enrolled"]
        ]
    return {"enrolled": items}


@app.get("/api/enrolled/export")
def export_enrolled():
    with _db_lock:
        return {"enrolled": _db["enrolled"]}


@app.post("/api/enrolled/import")
def import_enrolled(payload: ImportEnrolledRequest):
    valid = []
    for item in payload.enrolled:
        if not isinstance(item, dict) or not item.get("id") or not item.get("name"):
            continue
        embs = item.get("embeddings")
        if not isinstance(embs, list) or not embs or len(embs[0]) != 512:
            continue
        valid.append(
            {
                "id": str(item["id"]),
                "name": str(item["name"]),
                "embeddings": embs[:5],
                "poses": item.get("poses") or ["DEPAN"] * len(embs[:5]),
                "thumbnail": item.get("thumbnail", ""),
                "created_at": item.get("created_at", ""),
                "updated_at": item.get("updated_at", ""),
            }
        )
    if not valid:
        return {"ok": False, "message": "Tidak ada data ArcFace 512-dim yang valid pada file JSON."}
    with _db_lock:
        _db["enrolled"] = valid
        _save_db()
    return {"ok": True, "count": len(valid), "message": f"Berhasil mengimpor {len(valid)} identitas ArcFace."}


@app.delete("/api/enrolled/{person_id}")
def delete_enrolled(person_id: str):
    with _db_lock:
        before = len(_db["enrolled"])
        _db["enrolled"] = [p for p in _db["enrolled"] if p["id"] != person_id]
        if len(_db["enrolled"]) != before:
            _save_db()
    return {"ok": True}


@app.get("/api/attendance")
def list_attendance():
    with _db_lock:
        return {"attendance": _db["attendance"]}


@app.post("/api/attendance")
def add_attendance(payload: AttendanceRecordRequest):
    ref_thumb = ""
    with _db_lock:
        person = next((p for p in _db["enrolled"] if p["id"] == payload.id), None)
        if person:
            ref_thumb = person.get("thumbnail", "")

    entry = {
        "time": datetime.now().strftime("%H:%M:%S"),
        "date": datetime.now().strftime("%Y-%m-%d"),
        "id": payload.id,
        "name": payload.name,
        "similarity": payload.similarity,
        "liveness": payload.liveness,
        "source": payload.source,
        "status": payload.status,
        "ref_thumbnail": ref_thumb,
        "live_thumbnail": payload.live_thumbnail,
    }
    with _db_lock:
        _db["attendance"].insert(0, entry)
        _db["attendance"] = _db["attendance"][:1000]
        _save_db()
    return {"ok": True, "entry": entry}


@app.delete("/api/attendance")
def clear_attendance():
    with _db_lock:
        _db["attendance"] = []
        _save_db()
    return {"ok": True}


# ============================================================
# ROUTES: STAGE-2 VISION LLM ESCALATION (GEMINI & CUSTOM API)
# ============================================================
@app.get("/api/vision_config")
def get_vision_config():
    cfg = _load_vision_config()
    key = cfg.get("api_key", "")
    masked = (key[:6] + "..." + key[-4:]) if len(key) > 12 else ("***" if key else "")
    return {
        "configured": _is_vision_configured(cfg),
        "provider": cfg.get("provider", "gemini"),
        "endpoint": cfg.get("endpoint", ""),
        "masked_key": masked,
        "model": cfg.get("model", "gemini-2.5-flash"),
    }


@app.post("/api/vision_config")
def save_vision_config(payload: VisionConfigRequest):
    cfg = _save_vision_config(payload.provider, payload.endpoint, payload.api_key, payload.model)
    key = cfg.get("api_key", "")
    masked = (key[:6] + "..." + key[-4:]) if len(key) > 12 else ("***" if key else "")
    return {
        "ok": True,
        "configured": _is_vision_configured(cfg),
        "provider": cfg.get("provider", "gemini"),
        "endpoint": cfg.get("endpoint", ""),
        "masked_key": masked,
        "model": cfg.get("model", "gemini-2.5-flash"),
    }


VISION_KEYWORDS = (
    "vision", "vl", "4o", "gpt-4.1", "gpt-5", "gemini-2.5", "gemini-2.0", "gemini",
    "claude-3", "claude-4", "llava", "scout", "maverick", "pixtral", "internvl",
    "minicpm", "moondream", "gemma3", "gemma-3", "qvq",
)


def _rank_vision_models(models: list[str]) -> list[str]:
    unique = list(dict.fromkeys(m.strip() for m in models if m and m.strip()))

    def _score(name: str) -> tuple[int, int, str]:
        low = name.lower()
        if "gemini-2.5-flash" in low and "lite" not in low:
            return (0, 0, low)
        if "gpt-4o-mini" in low:
            return (0, 1, low)
        for idx, kw in enumerate(VISION_KEYWORDS):
            if kw in low:
                return (1, idx, low)
        return (2, 0, low)

    return sorted(unique, key=_score)


def _fetch_available_models(provider: str, endpoint: str, api_key: str) -> list[str]:
    if provider == "gemini":
        base = (endpoint or "https://generativelanguage.googleapis.com/v1beta").rstrip("/")
        if "/models/" in base:
            base = base.split("/models/", 1)[0]
        url = f"{base}/models?key={api_key}"
        req = urllib.request.Request(url, headers={"Accept": "application/json"}, method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        models = []
        for item in data.get("models", []):
            methods = item.get("supportedGenerationMethods") or []
            name = str(item.get("name", ""))
            if name.startswith("models/"):
                name = name[len("models/"):]
            if (not methods or "generateContent" in methods) and "embedding" not in name.lower():
                models.append(name)
        return _rank_vision_models(models)

    # OpenAI-compatible (/v1/models) with Ollama /api/tags fallback
    url = endpoint.strip().rstrip("/")
    if url.endswith("/chat/completions"):
        models_url = url[: -len("/chat/completions")] + "/models"
    elif url.endswith("/models"):
        models_url = url
    else:
        models_url = url + "/models"

    headers = {"Accept": "application/json"}
    if api_key.strip():
        headers["Authorization"] = f"Bearer {api_key.strip()}"

    try:
        req = urllib.request.Request(models_url, headers=headers, method="GET")
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        raw_list = data.get("data") if isinstance(data, dict) else data
        models = [str(m.get("id") or m.get("name") or "") for m in (raw_list or []) if isinstance(m, dict)]
        return _rank_vision_models(models)
    except Exception:
        # Fallback for Ollama native /api/tags
        parsed = urlparse(url)
        if parsed.scheme and parsed.netloc:
            tags_url = f"{parsed.scheme}://{parsed.netloc}/api/tags"
            req = urllib.request.Request(tags_url, headers={"Accept": "application/json"}, method="GET")
            with urllib.request.urlopen(req, timeout=10) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            models = [str(m.get("name") or "") for m in data.get("models", []) if isinstance(m, dict)]
            return _rank_vision_models(models)
        raise


@app.post("/api/vision_models")
async def detect_vision_models(payload: VisionModelsRequest):
    saved = _load_vision_config()
    provider = payload.provider if payload.provider in ("gemini", "openai_compatible") else saved.get("provider", "gemini")
    endpoint = payload.endpoint.strip() or saved.get("endpoint", "")
    api_key = payload.api_key.strip() or saved.get("api_key", "")

    if provider == "gemini" and not api_key:
        return {"ok": False, "models": [], "message": "Isi API Key Gemini terlebih dahulu untuk mendeteksi model."}
    if provider == "openai_compatible" and not endpoint:
        return {"ok": False, "models": [], "message": "Isi Endpoint URL terlebih dahulu untuk mendeteksi model."}

    try:
        models = await asyncio.to_thread(_fetch_available_models, provider, endpoint, api_key)
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:180]
        return {"ok": False, "models": [], "message": f"HTTP {exc.code}: {err_body}"}
    except Exception as exc:
        return {"ok": False, "models": [], "message": f"Gagal deteksi model: {exc}"}

    if not models:
        return {"ok": False, "models": [], "message": "Endpoint merespons, namun daftar model kosong."}

    return {
        "ok": True,
        "models": models[:60],
        "recommended": models[0],
        "count": len(models),
    }


@app.post("/api/vision_verify")
async def vision_verify(payload: VisionVerifyRequest):
    cfg = _load_vision_config()
    if not _is_vision_configured(cfg):
        return {
            "ok": False,
            "message": "Konfigurasi Vision API belum lengkap. Buka [Atur API / Endpoint] di menu Face Recognition.",
        }

    provider = cfg.get("provider", "gemini")
    endpoint = cfg.get("endpoint", "")
    api_key = cfg.get("api_key", "")
    model = cfg.get("model", "gemini-2.5-flash")

    with _db_lock:
        candidates = list(_db["enrolled"])
    if not candidates:
        return {"ok": False, "message": "Database wajah masih kosong. Daftarkan minimal 1 wajah terlebih dahulu."}

    try:
        img = decode_base64_image(payload.image)
        unknown_b64, snap_url = _crop_unknown_snapshot(img, payload.bbox_norm)
    except Exception as exc:
        return {"ok": False, "message": f"Gagal memproses snapshot: {exc}"}

    t0 = time.perf_counter()
    try:
        if provider == "openai_compatible":
            result = await asyncio.to_thread(
                _call_openai_compatible_vision, endpoint, api_key, model, unknown_b64, candidates
            )
        else:
            result = await asyncio.to_thread(
                _call_gemini_vision, endpoint, api_key, model, unknown_b64, candidates
            )
    except urllib.error.HTTPError as exc:
        err_body = exc.read().decode("utf-8", errors="replace")[:220]
        return {"ok": False, "message": f"Vision API HTTP {exc.code}: {err_body}"}
    except Exception as exc:
        return {"ok": False, "message": f"Gagal menghubungi Vision API: {exc}"}

    ms = round((time.perf_counter() - t0) * 1000.0, 1)
    return {
        "ok": True,
        "snapshot": snap_url,
        "latency_ms": ms,
        "provider": provider,
        "model": model,
        **result,
    }


# ============================================================
# ROUTES: STREAM DIAGNOSTICS & VIDEO FEED
# ============================================================
@app.get("/api/stream_stats")
def stream_stats():
    with _active_reader_lock:
        reader = _active_reader
    if reader is None:
        return {
            "active": False,
            "status": "idle",
            "source": "",
            "width": 0,
            "height": 0,
            "source_fps": 0.0,
            "served_fps": 0.0,
            "dropped_frames": 0,
        }
    return reader.get_stats()


@app.post("/api/stop_stream")
def stop_stream():
    global _active_reader
    with _active_reader_lock:
        reader = _active_reader
        _active_reader = None
    if reader is not None:
        reader.stop()
    return {"ok": True}


@app.post("/api/test_stream")
def test_stream(payload: StreamTestRequest):
    raw_url = payload.url.strip()
    if not raw_url:
        return {"ok": False, "message": "URL atau sumber kamera masih kosong."}

    safe_label = mask_credentials(raw_url)

    if raw_url.lower().startswith("rtsp://"):
        ok_probe, probe_msg = probe_rtsp_handshake(raw_url)
        if not ok_probe:
            return {"ok": False, "source": safe_label, "message": probe_msg}

    cap = open_capture(raw_url)
    try:
        if not cap.isOpened():
            if raw_url.lower().startswith("rtsp://"):
                return {
                    "ok": False,
                    "source": safe_label,
                    "message": "OpenCV gagal membuka stream RTSP. Periksa Username/Password, path stream, atau codec kamera.",
                }
            return {
                "ok": False,
                "source": safe_label,
                "message": "Gagal membuka sumber stream/kamera. Pastikan URL aktif dan dapat dijangkau server.",
            }

        ret, frame = cap.read()
        if not ret or frame is None:
            return {
                "ok": False,
                "source": safe_label,
                "message": "Terhubung ke sumber, namun belum ada frame video yang diterima.",
            }

        h, w = frame.shape[:2]
        return {
            "ok": True,
            "source": safe_label,
            "width": int(w),
            "height": int(h),
            "message": f"Koneksi berhasil ({w}x{h}). Siap dihubungkan.",
        }
    finally:
        cap.release()


@app.get("/video_feed")
async def video_feed(
    request: Request,
    rtsp: str | None = Query(default=None, description="URL RTSP kamera eksternal"),
    url: str | None = Query(default=None, description="URL HTTP MJPEG eksternal"),
    src: str = Query(default="0", description="Indeks kamera lokal di server"),
    max_w: int = Query(default=0, ge=0, le=3840, description="Lebar maks output (0 = resolusi asli)"),
    quality: int = Query(default=80, ge=40, le=95, description="Kualitas JPEG (40-95)"),
):
    target = rtsp if rtsp else (url if url else src)
    return StreamingResponse(
        low_latency_mjpeg_stream(request, target, max_w=max_w, quality=quality),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )
