import io
import os
import urllib.request
import zipfile

MODELS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models")
os.makedirs(MODELS_DIR, exist_ok=True)

BUFFALO_S_URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
MINIFAS_URLS = [
    "https://huggingface.co/garciafido/minifasnet-v2-anti-spoofing-onnx/resolve/main/2.7_80x80_MiniFASNetV2.onnx",
    "https://raw.githubusercontent.com/QingHeYang/Silent-Face-Anti-Spoofing-onnx/master/onnx/2.7_80x80_MiniFASNetV2.onnx",
    "https://raw.githubusercontent.com/QingHeYang/Silent-Face-Anti-Spoofing-onnx/main/onnx/2.7_80x80_MiniFASNetV2.onnx",
]


def download_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "FaceID-Studio/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def ensure_buffalo_s():
    det_path = os.path.join(MODELS_DIR, "det_500m.onnx")
    rec_path = os.path.join(MODELS_DIR, "w600k_mbf.onnx")
    if os.path.exists(det_path) and os.path.exists(rec_path):
        print("buffalo_s models already present.")
        return

    print(f"Downloading buffalo_s.zip from {BUFFALO_S_URL} ...", flush=True)
    data = download_bytes(BUFFALO_S_URL, timeout=180)
    print(f"Downloaded {len(data) / (1024 * 1024):.1f} MiB. Extracting...", flush=True)
    with zipfile.ZipFile(io.BytesIO(data)) as zf:
        for name in zf.namelist():
            base = os.path.basename(name)
            if base in ("det_500m.onnx", "w600k_mbf.onnx"):
                out_path = os.path.join(MODELS_DIR, base)
                with open(out_path, "wb") as f:
                    f.write(zf.read(name))
                print(f"Extracted {base} ({os.path.getsize(out_path) / (1024 * 1024):.2f} MiB)", flush=True)


def ensure_minifasnet():
    out_path = os.path.join(MODELS_DIR, "2.7_80x80_MiniFASNetV2.onnx")
    if os.path.exists(out_path) and os.path.getsize(out_path) > 500_000:
        print("MiniFASNetV2 model already present.")
        return

    last_err = None
    for url in MINIFAS_URLS:
        try:
            print(f"Downloading MiniFASNetV2 from {url} ...", flush=True)
            data = download_bytes(url, timeout=90)
            if len(data) < 500_000:
                raise ValueError(f"File too small ({len(data)} bytes)")
            with open(out_path, "wb") as f:
                f.write(data)
            print(f"Saved 2.7_80x80_MiniFASNetV2.onnx ({len(data) / (1024 * 1024):.2f} MiB)", flush=True)
            return
        except Exception as exc:
            print(f"  Mirror failed ({url}): {exc}", flush=True)
            last_err = exc
    raise RuntimeError(f"Failed to download MiniFASNetV2: {last_err}")


if __name__ == "__main__":
    ensure_buffalo_s()
    ensure_minifasnet()
    print("ALL_MODELS_READY", flush=True)
