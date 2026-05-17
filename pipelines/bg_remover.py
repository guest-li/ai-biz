"""
Lightweight background remover using U²-Net via onnxruntime.
Falls back gracefully to rembg if available; otherwise downloads and
runs the ONNX model directly (avoids the numba/pymatting dep conflict
on Python 3.13).
"""

import io
from pathlib import Path
import numpy as np
from PIL import Image

_MODEL_URL = "https://github.com/danielgatis/rembg/releases/download/v0.0.0/u2net.onnx"
_MODEL_PATH = Path.home() / ".u2net" / "u2net.onnx"


def remove_background(image_bytes: bytes) -> Image.Image:
    """Return RGBA image with background removed."""
    # Try rembg first (best quality, alpha matting)
    try:
        from rembg import remove, new_session
        import warnings
        warnings.filterwarnings("ignore")
        output = remove(image_bytes)
        return Image.open(io.BytesIO(output)).convert("RGBA")
    except Exception:
        pass

    # Fallback: direct ONNX inference
    return _remove_onnx(image_bytes)


def _remove_onnx(image_bytes: bytes) -> Image.Image:
    """Run U²-Net ONNX directly without pymatting."""
    import onnxruntime as ort
    _ensure_model()
    sess = ort.InferenceSession(str(_MODEL_PATH), providers=["CPUExecutionProvider"])

    img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    orig_size = img.size

    # Pre-process
    resized = img.resize((320, 320), Image.BILINEAR)
    arr = np.array(resized, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406])
    std  = np.array([0.229, 0.224, 0.225])
    arr = (arr - mean) / std
    arr = arr.transpose(2, 0, 1)[np.newaxis].astype(np.float32)

    # Inference
    output = sess.run(None, {sess.get_inputs()[0].name: arr})[0]
    pred = output[0, 0]
    pred = (pred - pred.min()) / (pred.max() - pred.min() + 1e-8)

    # Post-process
    mask = Image.fromarray((pred * 255).astype(np.uint8)).resize(orig_size, Image.BILINEAR)
    rgba = img.convert("RGBA")
    rgba.putalpha(mask)
    return rgba


def _ensure_model():
    if _MODEL_PATH.exists():
        return
    import urllib.request
    _MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading U²-Net model to {_MODEL_PATH} …")
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    print("  Download complete.")
