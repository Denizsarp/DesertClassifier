"""FastAPI server: static UI + image classification API."""

from __future__ import annotations

import io
from pathlib import Path

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image

from app.model import CLASS_NAMES, DISPLAY_LABELS, inference_transform, load_model

ROOT = Path(__file__).resolve().parent.parent
STATIC = ROOT / "static"

app = FastAPI(title="Desert Classifier")

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = None
_transform = inference_transform()

ALLOWED_TYPES = {"image/jpeg", "image/jpg", "image/png", "image/pjpeg"}


def get_model():
    global _model
    if _model is None:
        _model = load_model(_device)
    return _model


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")


def _is_allowed_image(file: UploadFile) -> bool:
    ct = (file.content_type or "").lower()
    if ct in ALLOWED_TYPES:
        return True
    name = (file.filename or "").lower()
    return name.endswith((".jpg", ".jpeg", ".png"))


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not _is_allowed_image(file):
        raise HTTPException(
            status_code=400,
            detail="Lütfen JPG veya PNG yükleyin.",
        )
    raw = await file.read()
    if len(raw) > 8 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Dosya 8 MB'dan küçük olmalı.")

    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status_code=400, detail="Geçersiz görüntü dosyası.") from exc

    tensor = _transform(img).unsqueeze(0).to(_device)
    try:
        model = get_model()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    with torch.inference_mode():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)

    scores = []
    for i, name in enumerate(CLASS_NAMES):
        p = float(probs[i].item())
        scores.append(
            {
                "id": name,
                "label": DISPLAY_LABELS.get(name, name),
                "probability": round(p, 4),
                "percent": round(p * 100, 1),
            }
        )
    scores.sort(key=lambda x: x["probability"], reverse=True)
    top = scores[0]
    return {"top": top, "all": scores}
