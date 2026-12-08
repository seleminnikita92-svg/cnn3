import json
from io import BytesIO
from pathlib import Path

import numpy as np
import onnxruntime as ort
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image, ImageOps, UnidentifiedImageError


ROOT = Path(__file__).absolute().parent
MODEL_FILE = ROOT / "model.onnx"
CLASSES_FILE = ROOT / "classes.json"
ROOM_LABELS = {
    "classroom": "Обычная учебная аудитория",
    "computer_room": "Компьютерный класс",
}

if not MODEL_FILE.is_file() or not CLASSES_FILE.is_file():
    raise SystemExit("Сначала обучите и экспортируйте модель через train_rooms.py.")

ort_session = ort.InferenceSession(str(MODEL_FILE), providers=["CPUExecutionProvider"])
input_info = ort_session.get_inputs()[0]
_, img_h, img_w, _ = input_info.shape
class_names = json.loads(CLASSES_FILE.read_text(encoding="utf-8"))

app = FastAPI(title="Определитель типа аудитории")


def classify_room(raw_bytes: bytes) -> tuple[str, float]:
    try:
        with Image.open(BytesIO(raw_bytes)) as img:
            rgb = ImageOps.exif_transpose(img).convert("RGB")
            resized = rgb.resize((img_w, img_h), Image.Resampling.BILINEAR)
    except (UnidentifiedImageError, OSError) as err:
        raise HTTPException(400, "Загрузите корректный JPG или PNG.") from err

    tensor = np.expand_dims(np.asarray(resized, dtype=np.float32), axis=0)
    probs = ort_session.run(None, {input_info.name: tensor})[0][0]
    best_idx = int(probs.argmax())
    return class_names[best_idx], float(probs[best_idx])


@app.get("/")
def index():
    return FileResponse(ROOT / "templates" / "rooms_index.html", media_type="text/html")


@app.post("/predict")
async def predict(request: Request):
    raw_bytes = await request.body()
    cls_name, conf = classify_room(raw_bytes)
    return {
        "class": cls_name,
        "label": ROOM_LABELS.get(cls_name, cls_name),
        "confidence": conf,
    }


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
