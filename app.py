from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Dict, List

import numpy as np
import onnxruntime as ort
from fastapi import FastAPI, File, Form, UploadFile
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(1, 3, 1, 1)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(1, 3, 1, 1)

app = FastAPI(title="Citrus Disease Classifier API")


def preprocess(img: Image.Image, img_size: int = 448) -> np.ndarray:
    img = img.convert("RGB")
    img = img.resize((img_size, img_size))
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = arr.transpose(2, 0, 1)  # HWC -> CHW
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return arr[None, ...]  # NCHW


# Global session and labels
session: ort.InferenceSession | None = None
index_to_label: Dict[int, str] = {}


@app.on_event("startup")
def load_model() -> None:
    onnx_path = Path("outputs/disease_classifier.onnx")
    label_map_path = Path("data/label_map.json")
    if not onnx_path.exists():
        raise RuntimeError(f"ONNX model not found at {onnx_path}. Export it first.")
    if not label_map_path.exists():
        raise RuntimeError(f"label_map.json not found at {label_map_path}.")
    global session, index_to_label
    session = ort.InferenceSession(str(onnx_path))
    with open(label_map_path, "r", encoding="utf-8") as f:
        lm = json.load(f)
    index_to_label = {int(k): v for k, v in lm["index_to_label"].items()}


@app.post("/predict")
async def predict(file: UploadFile = File(...), top_k: int = Form(5)):
    data = await file.read()
    img = Image.open(io.BytesIO(data))
    x = preprocess(img)  # NCHW
    inputs = {session.get_inputs()[0].name: x}
    logits = session.run(None, inputs)[0]
    probs = (np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True))[0]
    top_idx = np.argsort(probs)[::-1][:top_k]
    return {
        "pred": index_to_label[int(top_idx[0])],
        "top_k": [{"label": index_to_label[int(i)], "prob": float(probs[int(i)])} for i in top_idx],
    }