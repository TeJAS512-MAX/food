"""FastAPI backend for CPU deepfake predictions and history."""

import base64
import hashlib
import json
import os
from pathlib import Path
import tempfile

import cv2
import numpy as np
import torch
from dotenv import dotenv_values
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from utils.gradcam import GradCAM
from utils.model import CLASS_NAMES, MEAN, STD, load_checkpoint
from utils.preprocessing import detect_and_crop_face, load_face_cascade

try:
    from .mongo_client import get_mongo_client
except ImportError:
    from mongo_client import get_mongo_client

app = FastAPI(title="Deepfake Detector API", version="1.0.0")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_credentials=True,
                   allow_methods=["*"], allow_headers=["*"])
MODEL_PATH = Path("models/best_model.pt")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_CONFIG = dotenv_values(".env")
FAKE_THRESHOLD = float(MODEL_CONFIG.get("FAKE_THRESHOLD", "0.45"))
UNCERTAIN_THRESHOLD = float(MODEL_CONFIG.get("UNCERTAIN_THRESHOLD", "0.60"))
model = None
mongo = None
cascade = None


def get_model():
    global model
    if model is None:
        if not MODEL_PATH.exists():
            raise HTTPException(503, "Model checkpoint not found. Train it first with utils\\train.py")
        model = load_checkpoint(MODEL_PATH, DEVICE)
    return model


def get_database():
    global mongo
    if mongo is None:
        env = dotenv_values(".env")
        uri = env.get("MONGODB_NEW_URI")
        placeholder_hosts = ("new-cluster.mongodb.net", "<new-cluster>", "<cluster>")
        if not uri or "username:password" in uri or "<" in uri or any(
            placeholder in uri for placeholder in placeholder_hosts):
            return None
        try:
            mongo = get_mongo_client(env)
        except Exception as exc:
            print(f"[WARN] MongoDB unavailable, predictions will not be logged: {exc}")
            return None
    return mongo


@app.get("/")
def read_root():
    frontend_path = Path("frontend/index.html")
    if frontend_path.exists():
        return FileResponse(frontend_path)
    return {"message": "Deepfake Detector API is running", "model_loaded": MODEL_PATH.exists()}


@app.get("/health")
def health_check():
    return {"message": "Deepfake Detector API is running", "model_loaded": MODEL_PATH.exists(),
            "device": str(DEVICE)}


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(415, "Upload a valid image file")
    content = await file.read()
    image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise HTTPException(400, "Could not decode image")
    global cascade
    cascade = cascade or load_face_cascade()
    Path("data").mkdir(exist_ok=True)
    temp_fd, temp_name = tempfile.mkstemp(prefix="api_input_", suffix=".jpg", dir="data")
    os.close(temp_fd)
    temp_path = Path(temp_name)
    try:
        if not cv2.imwrite(str(temp_path), image):
            raise HTTPException(500, "Could not save uploaded image")
        face = detect_and_crop_face(temp_path, (128, 128), cascade)
    finally:
        temp_path.unlink(missing_ok=True)
    if face is None:
        raise HTTPException(422, "No face detected in the uploaded image")
    tensor = torch.from_numpy(face).permute(2, 0, 1).float() / 255.0
    tensor = (tensor - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)
    tensor = tensor.unsqueeze(0).to(DEVICE)
    detector = get_model()
    with torch.no_grad():
        probabilities = torch.softmax(detector(tensor), dim=1)[0]
        fake_probability = float(probabilities[0])
        real_probability = float(probabilities[1])
        index = 0 if fake_probability >= FAKE_THRESHOLD else 1
        confidence = fake_probability if index == 0 else real_probability
        uncertain = max(fake_probability, real_probability) < UNCERTAIN_THRESHOLD
    cam = GradCAM(detector, detector.features[-1])
    heatmap = cam.generate_heatmap(tensor, index)
    overlay = cam.overlay_heatmap(face, heatmap)
    success, encoded = cv2.imencode(".jpg", cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    if not success:
        raise HTTPException(500, "Could not encode Grad-CAM image")
    result = {"label": CLASS_NAMES[index].upper(), "confidence": confidence,
              "fake_probability": fake_probability, "real_probability": real_probability,
              "uncertain": uncertain, "fake_threshold": FAKE_THRESHOLD,
              "heatmap": base64.b64encode(encoded).decode("ascii"), "filename": file.filename}
    database = get_database()
    if database:
        database.log_prediction(file.filename or "upload", result["label"], confidence,
                                file_hash=hashlib.sha256(content).hexdigest())
    result["logged_to_mongodb"] = database is not None
    return result


@app.get("/history")
def get_history(limit: int = Query(50, ge=1, le=100), skip: int = Query(0, ge=0)):
    database = get_database()
    return {"items": database.get_prediction_history(limit, skip) if database else [],
            "limit": limit, "skip": skip, "mongodb_configured": database is not None}


@app.get("/stats")
def get_stats():
    database = get_database()
    return database.get_stats() if database else {"total_predictions": 0, "real_count": 0,
                                                   "fake_count": 0, "mongodb_configured": False}


@app.get("/metrics")
def get_metrics():
    metrics_path = Path("results/metrics.json")
    if not metrics_path.exists():
        return {"available": False}
    return {"available": True, **json.loads(metrics_path.read_text(encoding="utf-8"))}


app.mount("/", StaticFiles(directory="frontend", html=True), name="frontend")
