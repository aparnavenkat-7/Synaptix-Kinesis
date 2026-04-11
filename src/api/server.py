"""
src/api/server.py
Synaptix-Kinesis FastAPI inference server.
Handles all modalities: video upload, webcam stream, text input.

Run:
    uvicorn src.api.server:app --host 0.0.0.0 --port 8000 --reload
"""

import io
import sys
import json
import time
import tempfile
import numpy as np
import torch
import cv2
import mediapipe as mp
from pathlib import Path
from typing import Optional
from fastapi import FastAPI, File, UploadFile, HTTPException, BackgroundTasks
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, generate_latest, CONTENT_TYPE_LATEST
from starlette.responses import Response

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.slr.model import build_model
from src.slr.dataset import SignDataset

# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="Synaptix-Kinesis API",
    description="Bidirectional Sign Language AI — SLR + SLP + Translation",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Prometheus metrics ─────────────────────────────────────────────────────────
REQUEST_COUNT   = Counter("synaptix_requests_total",   "Total requests", ["endpoint"])
REQUEST_LATENCY = Histogram("synaptix_latency_seconds", "Request latency", ["endpoint"])
PREDICTION_CONF = Histogram("synaptix_confidence",      "Prediction confidence")

# ── Model state ───────────────────────────────────────────────────────────────
class ModelState:
    slr_model    = None
    device       = None
    idx_to_class = None
    mp_holistic  = None

state = ModelState()

# ── MediaPipe setup ───────────────────────────────────────────────────────────
mp_holistic_module = mp.solutions.holistic
N_POSE, N_FACE, N_HAND = 33, 468, 21

def extract_landmarks(results):
    def get_lm(lm_list, n):
        if lm_list:
            return np.array([[lm.x, lm.y, lm.z] for lm in lm_list.landmark])
        return np.zeros((n, 3))
    pose  = get_lm(results.pose_landmarks,     N_POSE)
    face  = get_lm(results.face_landmarks,      N_FACE)
    lhand = get_lm(results.left_hand_landmarks, N_HAND)
    rhand = get_lm(results.right_hand_landmarks,N_HAND)
    return np.concatenate([pose, face, lhand, rhand], axis=0)

def video_to_keypoints(video_bytes: bytes, max_frames: int = 120) -> np.ndarray:
    """Extract pose keypoints from raw video bytes."""
    with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
        f.write(video_bytes)
        tmp_path = f.name

    cap = cv2.VideoCapture(tmp_path)
    frames = []

    with mp_holistic_module.Holistic(
        static_image_mode=False,
        model_complexity=1,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    ) as holistic:
        while cap.isOpened() and len(frames) < max_frames:
            ret, frame = cap.read()
            if not ret:
                break
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = holistic.process(rgb)
            frames.append(extract_landmarks(results))

    cap.release()
    Path(tmp_path).unlink(missing_ok=True)

    if not frames:
        raise ValueError("No frames extracted from video")

    seq = np.array(frames, dtype=np.float32)  # (T, 543, 3)

    # Pad/truncate
    T = seq.shape[0]
    if T < max_frames:
        pad = np.repeat(seq[-1:], max_frames - T, axis=0)
        seq = np.concatenate([seq, pad], axis=0)
    else:
        start = (T - max_frames) // 2
        seq = seq[start:start + max_frames]

    return seq.reshape(max_frames, -1)  # (120, 1629)

# ── Startup / shutdown ────────────────────────────────────────────────────────
@app.on_event("startup")
async def load_models():
    state.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[API] Starting on device: {state.device}")

    ckpt_path = Path("models/checkpoints/best_transformer.pt")
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location=state.device)
        config = ckpt["config"]
        state.idx_to_class = ckpt["idx_to_class"]
        state.slr_model = build_model(config).to(state.device)
        state.slr_model.load_state_dict(ckpt["model_state"])
        state.slr_model.eval()
        print(f"[API] SLR model loaded: {config['n_classes']} classes")
    else:
        print("[API] WARNING: No checkpoint found. Run training first.")

# ── Request/Response schemas ──────────────────────────────────────────────────
class TextToSignRequest(BaseModel):
    text: str
    language: str = "ISL"  # ISL | ASL | BSL

class PredictionResponse(BaseModel):
    sign: str
    confidence: float
    top5: list
    latency_ms: float

class HealthResponse(BaseModel):
    status: str
    device: str
    slr_loaded: bool

# ── Endpoints ─────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse)
def health():
    return HealthResponse(
        status="ok",
        device=str(state.device),
        slr_loaded=state.slr_model is not None,
    )


@app.post("/slr/predict", response_model=PredictionResponse)
async def predict_sign(video: UploadFile = File(...)):
    """
    Sign Language Recognition: Upload a video → get predicted sign text.
    Accepts: .mp4, .avi, .mov
    """
    REQUEST_COUNT.labels(endpoint="slr_predict").inc()
    t0 = time.time()

    if state.slr_model is None:
        raise HTTPException(status_code=503, detail="Model not loaded. Run training first.")

    try:
        video_bytes = await video.read()
        keypoints = video_to_keypoints(video_bytes)  # (120, 1629)

        x = torch.tensor(keypoints, dtype=torch.float32).unsqueeze(0).to(state.device)

        with torch.no_grad():
            logits = state.slr_model(x)
            probs  = torch.softmax(logits, dim=-1)[0]

        top5_vals, top5_idxs = probs.topk(5)
        top5 = [
            {"sign": state.idx_to_class[i.item()], "confidence": v.item()}
            for v, i in zip(top5_vals, top5_idxs)
        ]

        pred_idx  = top5_idxs[0].item()
        pred_sign = state.idx_to_class[pred_idx]
        pred_conf = top5_vals[0].item()

        latency_ms = (time.time() - t0) * 1000
        REQUEST_LATENCY.labels(endpoint="slr_predict").observe(latency_ms / 1000)
        PREDICTION_CONF.observe(pred_conf)

        return PredictionResponse(
            sign=pred_sign,
            confidence=pred_conf,
            top5=top5,
            latency_ms=round(latency_ms, 2),
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/slp/generate")
async def generate_sign(request: TextToSignRequest):
    """
    Sign Language Production: Text → pose sequence (JSON).
    Returns keypoint data that the frontend renders as avatar animation.
    """
    REQUEST_COUNT.labels(endpoint="slp_generate").inc()
    t0 = time.time()

    # Placeholder: in full implementation, this calls the SLP model
    # which runs: text → gloss → pose sequence → .pose file
    result = {
        "text": request.text,
        "language": request.language,
        "gloss": request.text.upper().split(),  # simplified gloss
        "pose_url": f"/poses/{request.language.lower()}/{request.text[:20].replace(' ', '_')}.pose",
        "latency_ms": round((time.time() - t0) * 1000, 2),
        "note": "SLP model integration in progress. Connect SignBridge SLP pipeline here.",
    }
    return JSONResponse(result)


@app.post("/translate")
async def translate_sign(
    video: UploadFile = File(...),
    target_language: str = "ASL",
):
    """
    Sign-to-Sign Translation: ISL video → ASL pose sequence.
    Pipeline: Video → SLR → Gloss → Cross-lingual mapping → SLP → Target pose
    """
    REQUEST_COUNT.labels(endpoint="translate").inc()

    # Step 1: Recognize source sign
    slr_result = await predict_sign(video)

    # Step 2: Map gloss to target language (placeholder)
    result = {
        "source_sign"    : slr_result.sign,
        "source_conf"    : slr_result.confidence,
        "target_language": target_language,
        "target_sign"    : slr_result.sign,  # same gloss for now; real model maps ISL→ASL gloss
        "note"           : f"Cross-lingual mapping ISL→{target_language} model in progress.",
    }
    return JSONResponse(result)


@app.get("/metrics")
def metrics():
    """Prometheus metrics endpoint."""
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.get("/")
def root():
    return {
        "project" : "Synaptix-Kinesis",
        "version" : "1.0.0",
        "endpoints": ["/health", "/slr/predict", "/slp/generate", "/translate", "/metrics", "/docs"],
    }
