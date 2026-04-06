"""
ReBAC Policy ML API — v3.0
--------------------------
Key backend engineering decisions:
  - Async background training: POST /train returns a job_id immediately.
    Client polls GET /train/status/{job_id} — never blocks the event loop.
  - JWT authentication on all mutating endpoints (train, simulate).
  - Structured logging via Python's logging module (JSON-style).
  - Pydantic v2 models for strict request/response validation.
  - CORS + proper HTTP status codes throughout.
  - In-memory job registry (swap for Redis in production).
"""

import json
import logging
import os
import uuid
from concurrent.futures import ThreadPoolExecutor
from typing import Optional

from fastapi import BackgroundTasks, Depends, FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import OAuth2PasswordRequestForm

from auth import TokenResponse, User, get_current_user, login
from fp_analysis import detect_anomalies
from policy_utils import (
    extract_rules,
    format_rules,
    get_feature_importance,
    load_model as load_saved_model,
    simulate_access,
)
from train_model import load_data, save_model, train_all_models

# ─── Logging ─────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='{"time":"%(asctime)s","level":"%(levelname)s","module":"%(module)s","msg":"%(message)s"}',
)
logger = logging.getLogger(__name__)

# ─── Paths ────────────────────────────────────────────────────────────────────
DATA_PATH    = "data/uploaded.csv"
MODEL_PATH   = "model/model.joblib"
METRICS_PATH = "model/metrics.json"

# ─── In-memory job registry (swap to Redis in production) ────────────────────
# Structure: { job_id: { "status": "pending|running|done|failed", "result": {...}, "error": str } }
JOB_REGISTRY: dict = {}
_executor = ThreadPoolExecutor(max_workers=2)

# ─── App ─────────────────────────────────────────────────────────────────────
app = FastAPI(
    title="ReBAC Policy ML API",
    version="3.0.0",
    description="Relationship-Based Access Control via Machine Learning — production-ready REST API",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ═══════════════════════════════════════════════════════════════════════════════
# AUTH
# ═══════════════════════════════════════════════════════════════════════════════

@app.post("/auth/token", response_model=TokenResponse, tags=["Auth"])
def get_token(form_data: OAuth2PasswordRequestForm = Depends()):
    """
    Exchange username + password for a JWT bearer token.
    Demo credentials — admin:admin123, analyst:analyst123
    """
    return login(form_data)


# ═══════════════════════════════════════════════════════════════════════════════
# HEALTH
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/", tags=["Health"])
def root():
    model_ready = os.path.exists(MODEL_PATH)
    return {
        "service":     "ReBAC Policy ML API",
        "version":     "3.0.0",
        "status":      "healthy",
        "model_ready": model_ready,
    }


# ═══════════════════════════════════════════════════════════════════════════════
# ASYNC TRAINING — non-blocking background job pattern
# ═══════════════════════════════════════════════════════════════════════════════

def _run_training(job_id: str, data_path: str):
    """
    Runs in a ThreadPoolExecutor (CPU-bound work stays off the event loop).
    Updates JOB_REGISTRY with progress, result, or error.
    """
    JOB_REGISTRY[job_id]["status"] = "running"
    logger.info(f"Training started job_id={job_id}")
    try:
        X, y, _ = load_data(data_path)
        result   = train_all_models(X, y)
        save_model(result["best_model"], result["features"], MODEL_PATH)

        metrics_payload = {
            "best_model":   result["best_model_name"],
            "comparison":   result["comparison"],
            "features":     result["features"],
            "dataset_info": result["dataset_info"],
        }
        os.makedirs("model", exist_ok=True)
        with open(METRICS_PATH, "w") as f:
            json.dump(metrics_payload, f)

        JOB_REGISTRY[job_id]["status"] = "done"
        JOB_REGISTRY[job_id]["result"] = {
            "best_model":   result["best_model_name"],
            "roc_auc":      result["comparison"][result["best_model_name"]]["roc_auc"],
            "comparison":   result["comparison"],
            "dataset_info": result["dataset_info"],
        }
        logger.info(f"Training completed job_id={job_id} best_model={result['best_model_name']}")

    except Exception as exc:
        JOB_REGISTRY[job_id]["status"] = "failed"
        JOB_REGISTRY[job_id]["error"]  = str(exc)
        logger.error(f"Training failed job_id={job_id} error={exc}")


@app.post("/train", status_code=202, tags=["Training"])
async def train(
    background_tasks: BackgroundTasks,
    file: UploadFile = File(...),
    current_user: User = Depends(get_current_user),
):
    """
    Upload CSV and start async training.
    Returns job_id immediately (HTTP 202 Accepted).
    Poll GET /train/status/{job_id} for progress.

    Why async?  Training can take 30+ seconds. Blocking the event loop
    would prevent all other requests from being served during that time.
    """
    os.makedirs("data",  exist_ok=True)
    os.makedirs("model", exist_ok=True)

    contents = await file.read()
    with open(DATA_PATH, "wb") as f:
        f.write(contents)

    job_id = str(uuid.uuid4())
    JOB_REGISTRY[job_id] = {"status": "pending", "result": None, "error": None}

    # Offload CPU-bound training to thread pool — keeps event loop free
    background_tasks.add_task(_executor.submit, _run_training, job_id, DATA_PATH)

    logger.info(f"Training job queued job_id={job_id} user={current_user.username}")
    return {"job_id": job_id, "status": "pending", "message": "Training started. Poll /train/status/{job_id}"}


@app.get("/train/status/{job_id}", tags=["Training"])
def training_status(job_id: str):
    """
    Poll training job status.
    Returns: pending | running | done | failed
    On done: includes model metrics and comparison.
    """
    job = JOB_REGISTRY.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail=f"Job {job_id} not found.")
    return {"job_id": job_id, **job}


# ═══════════════════════════════════════════════════════════════════════════════
# METRICS & MODEL INFO
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/metrics", tags=["Model"])
def get_metrics():
    if not os.path.exists(METRICS_PATH):
        raise HTTPException(status_code=404, detail="No trained model. Upload a CSV and POST /train first.")
    with open(METRICS_PATH) as f:
        return json.load(f)


@app.get("/feature_importance", tags=["Model"])
def feature_importance():
    _require_model()
    model, features = load_saved_model(MODEL_PATH)
    return {"feature_importance": get_feature_importance(model, features)}


# ═══════════════════════════════════════════════════════════════════════════════
# POLICY RULES
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/rules", tags=["Rules"])
def get_rules():
    _require_model()
    model, features = load_saved_model(MODEL_PATH)
    rules = extract_rules(model, features)
    return {"count": len(rules), "rules": rules, "formatted": format_rules(rules)}


# ═══════════════════════════════════════════════════════════════════════════════
# ANOMALY DETECTION
# ═══════════════════════════════════════════════════════════════════════════════

@app.get("/anomalies", tags=["Analysis"])
def anomalies():
    _require_model()
    _require_data()
    X, y, _ = load_data(DATA_PATH)
    model, _ = load_saved_model(MODEL_PATH)
    result   = detect_anomalies(model, X, y)
    return {
        "fp_count":        result["fp_count"],
        "fn_count":        result["fn_count"],
        "false_positives": result["false_positives"].to_dict(orient="records"),
        "false_negatives": result["false_negatives"].to_dict(orient="records"),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# SIMULATE ACCESS — protected endpoint (requires JWT)
# ═══════════════════════════════════════════════════════════════════════════════

from pydantic import BaseModel

class SimulateRequest(BaseModel):
    features: dict


@app.post("/simulate", tags=["Simulate"])
def simulate(
    req: SimulateRequest,
    current_user: User = Depends(get_current_user),
):
    """
    Predict access decision for a given set of feature values.
    Requires authentication — only authorised users can query the model.
    """
    _require_model()
    logger.info(f"Simulate request user={current_user.username} features={req.features}")
    model, features = load_saved_model(MODEL_PATH)
    return simulate_access(model, features, req.features)


# ═══════════════════════════════════════════════════════════════════════════════
# HELPERS
# ═══════════════════════════════════════════════════════════════════════════════

def _require_model():
    if not os.path.exists(MODEL_PATH):
        raise HTTPException(status_code=404, detail="No trained model found. Train first via POST /train.")

def _require_data():
    if not os.path.exists(DATA_PATH):
        raise HTTPException(status_code=404, detail="No dataset found. Upload via POST /train.")
