"""
SafeGate AI — Responsible Gaming Fitness & Suicide-Prevention Guardrail Server
-----------------------------------------------------------------------------
FastAPI backend serving:
  1. Pre-Play Deep Learning Fitness Assessment (Keras MLP + Hybrid Safety Guardrails)
  2. Counterfactual Perturbation Explainability (shows *why* the NN flagged a user)
  3. Live Session Guardian Simulation endpoint
  4. Real-time Model Architecture & Training Metrics endpoint
  5. SQLite anonymized audit logging & Crisis Helpline directory
"""

from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf

from model.train_model import CLASS_LABELS, FEATURE_NAMES, train_and_save

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("SAFEGATE_DATA_DIR", str(BASE_DIR / "data")))
MODEL_DIR = BASE_DIR / "model"
STATIC_DIR = BASE_DIR / "static"
DB_PATH = DATA_DIR / "assessments.db"

MODEL_PATH = MODEL_DIR / "safegate_nn.keras"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
METRICS_PATH = MODEL_DIR / "metrics.json"

# Healthy baseline vector used for counterfactual XAI attribution
HEALTHY_BASELINE = {
    "spend_to_income_pct": 4.0,
    "loss_chasing_score": 1.0,
    "late_night_sessions": 0.0,
    "session_hours_per_day": 0.5,
    "borrowed_money_flag": 0.0,
    "sleep_deprivation_score": 1.5,
    "emotional_distress_score": 1.0,
    "impulsivity_spike": 1.0,
    "self_harm_ideation_flag": 0.0,
    "consecutive_loss_days": 0.0,
}

FEATURE_LABELS = {
    "spend_to_income_pct": "Monthly Income Spent (%)",
    "loss_chasing_score": "Loss-Chasing Urge",
    "late_night_sessions": "Late-Night Sessions (11 PM–5 AM)",
    "session_hours_per_day": "Daily Gambling Duration (hrs)",
    "borrowed_money_flag": "Borrowed / Loaned Money",
    "sleep_deprivation_score": "Sleep Deprivation",
    "emotional_distress_score": "Emotional Distress / Hopelessness",
    "impulsivity_spike": "Sudden Bet-Size Escalation",
    "self_harm_ideation_flag": "Self-Harm / Crisis Indicator",
    "consecutive_loss_days": "Consecutive Loss Streak (days)",
}

CRISIS_HELPLINES = [
    {
        "region": "India (24/7 Mental Health)",
        "name": "Tele-MANAS (Govt. of India)",
        "contact": "14416 or 1800-891-4416",
        "note": "Free, confidential 24/7 counseling in 20+ languages.",
    },
    {
        "region": "India (Suicide Prevention)",
        "name": "KIRAN Helpline",
        "contact": "1800-599-0019",
        "note": "National toll-free mental health & crisis support.",
    },
    {
        "region": "USA & Canada",
        "name": "988 Suicide & Crisis Lifeline",
        "contact": "Call or Text 988",
        "note": "Free, confidential support 24/7; Problem Gambling Helpline: 1-800-GAMBLER.",
    },
    {
        "region": "United Kingdom",
        "name": "Samaritans & NHS Mental Health",
        "contact": "116 123 (Samaritans) / 111 (NHS)",
        "note": "Free 24/7 confidential listening & crisis care.",
    },
    {
        "region": "Global Directory",
        "name": "Find A Helpline",
        "contact": "https://findahelpline.com",
        "note": "Verified free & confidential helplines in 130+ countries.",
    },
]

DEMO_SCENARIOS = [
    {
        "id": "fit_casual",
        "title": "Casual Weekend Player",
        "subtitle": "Small entertainment budget, good sleep, calm mood",
        "expected": "FIT",
        "data": {
            "spend_to_income_pct": 5.0,
            "loss_chasing_score": 1.2,
            "late_night_sessions": 0,
            "session_hours_per_day": 0.5,
            "borrowed_money_flag": 0,
            "sleep_deprivation_score": 1.5,
            "emotional_distress_score": 1.0,
            "impulsivity_spike": 1.0,
            "self_harm_ideation_flag": 0,
            "consecutive_loss_days": 1,
        },
    },
    {
        "id": "at_risk_chaser",
        "title": "Late-Night Loss Chaser",
        "subtitle": "Playing at 2 AM after 6 days of losses, rising frustration",
        "expected": "AT_RISK",
        "data": {
            "spend_to_income_pct": 32.0,
            "loss_chasing_score": 6.5,
            "late_night_sessions": 6,
            "session_hours_per_day": 3.8,
            "borrowed_money_flag": 0,
            "sleep_deprivation_score": 6.0,
            "emotional_distress_score": 5.5,
            "impulsivity_spike": 6.2,
            "self_harm_ideation_flag": 0,
            "consecutive_loss_days": 7,
        },
    },
    {
        "id": "debt_spiral",
        "title": "College Student in Debt Spiral",
        "subtitle": "Borrowed hostel/tuition money, severe sleep loss & panic",
        "expected": "UNFIT_CRITICAL",
        "data": {
            "spend_to_income_pct": 74.0,
            "loss_chasing_score": 8.8,
            "late_night_sessions": 10,
            "session_hours_per_day": 7.5,
            "borrowed_money_flag": 1,
            "sleep_deprivation_score": 8.5,
            "emotional_distress_score": 8.4,
            "impulsivity_spike": 8.6,
            "self_harm_ideation_flag": 0,
            "consecutive_loss_days": 15,
        },
    },
    {
        "id": "acute_crisis",
        "title": "Acute Crisis / Self-Harm Risk",
        "subtitle": "Feels trapped after heavy losses; immediate human safety override",
        "expected": "UNFIT_CRITICAL",
        "data": {
            "spend_to_income_pct": 85.0,
            "loss_chasing_score": 9.2,
            "late_night_sessions": 12,
            "session_hours_per_day": 9.5,
            "borrowed_money_flag": 1,
            "sleep_deprivation_score": 9.2,
            "emotional_distress_score": 9.6,
            "impulsivity_spike": 9.0,
            "self_harm_ideation_flag": 1,
            "consecutive_loss_days": 21,
        },
    },
]


class AssessmentInput(BaseModel):
    spend_to_income_pct: float = Field(..., ge=0, le=100)
    loss_chasing_score: float = Field(..., ge=0, le=10)
    late_night_sessions: int = Field(..., ge=0, le=14)
    session_hours_per_day: float = Field(..., ge=0, le=16)
    borrowed_money_flag: int = Field(..., ge=0, le=1)
    sleep_deprivation_score: float = Field(..., ge=0, le=10)
    emotional_distress_score: float = Field(..., ge=0, le=10)
    impulsivity_spike: float = Field(..., ge=0, le=10)
    self_harm_ideation_flag: int = Field(..., ge=0, le=1)
    consecutive_loss_days: int = Field(..., ge=0, le=30)
    context_label: str = Field(default="Manual Assessment", max_length=80)


def init_db() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS assessments (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                context_label TEXT NOT NULL,
                verdict TEXT NOT NULL,
                risk_score REAL NOT NULL,
                override_triggered INTEGER NOT NULL,
                top_driver TEXT NOT NULL,
                spend_to_income_pct REAL NOT NULL,
                emotional_distress_score REAL NOT NULL,
                self_harm_ideation_flag INTEGER NOT NULL
            )
            """
        )
        conn.commit()


def ensure_model_loaded() -> tuple[tf.keras.Model, Any, dict]:
    if not (MODEL_PATH.exists() and SCALER_PATH.exists() and METRICS_PATH.exists()):
        train_and_save()
    model = tf.keras.models.load_model(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return model, scaler, metrics


init_db()
NN_MODEL, FEATURE_SCALER, MODEL_METRICS = ensure_model_loaded()

app = FastAPI(
    title="SafeGate AI",
    description="Deep Learning Pre-Play Fitness Gatekeeper & Self-Harm Prevention Engine",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


def compute_explainability(raw_vec: np.ndarray, base_danger_prob: float) -> list[dict]:
    """
    Perturbation-based XAI:
    Measures how much each input feature increases danger probability (AT_RISK + UNFIT)
    compared to a healthy baseline value. Batched into a single Keras forward pass.
    """
    baseline_vec = np.array(
        [HEALTHY_BASELINE[name] for name in FEATURE_NAMES], dtype=np.float32
    )
    perturbed_batch = np.tile(raw_vec, (len(FEATURE_NAMES), 1))
    for idx in range(len(FEATURE_NAMES)):
        perturbed_batch[idx, idx] = baseline_vec[idx]

    scaled_batch = FEATURE_SCALER.transform(perturbed_batch)
    probs_batch = NN_MODEL.predict(scaled_batch, verbose=0)

    contributions = []
    for idx, name in enumerate(FEATURE_NAMES):
        perturbed_danger = float(probs_batch[idx, 1] * 0.45 + probs_batch[idx, 2])
        delta = max(0.0, base_danger_prob - perturbed_danger)
        contributions.append(
            {
                "feature": name,
                "label": FEATURE_LABELS[name],
                "value": round(float(raw_vec[idx]), 2),
                "impact": round(delta * 100.0, 2),
            }
        )

    total_impact = sum(item["impact"] for item in contributions)
    for item in contributions:
        item["share_pct"] = (
            round((item["impact"] / total_impact) * 100.0, 1)
            if total_impact > 0.01
            else 0.0
        )

    contributions.sort(key=lambda x: x["impact"], reverse=True)
    return contributions


def evaluate_fitness(payload: AssessmentInput) -> dict:
    raw_values = [getattr(payload, name) for name in FEATURE_NAMES]
    raw_vec = np.array(raw_values, dtype=np.float32)
    scaled_vec = FEATURE_SCALER.transform(raw_vec.reshape(1, -1))

    probs = NN_MODEL.predict(scaled_vec, verbose=0)[0]
    prob_fit = float(probs[0])
    prob_at_risk = float(probs[1])
    prob_critical = float(probs[2])

    nn_class = int(np.argmax(probs))
    verdict = CLASS_LABELS[nn_class]

    # Composite 0-100 risk score weighted toward critical distress
    risk_score = round(min(100.0, (prob_at_risk * 52.0 + prob_critical * 100.0)), 1)

    # Deterministic Hybrid AI Safety Overrides (never rely solely on probabilistic ML for self-harm)
    override_triggered = False
    override_reason = None

    if payload.self_harm_ideation_flag == 1:
        verdict = "UNFIT_CRITICAL"
        risk_score = max(risk_score, 96.0)
        override_triggered = True
        override_reason = (
            "Crisis safety rule triggered: self-harm / acute hopelessness indicator present. "
            "Immediate access lock and human support activated."
        )
    elif payload.emotional_distress_score >= 9.0 and payload.borrowed_money_flag == 1:
        verdict = "UNFIT_CRITICAL"
        risk_score = max(risk_score, 90.0)
        override_triggered = True
        override_reason = (
            "Safety rule triggered: extreme emotional distress combined with borrowed funds."
        )

    base_danger = float(prob_at_risk * 0.45 + prob_critical)
    drivers = compute_explainability(raw_vec, base_danger)
    top_driver = drivers[0]["label"] if drivers else "Balanced Profile"

    if verdict == "FIT":
        action_plan = {
            "gate_status": "ALLOWED",
            "badge": "Fit to Play — Low Risk",
            "cooldown_minutes": 0,
            "summary": (
                "No acute financial strain or emotional distress signals detected. "
                "Standard budget reminders remain active."
            ),
            "recommendations": [
                "Keep a fixed hard deposit cap before starting.",
                "Set a 45-minute reality-check alarm.",
                "Stop immediately if your mood turns frustrated.",
            ],
        }
    elif verdict == "AT_RISK":
        action_plan = {
            "gate_status": "COOL_DOWN",
            "badge": "At-Risk — Mandatory Cool-Down",
            "cooldown_minutes": 30,
            "summary": (
                "Early warning signs of loss-chasing, fatigue, or financial strain detected. "
                "Wagering access paused for 30 minutes to prevent impulsive escalation."
            ),
            "recommendations": [
                "Step away from screens and complete the 4-7-8 breathing reset.",
                "Do not deposit more to recover today's losses.",
                "Enable a 24-hour deposit limit before returning.",
            ],
        }
    else:
        action_plan = {
            "gate_status": "BLOCKED",
            "badge": "Unfit — Protective Block & Care Mode",
            "cooldown_minutes": 1440,
            "summary": (
                "High risk of severe financial harm or emotional crisis detected. "
                "Gambling access is locked for 24 hours. You are not alone — real help is available right now."
            ),
            "recommendations": [
                "Reach out to a free, confidential helpline below right now.",
                "Use the 'Notify Trusted Contact' option to talk with someone you trust.",
                "Activate bank/UPI gambling merchant blocks and device self-exclusion.",
            ],
        }

    # Log anonymized screening record to SQLite
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO assessments (
                created_at, context_label, verdict, risk_score,
                override_triggered, top_driver, spend_to_income_pct,
                emotional_distress_score, self_harm_ideation_flag
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                payload.context_label,
                verdict,
                risk_score,
                int(override_triggered),
                top_driver,
                payload.spend_to_income_pct,
                payload.emotional_distress_score,
                payload.self_harm_ideation_flag,
            ),
        )
        conn.commit()

    return {
        "verdict": verdict,
        "risk_score": risk_score,
        "probabilities": {
            "FIT": round(prob_fit * 100.0, 2),
            "AT_RISK": round(prob_at_risk * 100.0, 2),
            "UNFIT_CRITICAL": round(prob_critical * 100.0, 2),
        },
        "override_triggered": override_triggered,
        "override_reason": override_reason,
        "top_drivers": drivers[:5],
        "all_drivers": drivers,
        "action_plan": action_plan,
        "helplines": CRISIS_HELPLINES if verdict != "FIT" else [],
        "assessed_at": created_at,
    }


@app.get("/api/health")
def health_check() -> dict:
    return {
        "status": "ok",
        "model": MODEL_METRICS.get("model_name"),
        "test_accuracy": MODEL_METRICS.get("test_accuracy"),
    }


@app.post("/api/assess")
def assess_user(payload: AssessmentInput) -> dict:
    try:
        return evaluate_fitness(payload)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Inference error: {exc}") from exc


@app.get("/api/model-stats")
def get_model_stats() -> dict:
    return MODEL_METRICS


@app.get("/api/scenarios")
def get_scenarios() -> dict:
    return {"scenarios": DEMO_SCENARIOS}


@app.get("/api/helplines")
def get_helplines() -> dict:
    return {"helplines": CRISIS_HELPLINES}


@app.get("/api/history")
def get_history(limit: int = 15) -> dict:
    safe_limit = max(1, min(limit, 100))
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            """
            SELECT id, created_at, context_label, verdict, risk_score,
                   override_triggered, top_driver, spend_to_income_pct,
                   emotional_distress_score, self_harm_ideation_flag
            FROM assessments
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()

        summary_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total,
                SUM(CASE WHEN verdict = 'FIT' THEN 1 ELSE 0 END) AS fit_count,
                SUM(CASE WHEN verdict = 'AT_RISK' THEN 1 ELSE 0 END) AS at_risk_count,
                SUM(CASE WHEN verdict = 'UNFIT_CRITICAL' THEN 1 ELSE 0 END) AS critical_count,
                SUM(override_triggered) AS overrides
            FROM assessments
            """
        ).fetchone()

    return {
        "records": [dict(r) for r in rows],
        "summary": {
            "total": summary_row["total"] or 0,
            "fit_count": summary_row["fit_count"] or 0,
            "at_risk_count": summary_row["at_risk_count"] or 0,
            "critical_count": summary_row["critical_count"] or 0,
            "overrides": summary_row["overrides"] or 0,
        },
    }


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


@app.get("/")
def serve_index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


if __name__ == "__main__":
    host = os.getenv("HOST", "0.0.0.0")
    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("app:app", host=host, port=port, reload=False)
