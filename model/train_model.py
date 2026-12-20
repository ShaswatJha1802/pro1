"""
SafeGate AI — Deep Learning Risk Assessment Model Trainer
-------------------------------------------------------
Generates a synthetic, ground-level responsible-gaming & mental-distress dataset
based on behavioral, financial, and emotional indicators, then trains a
TensorFlow/Keras Multi-Layer Perceptron (MLP) neural network to classify
whether a user is FIT, AT-RISK (Cool-Down), or UNFIT (Critical Intervention).

Saves:
  - data/gambling_fitness_data.csv
  - model/safegate_nn.keras
  - model/scaler.joblib
  - model/metrics.json
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "model"

FEATURE_NAMES = [
    "spend_to_income_pct",        # % of monthly income spent on gambling (0 - 100)
    "loss_chasing_score",         # Tendency to bet more after losing (0 - 10)
    "late_night_sessions",        # Sessions between 11 PM - 5 AM in last 14 days (0 - 14)
    "session_hours_per_day",      # Average daily hours on gambling apps (0 - 16)
    "borrowed_money_flag",        # Borrowed/loaned/sold items to bet (0 or 1)
    "sleep_deprivation_score",    # Fatigue / sleeplessness level (0 - 10)
    "emotional_distress_score",   # Guilt, hopelessness, panic, depression (0 - 10)
    "impulsivity_spike",          # Sudden bet-size escalation in one session (0 - 10)
    "self_harm_ideation_flag",    # Expressed hopelessness or self-harm thoughts (0 or 1)
    "consecutive_loss_days",      # Days in current losing streak (0 - 30)
]

CLASS_LABELS = {
    0: "FIT",
    1: "AT_RISK",
    2: "UNFIT_CRITICAL",
}


def generate_synthetic_dataset(n_samples: int = 3600, seed: int = 42) -> pd.DataFrame:
    """
    Create realistic ground-level behavioral profiles across three risk tiers:
      - Class 0 (FIT): Healthy recreational bounds
      - Class 1 (AT_RISK): Early loss-chasing, financial strain, late nights
      - Class 2 (UNFIT_CRITICAL): Severe debt/borrowing, acute distress, self-harm risk
    Includes realistic overlap and noise so the neural network learns smooth boundaries.
    """
    rng = np.random.default_rng(seed)
    per_class = n_samples // 3

    rows = []

    # --- Class 0: FIT / Low Risk ---
    for _ in range(per_class):
        spend_pct = np.clip(rng.normal(9, 6.5), 0, 32)
        loss_chase = np.clip(rng.normal(2.0, 1.5), 0, 6.5)
        late_nights = int(np.clip(rng.poisson(1.1), 0, 6))
        hours_day = np.clip(rng.normal(0.9, 0.7), 0.1, 3.8)
        borrowed = int(rng.random() < 0.04)
        sleep_dep = np.clip(rng.normal(2.2, 1.5), 0, 6.5)
        distress = np.clip(rng.normal(1.8, 1.4), 0, 5.8)
        impulsivity = np.clip(rng.normal(2.0, 1.5), 0, 6.5)
        self_harm = 0
        loss_days = int(np.clip(rng.poisson(1.6), 0, 8))
        rows.append([
            round(float(spend_pct), 2),
            round(float(loss_chase), 2),
            late_nights,
            round(float(hours_day), 2),
            borrowed,
            round(float(sleep_dep), 2),
            round(float(distress), 2),
            round(float(impulsivity), 2),
            self_harm,
            loss_days,
            0,
        ])

    # --- Class 1: AT_RISK / Cool-Down Recommended ---
    for _ in range(per_class):
        spend_pct = np.clip(rng.normal(28, 14), 6, 68)
        loss_chase = np.clip(rng.normal(5.1, 1.9), 1.0, 9.0)
        late_nights = int(np.clip(rng.normal(4.6, 2.6), 0, 12))
        hours_day = np.clip(rng.normal(3.4, 1.7), 0.5, 9.5)
        borrowed = int(rng.random() < 0.28)
        sleep_dep = np.clip(rng.normal(5.0, 1.9), 1.0, 9.0)
        distress = np.clip(rng.normal(4.8, 1.8), 1.0, 8.5)
        impulsivity = np.clip(rng.normal(5.1, 1.9), 1.0, 9.0)
        self_harm = 0
        loss_days = int(np.clip(rng.normal(6.5, 3.8), 0, 19))
        rows.append([
            round(float(spend_pct), 2),
            round(float(loss_chase), 2),
            late_nights,
            round(float(hours_day), 2),
            borrowed,
            round(float(sleep_dep), 2),
            round(float(distress), 2),
            round(float(impulsivity), 2),
            self_harm,
            loss_days,
            1,
        ])

    # --- Class 2: UNFIT_CRITICAL / Hard Intervention ---
    for _ in range(per_class):
        spend_pct = np.clip(rng.normal(64, 20), 22, 100)
        loss_chase = np.clip(rng.normal(7.9, 1.6), 3.8, 10)
        late_nights = int(np.clip(rng.normal(9.0, 3.0), 2, 14))
        hours_day = np.clip(rng.normal(7.4, 3.1), 2.0, 16.0)
        borrowed = int(rng.random() < 0.80)
        sleep_dep = np.clip(rng.normal(7.8, 1.7), 3.5, 10)
        distress = np.clip(rng.normal(8.1, 1.5), 4.2, 10)
        impulsivity = np.clip(rng.normal(7.9, 1.7), 3.5, 10)
        self_harm = int(rng.random() < 0.55)
        loss_days = int(np.clip(rng.normal(13.5, 6.0), 3, 30))
        rows.append([
            round(float(spend_pct), 2),
            round(float(loss_chase), 2),
            late_nights,
            round(float(hours_day), 2),
            borrowed,
            round(float(sleep_dep), 2),
            round(float(distress), 2),
            round(float(impulsivity), 2),
            self_harm,
            loss_days,
            2,
        ])

    df = pd.DataFrame(rows, columns=FEATURE_NAMES + ["risk_class"])
    df = df.sample(frac=1.0, random_state=seed).reset_index(drop=True)
    return df


def build_neural_network(input_dim: int, num_classes: int = 3) -> keras.Model:
    """Build a compact, well-regularized Multi-Layer Perceptron (MLP)."""
    model = keras.Sequential(
        [
            layers.Input(shape=(input_dim,), name="behavioral_features"),
            layers.Dense(64, activation="relu", name="hidden_dense_1"),
            layers.Dropout(0.20, name="dropout_1"),
            layers.Dense(32, activation="relu", name="hidden_dense_2"),
            layers.Dropout(0.15, name="dropout_2"),
            layers.Dense(16, activation="relu", name="hidden_dense_3"),
            layers.Dense(num_classes, activation="softmax", name="risk_output"),
        ],
        name="SafeGate_MLP",
    )
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=0.0015),
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"],
    )
    return model


def train_and_save() -> dict:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    tf.keras.utils.set_random_seed(42)

    print("1/4 Generating synthetic responsible-gaming & mental-health dataset...")
    df = generate_synthetic_dataset(n_samples=3600, seed=42)
    csv_path = DATA_DIR / "gambling_fitness_data.csv"
    df.to_csv(csv_path, index=False)
    print(f"    Saved {len(df)} records to {csv_path}")

    X = df[FEATURE_NAMES].values.astype(np.float32)
    y = df["risk_class"].values.astype(np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    scaler_path = MODEL_DIR / "scaler.joblib"
    joblib.dump(scaler, scaler_path)

    print("2/4 Building and training Keras Deep Neural Network (MLP)...")
    model = build_neural_network(input_dim=len(FEATURE_NAMES), num_classes=3)

    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=6, restore_best_weights=True
    )

    history = model.fit(
        X_train_scaled,
        y_train,
        validation_split=0.15,
        epochs=35,
        batch_size=32,
        callbacks=[early_stop],
        verbose=0,
    )

    model_path = MODEL_DIR / "safegate_nn.keras"
    model.save(model_path)
    print(f"    Saved Keras model to {model_path}")

    print("3/4 Evaluating on held-out test set...")
    y_probs = model.predict(X_test_scaled, verbose=0)
    y_pred = np.argmax(y_probs, axis=1)

    acc = float(accuracy_score(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred).tolist()
    report = classification_report(
        y_test,
        y_pred,
        target_names=[CLASS_LABELS[i] for i in range(3)],
        output_dict=True,
    )

    metrics = {
        "model_name": "SafeGate MLP (TensorFlow / Keras)",
        "architecture": [
            {"layer": "Input", "units": len(FEATURE_NAMES), "activation": "linear"},
            {"layer": "Dense 1", "units": 64, "activation": "ReLU + Dropout(0.20)"},
            {"layer": "Dense 2", "units": 32, "activation": "ReLU + Dropout(0.15)"},
            {"layer": "Dense 3", "units": 16, "activation": "ReLU"},
            {"layer": "Output", "units": 3, "activation": "Softmax"},
        ],
        "total_parameters": int(model.count_params()),
        "dataset_size": int(len(df)),
        "train_size": int(len(X_train)),
        "test_size": int(len(X_test)),
        "epochs_trained": len(history.history["loss"]),
        "test_accuracy": round(acc, 4),
        "confusion_matrix": cm,
        "class_labels": [CLASS_LABELS[i] for i in range(3)],
        "classification_report": report,
        "history": {
            "accuracy": [round(float(v), 4) for v in history.history["accuracy"]],
            "val_accuracy": [round(float(v), 4) for v in history.history["val_accuracy"]],
            "loss": [round(float(v), 4) for v in history.history["loss"]],
            "val_loss": [round(float(v), 4) for v in history.history["val_loss"]],
        },
        "feature_names": FEATURE_NAMES,
        "feature_means": [round(float(v), 4) for v in scaler.mean_],
        "feature_scales": [round(float(v), 4) for v in scaler.scale_],
    }

    metrics_path = MODEL_DIR / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    export_browser_bundle(model, scaler, metrics)

    print(f"4/4 Done! Test Accuracy: {acc * 100:.2f}% | Metrics saved to {metrics_path}")
    return metrics


def export_browser_bundle(model: keras.Model, scaler: StandardScaler, metrics: dict) -> Path:
    """Export trained Keras Dense layers & scaler params so browser JS runs identical inference."""
    static_dir = BASE_DIR / "static"
    static_dir.mkdir(parents=True, exist_ok=True)

    dense_layers = []
    for layer in model.layers:
        if isinstance(layer, layers.Dense):
            w, b = layer.get_weights()
            act = layer.activation.__name__
            dense_layers.append(
                {
                    "name": layer.name,
                    "activation": act,
                    "weights": [[round(float(val), 6) for val in row] for row in w],
                    "bias": [round(float(val), 6) for val in b],
                }
            )

    bundle = {
        "model_name": metrics["model_name"],
        "feature_names": FEATURE_NAMES,
        "class_labels": [CLASS_LABELS[i] for i in range(3)],
        "scaler": {
            "mean": [round(float(v), 6) for v in scaler.mean_],
            "scale": [round(float(v), 6) for v in scaler.scale_],
        },
        "layers": dense_layers,
        "metrics": metrics,
    }

    bundle_path = static_dir / "model_bundle.json"
    with open(bundle_path, "w", encoding="utf-8") as f:
        json.dump(bundle, f)
    print(f"    Exported browser NN weights to {bundle_path}")
    return bundle_path


def export_existing_model_bundle() -> Path:
    """Export browser bundle from the already-trained model artifacts on disk."""
    model = keras.models.load_model(MODEL_DIR / "safegate_nn.keras")
    scaler = joblib.load(MODEL_DIR / "scaler.joblib")
    with open(MODEL_DIR / "metrics.json", "r", encoding="utf-8") as f:
        metrics = json.load(f)
    return export_browser_bundle(model, scaler, metrics)


if __name__ == "__main__":
    train_and_save()
