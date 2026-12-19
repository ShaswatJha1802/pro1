# SafeGate AI — Responsible Gaming & Self-Harm Prevention Gatekeeper

A 1st-year engineering Deep Learning + Full-Stack Web Application designed to protect vulnerable users from gambling-induced financial ruin and suicide by evaluating behavioral, financial, and emotional **fitness to play** *before* unlocking wagering/deposit access.

**Repository:** https://github.com/ShaswatJha1802/pro1

> **Disclaimer:** This is an educational & preventive engineering prototype using synthetic behavioral data. It is not a substitute for professional medical or clinical diagnosis. If you or someone you know is in distress, call **14416** (India Tele-MANAS), **1800-599-0019** (KIRAN), or **988** (US/Canada).

---

## Key Features
1. **Genuine Deep Learning Model (`model/train_model.py`)**:
   - Generates a 3,600-sample behavioral dataset (`data/gambling_fitness_data.csv`) across 10 ground-level indicators (income spend %, loss-chasing urge, late-night sessions, daily duration, borrowed funds, sleep deprivation, emotional distress, bet-size impulsivity, self-harm indicator, and loss streak days).
   - Trains a **TensorFlow/Keras Multi-Layer Perceptron (`SafeGate_MLP`)**: `Input(10) → Dense(64, ReLU) + Dropout(0.20) → Dense(32, ReLU) + Dropout(0.15) → Dense(16, ReLU) → Dense(3, Softmax)` across 3 tiers: `FIT`, `AT_RISK`, and `UNFIT_CRITICAL`.
2. **Hybrid AI Safety Guardrails (`app.py`)**:
   - Combines probabilistic Deep Learning softmax outputs with **deterministic safety rules** so explicit self-harm or severe crisis indicators always trigger an immediate protective lock.
3. **Explainable AI (XAI) Attribution**:
   - Runs counterfactual perturbation sensitivity in a single batched Keras forward pass to show *why* a user was allowed, paused, or blocked.
4. **Interactive Care & Grounding Mode (`static/`)**:
   - **Simulated Gambling Site Gate Preview** showing how a platform locks deposits in real time.
   - **4-7-8 Guided Breathing Reset**, **24-hour Cooldown Timer**, **Trusted Contact Care Alert**, and **24/7 Verified Helplines**.
   - **Live Session Guardian Simulator**: Watches a late-night loss-chasing spiral step-by-step and auto-locks the session.
   - **Deep Learning Insights Tab**: Displays real training curves, parameter count, and test confusion matrix from `model/metrics.json`.
   - **SQLite Audit Log**: Persists anonymized screening events in `data/assessments.db` (or `$SAFEGATE_DATA_DIR/assessments.db`).

---

## Run Locally

1. **Install dependencies** (if not already installed):
   ```powershell
   pip install -r requirements.txt
   ```

2. **(Optional) Retrain the Deep Learning model** (pre-trained weights are already included in `model/`):
   ```powershell
   python model/train_model.py
   ```

3. **Start the FastAPI web server**:
   ```powershell
   python app.py
   ```

4. Open **http://127.0.0.1:8000** in your browser.

---

## Deploy Publicly from GitHub (No Localhost Needed)

Because this app runs a **Python + TensorFlow** backend, static hosts like GitHub Pages cannot execute the neural network. Instead, connect `https://github.com/ShaswatJha1802/pro1` to a Docker-capable host:

### Option A: Hugging Face Spaces (Free, 16 GB RAM — Recommended for TensorFlow)
1. Create a new Space on https://huggingface.co/new-space and choose **Docker** SDK (blank).
2. Connect/mirror this GitHub repository (or push to the Space remote) — the included `Dockerfile` listens on port `7860` automatically.
3. Your app gets a permanent public `https://huggingface.co/spaces/...` URL.

### Option B: Render (Blueprint via `render.yaml`)
1. Go to https://dashboard.render.com → **New +** → **Blueprint**.
2. Select `ShaswatJha1802/pro1`. Render reads `render.yaml` and builds from `Dockerfile` automatically.

### Option C: Railway / Fly.io
- Both auto-detect `Dockerfile` / `Procfile` and inject `$PORT`, which `app.py` reads automatically.
