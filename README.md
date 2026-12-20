# SafeGate AI — Responsible Gaming & Self-Harm Prevention Gatekeeper

A 1st-year engineering Deep Learning + Full-Stack Web Application designed to protect vulnerable users from gambling-induced financial ruin and suicide by evaluating behavioral, financial, and emotional **fitness to play** *before* unlocking wagering/deposit access.

**Repository:** https://github.com/ShaswatJha1802/pro1  
**Live Demo (Hugging Face Space):** https://huggingface.co/spaces/CodePaglu/pro1

> **Disclaimer:** This is an educational & preventive engineering prototype using synthetic behavioral data. It is not a substitute for professional medical or clinical diagnosis. If you or someone you know is in distress, call **14416** (India Tele-MANAS), **1800-599-0019** (KIRAN), or **988** (US/Canada).

---

## Dual-Mode Architecture (Runs Both Locally & 100% Free Static Hosting)
1. **Full-Stack FastAPI + TensorFlow Mode (`app.py`)**:
   - Runs `model/safegate_nn.keras` (`Input(10) → Dense(64) → Dense(32) → Dense(16) → Dense(3)`) + `StandardScaler`, counterfactual XAI attribution, and SQLite audit logging (`data/assessments.db`).
2. **Static Browser Neural Network Mode (`index.html` + `static/model_bundle.json`)**:
   - Exports the exact trained Keras weights & scaler parameters (`37 KB`) so the same neural network forward pass, Hybrid AI safety overrides, XAI drivers, and charts run directly in the browser on **GitHub Pages** or **Hugging Face Static Spaces** — **no paid Docker tier required**.

---

## Option 1: Publish Free on GitHub Pages (2 Clicks)
1. Open **https://github.com/ShaswatJha1802/pro1/settings/pages**
2. Under **Build and deployment → Source**, choose **Deploy from a branch**.
3. Select **Branch: `main`** and folder **`/ (root)`**, then click **Save**.
4. Wait ~1 minute and open **`https://shaswatjha1802.github.io/pro1/`**.

## Option 2: Publish Free on Hugging Face Spaces (Static SDK)
1. Go to **https://huggingface.co/new-space**.
2. Choose **Static** (Free) as the Space SDK and create the Space.
3. Upload `index.html` and the `static/` folder (`app.js`, `styles.css`, `model_bundle.json`) — or push `main` to your Space repository.

---

## Run Locally (Python + FastAPI + SQLite)
```powershell
pip install -r requirements.txt
python app.py
```
Then open **http://127.0.0.1:8000** in your browser. *(To retrain the Keras model and regenerate `static/model_bundle.json`, run `python model/train_model.py`.)*
