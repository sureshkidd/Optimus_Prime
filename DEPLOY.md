# Deploying to Render

This guide takes you from a local working model to a live URL you can share with management.

---

## What you're deploying

| File | Purpose |
|---|---|
| `app.py` | FastAPI server — loads the model once, serves the frontend, handles `/predict` |
| `templates/index.html` | Browser UI with preset specs and results table |
| `artifacts/` | Trained model weights and scalers (committed to the repo) |
| `render.yaml` | Tells Render how to build and start the service |

---

## Step 1 — Create a GitHub repository

1. Go to [github.com/new](https://github.com/new) and create a **private** repo (e.g. `transformer-predictor`).
2. In this project folder, run:

```powershell
git init
git add .
git commit -m "initial: transformer predictor app"
git branch -M main
git remote add origin https://github.com/<your-username>/transformer-predictor.git
git push -u origin main
```

> **Note on artifact size** — the `artifacts/` folder contains `.pt` and `.pkl` files.  
> If total size > 100 MB, use [Git LFS](https://git-lfs.com/) before pushing:
> ```powershell
> git lfs install
> git lfs track "artifacts/*.pt" "artifacts/*.pkl"
> git add .gitattributes
> git commit -m "track artifacts with LFS"
> ```

---

## Step 2 — Connect to Render

1. Go to [dashboard.render.com](https://dashboard.render.com) and sign in (free account works).
2. Click **New → Web Service**.
3. Click **Connect a repository** and authorise GitHub, then select `transformer-predictor`.
4. Render will auto-detect `render.yaml`. Confirm the settings:

   | Setting | Value |
   |---|---|
   | Runtime | Python 3 |
   | Build command | `pip install -r requirements.txt` |
   | Start command | `uvicorn app:app --host 0.0.0.0 --port $PORT` |
   | Plan | **Standard** (2 GB RAM — do not use Free; PyTorch needs ~1.2 GB) |
   | Region | Singapore (or whichever is closest to your team) |

5. Under **Environment Variables**, confirm `ARTIFACT_DIR = artifacts` is set (render.yaml sets this automatically).
6. Click **Create Web Service**. The first build takes ~4–6 minutes.

---

## Step 3 — Share the URL

Once the build goes green, Render gives you a URL like:

```
https://transformer-predictor.onrender.com
```

Share that link. No login is required by default — the page loads straight to the prediction form.

---

## Updating the model

Whenever you retrain and get new `.pkl` / `.pt` artifacts:

```powershell
git add artifacts/
git commit -m "update: retrained model artifacts"
git push
```

Render redeploys automatically on every push to `main`.

---

## Updating material rates without retraining

The form lets users type current market rates (CRGO steel, Cu, oil, etc.) directly — no code change needed. The model was trained to accept live prices as inputs, so changing them updates the cost prediction instantly.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| Build fails: `torch not found` | Confirm `torch>=2.2.0` is in `requirements.txt` and the plan has enough RAM |
| `503 Service Unavailable` on first request | The service is still loading artifacts (~15 s on cold start). Refresh once. |
| `500 Prediction failed: ...` | Check Render logs (Dashboard → your service → Logs). Usually a missing artifact file. |
| App crashes immediately | Free plan has 512 MB RAM — upgrade to Standard (2 GB). |
| Artifact files too large for GitHub | Use Git LFS (see Step 1 note above). |

---

## Local test before pushing

```powershell
# install deps
pip install -r requirements.txt

# run locally
python app.py
# open http://localhost:8000
```
