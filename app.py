"""
app.py — FastAPI web service for the Transformer Design Prediction model.

Loads all artifacts once at startup, then serves:
  GET  /          → HTML frontend (index.html)
  POST /predict   → JSON prediction API
"""

import os
import warnings
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi import Request
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# SCHEMA (kept in sync with predict.py / train_final.py)
# ---------------------------------------------------------------------------

ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", "artifacts")

_RAW_FEATURE_COLS = [
    "Rating", "HV_Line_Voltage", "LV_Line_Voltage", "Frequency",
    "Vector_Group", "Target_Pct_Impedance", "Cooling_Type", "Standard_BIL",
    "Conductor_Material", "Core_Grade", "Max_Flux_Density_max",
    "No_Load_Loss", "Load_Loss", "AMTSA1", "LV_Strip_Cu_SE",
    "HV_Wire_Cu_SE", "Capitalization",
    "Core_Area_min", "Core_Area_max",
    "Window_Height_min", "Window_Height_max",
    "Window_Width_min", "Window_Width_max",
    "Oil_Cost", "MS_Cost", "PS_Radiator_Cost",
    "Insulation_Cost", "Other_Material_Cost",
]
_ENG_FEATURE_COLS = [
    "log_Rating", "Rating_cbrt", "kVA_per_HV_kV", "volt_ratio",
    "Al_conductor_rate", "EMF_per_turn_proxy",
]
FEATURE_COLS = _RAW_FEATURE_COLS + _ENG_FEATURE_COLS  # 34 total

_PRIMARY_TARGET_COLS = [
    "Total_Cost", "Core_Width", "Flux_Density", "LV_Turns",
    "LV_Width_Dia", "LV_Thickness", "HV_Width_Dia",
    "LV_to_HV_Gap", "LV_Edge_Strip",
]
TARGET_COLS = _PRIMARY_TARGET_COLS + ["log_Total_Cost"]  # 10

CATEGORICAL_COLS = [
    "Frequency", "Vector_Group", "Cooling_Type",
    "Conductor_Material", "Core_Grade",
]

TARGET_UNITS = {
    "Total_Cost":    "INR",
    "Core_Width":    "mm",
    "Flux_Density":  "T",
    "LV_Turns":      "turns",
    "LV_Width_Dia":  "mm",
    "LV_Thickness":  "mm",
    "HV_Width_Dia":  "mm",
    "LV_to_HV_Gap":  "mm",
    "LV_Edge_Strip": "mm",
}

N_IN  = len(FEATURE_COLS)   # 34
N_OUT = len(TARGET_COLS)    # 10

# p5–p95 training ranges used for out-of-range warnings
_TYPICAL = {
    "Total_Cost":    (409_721,   56_435_784),
    "Core_Width":    (218,       1245),
    "Flux_Density":  (1.40,      1.70),
    "LV_Turns":      (2,         116),
    "LV_Width_Dia":  (14,        216),
    "LV_Thickness":  (2.7,       20.0),
    "HV_Width_Dia":  (5.0,       172),
    "LV_to_HV_Gap":  (25,        393),
    "LV_Edge_Strip": (3.8,       10.2),
}


# ---------------------------------------------------------------------------
# MLP ARCHITECTURE  — identical to predict.py so saved weights load correctly
# ---------------------------------------------------------------------------

class TransformerMLP(nn.Module):
    def __init__(self, hidden: list, dropout: float = 0.15):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(N_IN)
        layers, in_dim = [], N_IN
        for i, h in enumerate(hidden):
            layers += [
                nn.Linear(in_dim, h),
                nn.BatchNorm1d(h),
                nn.GELU(),
                nn.Dropout(dropout if i < len(hidden) // 2 else dropout * 0.67),
            ]
            in_dim = h
        self.final_dropout = layers.pop()
        self.shared_body   = nn.Sequential(*layers)
        self.output_head   = nn.Linear(in_dim, N_OUT)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        x               = self.input_bn(x)
        hidden_features = self.shared_body(x)
        x               = self.final_dropout(hidden_features)
        predictions     = self.output_head(x)
        return predictions, hidden_features


# ---------------------------------------------------------------------------
# FEATURE ENGINEERING
# ---------------------------------------------------------------------------

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["log_Rating"]    = np.log(df["Rating"].clip(lower=1.0))
    df["Rating_cbrt"]   = np.cbrt(df["Rating"])
    df["kVA_per_HV_kV"] = df["Rating"] / (df["HV_Line_Voltage"] / 1000.0).clip(lower=0.1)
    df["volt_ratio"]    = df["LV_Line_Voltage"] / df["HV_Line_Voltage"].clip(lower=1.0)
    df["Al_conductor_rate"] = df["LV_Strip_Cu_SE"] * 0.55
    freq    = df["Frequency"].apply(
        lambda x: float(x) if str(x).replace(".", "").isdigit() else 50.0
    )
    phi_max = (df["Core_Area_max"] / 1e6) * df["Max_Flux_Density_max"]
    df["EMF_per_turn_proxy"] = df["LV_Line_Voltage"] / (4.44 * freq * phi_max).clip(lower=1e-6)
    return df


# ---------------------------------------------------------------------------
# INFERENCE HELPERS
# ---------------------------------------------------------------------------

def _encode(df: pd.DataFrame, feature_scaler, label_encoders) -> np.ndarray:
    df = df.copy()
    for col in CATEGORICAL_COLS:
        le    = label_encoders[col]
        known = set(le.classes_)
        df[col] = df[col].astype(str).apply(
            lambda x: x if x in known else le.classes_[0]
        )
        df[col] = le.transform(df[col])
    return feature_scaler.transform(
        df[FEATURE_COLS].values.astype(np.float64)
    ).astype(np.float32)


def _inverse_transform_targets(y_sc: np.ndarray, target_scalers: dict) -> np.ndarray:
    y_orig = np.zeros_like(y_sc, dtype=np.float64)
    for i, col in enumerate(TARGET_COLS):
        sc = target_scalers[col]
        unscaled = sc.inverse_transform(y_sc[:, i:i+1]).ravel()
        if col == "Total_Cost":
            y_orig[:, i] = np.exp(unscaled)
        else:
            y_orig[:, i] = unscaled
    return y_orig


def _apply_blend(mlp_orig, xgb_a_orig, xgb_b_orig, blend_weights):
    n = mlp_orig.shape[0]
    blended = np.zeros((n, len(_PRIMARY_TARGET_COLS)), dtype=np.float64)
    for i, col in enumerate(_PRIMARY_TARGET_COLS):
        cfg = blend_weights[col]
        mw, aw, bw = cfg["mlp_w"], cfg["xgb_a_w"], cfg["xgb_b_w"]
        blended[:, i] = mw * mlp_orig[:, i] + aw * xgb_a_orig[:, i] + bw * xgb_b_orig[:, i]
    return blended


# ---------------------------------------------------------------------------
# APP STATE
# ---------------------------------------------------------------------------

class ModelState:
    mlp           = None
    xgb_model     = None
    xgb_geo       = None
    blend_weights = None
    feature_scaler = None
    target_scalers = None
    label_encoders = None
    device        = None
    ready         = False


state = ModelState()


def load_artifacts():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt = torch.load(
        os.path.join(ARTIFACT_DIR, "mlp_best.pt"),
        map_location=device,
        weights_only=False,
    )
    mlp = TransformerMLP(hidden=ckpt["hidden"], dropout=ckpt["dropout"])
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.to(device).eval()

    xgb_model      = joblib.load(os.path.join(ARTIFACT_DIR, "xgb_model.pkl"))
    feature_scaler = joblib.load(os.path.join(ARTIFACT_DIR, "feature_scaler.pkl"))
    label_encoders = joblib.load(os.path.join(ARTIFACT_DIR, "label_encoders.pkl"))

    # target_scalers saved as either target_scalers.pkl or target_scaler.pkl
    ts_path = os.path.join(ARTIFACT_DIR, "target_scalers.pkl")
    if not os.path.exists(ts_path):
        ts_path = os.path.join(ARTIFACT_DIR, "target_scaler.pkl")
    target_scalers = joblib.load(ts_path)

    geo_path   = os.path.join(ARTIFACT_DIR, "xgb_geo_model.pkl")
    blend_path = os.path.join(ARTIFACT_DIR, "blend_weights.pkl")
    xgb_geo       = joblib.load(geo_path)   if os.path.exists(geo_path)   else None
    blend_weights = joblib.load(blend_path) if os.path.exists(blend_path) else None

    state.mlp            = mlp
    state.xgb_model      = xgb_model
    state.xgb_geo        = xgb_geo
    state.blend_weights  = blend_weights
    state.feature_scaler = feature_scaler
    state.target_scalers = target_scalers
    state.label_encoders = label_encoders
    state.device         = device
    state.ready          = True


def run_prediction(specs_df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    df  = add_engineered_features(specs_df)
    X   = _encode(df, state.feature_scaler, state.label_encoders)
    X_t = torch.from_numpy(X).to(state.device)

    state.mlp.eval()
    with torch.no_grad():
        mlp_out_sc, hidden_features = state.mlp(X_t)

    mlp_out_np = mlp_out_sc.cpu().numpy()
    deep_np    = hidden_features.cpu().numpy()

    xgb_a_sc = state.xgb_model.predict(deep_np)
    xgb_b_sc = state.xgb_geo.predict(deep_np) if state.xgb_geo is not None else xgb_a_sc

    n_prim     = len(_PRIMARY_TARGET_COLS)
    mlp_orig   = _inverse_transform_targets(mlp_out_np, state.target_scalers)
    xgb_a_orig = _inverse_transform_targets(xgb_a_sc,  state.target_scalers)
    xgb_b_orig = _inverse_transform_targets(xgb_b_sc,  state.target_scalers)

    if state.blend_weights is None:
        hybrid_primary = xgb_a_orig[:, :n_prim]
    else:
        hybrid_primary = _apply_blend(mlp_orig, xgb_a_orig, xgb_b_orig, state.blend_weights)

    mlp_df    = pd.DataFrame(mlp_orig[:, :n_prim],  columns=_PRIMARY_TARGET_COLS)
    hybrid_df = pd.DataFrame(hybrid_primary,         columns=_PRIMARY_TARGET_COLS)
    return mlp_df, hybrid_df


# ---------------------------------------------------------------------------
# FASTAPI APP
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Transformer Design Predictor",
    description="Predicts optimal design parameters and cost for power transformers.",
    version="1.0.0",
    lifespan=lifespan,
)

templates = Jinja2Templates(directory="templates")


# ---------------------------------------------------------------------------
# PYDANTIC INPUT MODEL
# ---------------------------------------------------------------------------

class TransformerSpec(BaseModel):
    # Core electrical spec
    Rating:                 float = Field(..., description="kVA rating (25–150000)")
    HV_Line_Voltage:        float = Field(..., description="HV side line voltage (V)")
    LV_Line_Voltage:        float = Field(..., description="LV side line voltage (V)")
    Frequency:              float = Field(50,  description="50 or 60 Hz")
    Vector_Group:           str   = Field(..., description="Dyn1 | Dyn11 | Dzn0 | YNd11 | YNyn0")
    Target_Pct_Impedance:   float = Field(..., description="% impedance (4–14)")
    Cooling_Type:           str   = Field(..., description="ONAN | ONAF | OFAF | ODAF")
    Standard_BIL:           float = Field(..., description="kV BIL (75/95/125/170/325/550/650/950)")
    Conductor_Material:     str   = Field(..., description="Cu or Al")
    Core_Grade:             str   = Field(..., description="AMST | Hi-B | M4 | M5 | M6 | ZDKH")
    Max_Flux_Density_max:   float = Field(..., description="Max flux density (T, 1.40–1.72)")
    # Performance guarantees
    No_Load_Loss:           float = Field(..., description="Guaranteed no-load loss (W)")
    Load_Loss:              float = Field(..., description="Guaranteed load loss (W)")
    Capitalization:         int   = Field(0,   description="0 = no capitalisation, 1 = capitalised")
    # Material rates (INR)
    AMTSA1:                 float = Field(..., description="CRGO core steel (INR/kg)")
    LV_Strip_Cu_SE:         float = Field(..., description="LV conductor Cu (INR/kg)")
    HV_Wire_Cu_SE:          float = Field(..., description="HV conductor Cu (INR/kg)")
    Oil_Cost:               float = Field(..., description="Transformer oil (INR/litre)")
    MS_Cost:                float = Field(..., description="Mild steel tank (INR/kg)")
    PS_Radiator_Cost:       float = Field(..., description="Radiator panel (INR/unit)")
    Insulation_Cost:        float = Field(..., description="Insulation paper (INR/kg)")
    Other_Material_Cost:    float = Field(..., description="Sundry materials (INR/unit)")
    # Geometry bounds
    Core_Area_min:          float = Field(..., description="Min core cross-section (mm²)")
    Core_Area_max:          float = Field(..., description="Max core cross-section (mm²)")
    Window_Height_min:      float = Field(..., description="Min window height (mm)")
    Window_Height_max:      float = Field(..., description="Max window height (mm)")
    Window_Width_min:       float = Field(..., description="Min window width (mm)")
    Window_Width_max:       float = Field(..., description="Max window width (mm)")


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------

@app.get("/", response_class=HTMLResponse)
async def index(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.get("/health")
async def health():
    return {"status": "ready" if state.ready else "loading"}


@app.post("/predict")
async def predict(spec: TransformerSpec):
    if not state.ready:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    specs_df = pd.DataFrame([spec.model_dump()])

    try:
        mlp_df, hybrid_df = run_prediction(specs_df)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    hybrid = hybrid_df.iloc[0].to_dict()
    mlp    = mlp_df.iloc[0].to_dict()

    # Out-of-range warnings
    warnings_out = []
    for col, val in hybrid.items():
        lo, hi = _TYPICAL.get(col, (None, None))
        if lo is not None and (val < lo or val > hi):
            warnings_out.append(
                f"{col} = {val:.3g} is outside the p5–p95 training range "
                f"({lo:.3g} – {hi:.3g})"
            )

    # Format for display
    formatted_hybrid = {}
    formatted_mlp    = {}
    for col in _PRIMARY_TARGET_COLS:
        unit = TARGET_UNITS[col]
        h, m = hybrid[col], mlp[col]
        if col == "Total_Cost":
            formatted_hybrid[col] = {"value": round(h, 0), "display": f"₹ {h:,.0f}", "unit": unit, "lakh": f"{h/1e5:.2f} L"}
            formatted_mlp[col]    = {"value": round(m, 0), "display": f"₹ {m:,.0f}", "unit": unit, "lakh": f"{m/1e5:.2f} L"}
        else:
            formatted_hybrid[col] = {"value": round(h, 3), "display": f"{h:.3f}", "unit": unit}
            formatted_mlp[col]    = {"value": round(m, 3), "display": f"{m:.3f}", "unit": unit}

    return {
        "hybrid": formatted_hybrid,
        "mlp":    formatted_mlp,
        "warnings": warnings_out,
    }


# ---------------------------------------------------------------------------
# LOCAL DEV ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    uvicorn.run("app:app", host="0.0.0.0", port=8000, reload=False)
