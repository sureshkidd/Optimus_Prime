"""
app.py — FastAPI web service for the Transformer Design Prediction model.

Loads all artifacts once at startup, then serves:
  GET  /          → HTML frontend (index.html)
  POST /predict   → JSON prediction API

Schema (N_IN, N_OUT, FEATURE_COLS, TARGET_COLS) is read directly from the
mlp_best.pt checkpoint so this file never goes out of sync with the saved
model regardless of which training script produced the artifacts.
"""

import os
import warnings
from contextlib import asynccontextmanager

import joblib
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import uvicorn
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# PATHS
# ---------------------------------------------------------------------------

ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", "artifacts")

# ---------------------------------------------------------------------------
# CONSTANTS THAT DO NOT DEPEND ON THE CHECKPOINT
# ---------------------------------------------------------------------------

CATEGORICAL_COLS = [
    "Frequency", "Vector_Group", "Cooling_Type",
    "Conductor_Material", "Core_Grade",
]

# The 9 physical outputs we display (ratio targets get converted back to mm)
_PRIMARY_TARGET_DISPLAY = [
    "Total_Cost", "Core_Width", "Flux_Density", "LV_Turns",
    "LV_Width_Dia", "LV_Thickness", "HV_Width_Dia",
    "LV_to_HV_Gap", "LV_Edge_Strip",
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

# Ratio-encoded target names → physical display names
# (train_final.py stores these as dimensionless ratios; we recover mm at display time)
_RATIO_TO_PHYSICAL = {
    "Core_Width_Ratio":   "Core_Width",
    "LV_to_HV_Gap_Ratio": "LV_to_HV_Gap",
    "LV_Width_Dia_Ratio": "LV_Width_Dia",
}

# ---------------------------------------------------------------------------
# MLP ARCHITECTURE — built dynamically from checkpoint dims
# ---------------------------------------------------------------------------

class TransformerMLP(nn.Module):
    """
    Multi-task MLP.  n_in / n_out are passed explicitly so the architecture
    always matches the checkpoint regardless of which training script was used.
    """
    def __init__(self, n_in: int, n_out: int, hidden: list, dropout: float = 0.15):
        super().__init__()
        self.input_bn = nn.BatchNorm1d(n_in)
        layers, in_dim = [], n_in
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
        self.output_head   = nn.Linear(in_dim, n_out)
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
# Covers both the 6-feature schema (old predict.py / 34-input model)
# and the 12-feature schema (train_final.py / 40 or 41-input model).
# Extra columns are silently ignored if not in the checkpoint's FEATURE_COLS.
# ---------------------------------------------------------------------------

def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # LV_Strip_Al_SE is a raw feature column the scaler was trained on.
    # The form doesn't collect it; derive it from the Cu rate (standard 0.55× factor).
    if "LV_Strip_Al_SE" not in df.columns:
        df["LV_Strip_Al_SE"] = df["LV_Strip_Cu_SE"] * 0.55

    # ── Group 1: always computed ──────────────────────────────────────────────
    df["log_Rating"]    = np.log(df["Rating"].clip(lower=1.0))
    df["Rating_cbrt"]   = np.cbrt(df["Rating"])
    df["kVA_per_HV_kV"] = df["Rating"] / (df["HV_Line_Voltage"] / 1000.0).clip(lower=0.1)
    df["volt_ratio"]    = df["LV_Line_Voltage"] / df["HV_Line_Voltage"].clip(lower=1.0)

    # Al rate: use dedicated column if present, else derive from Cu rate
    if "LV_Strip_Al_SE" in df.columns:
        df["Al_conductor_rate"] = df["LV_Strip_Al_SE"]
    else:
        df["Al_conductor_rate"] = df["LV_Strip_Cu_SE"] * 0.55

    freq    = df["Frequency"].apply(
        lambda x: float(x) if str(x).replace(".", "").isdigit() else 50.0
    )
    phi_max = (df["Core_Area_max"] / 1e6) * df["Max_Flux_Density_max"]
    df["EMF_per_turn_proxy"] = df["LV_Line_Voltage"] / (4.44 * freq * phi_max).clip(lower=1e-6)

    # ── Group 2: theoretical geometry baselines (train_final.py v2 schema) ────
    # Volts-per-turn rule: Vt ≈ 0.45 × √kVA
    vt_proxy = 0.45 * np.sqrt(df["Rating"])
    theoretical_core_area_m2 = vt_proxy / (4.44 * freq * df["Max_Flux_Density_max"]).clip(lower=0.1)
    df["Theoretical_Core_Width"] = np.sqrt(
        (theoretical_core_area_m2 * 1e6) / 0.95
    ).clip(lower=10.0)

    # 3-phase line currents
    df["LV_Current_Amps"] = (df["Rating"] * 1000.0) / (1.732 * df["LV_Line_Voltage"].clip(lower=1.0))
    df["HV_Current_Amps"] = (df["Rating"] * 1000.0) / (1.732 * df["HV_Line_Voltage"].clip(lower=1.0))

    # LV conductor area at 3 A/mm²
    df["Theoretical_LV_Area"] = df["LV_Current_Amps"] / 3.0

    # Insulation gap baseline
    df["Theoretical_Gap"] = (df["HV_Line_Voltage"] / 1000.0) * 1.2 + 10.0

    # Impedance–Rating coupling
    df["Impedance_Rating_Coupling"] = df["Rating"] / df["Target_Pct_Impedance"].clip(lower=1.0)

    return df


# ---------------------------------------------------------------------------
# INFERENCE HELPERS
# ---------------------------------------------------------------------------

def _encode(df: pd.DataFrame, feature_cols: list, feature_scaler, label_encoders) -> np.ndarray:
    """LabelEncode categoricals, then StandardScale to float32."""
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col not in df.columns:
            continue
        le    = label_encoders[col]
        known = set(le.classes_)
        df[col] = df[col].astype(str).apply(
            lambda x: x if x in known else le.classes_[0]
        )
        df[col] = le.transform(df[col])
    return feature_scaler.transform(
        df[feature_cols].values.astype(np.float64)
    ).astype(np.float32)


def _inverse_transform_targets(
    y_sc: np.ndarray,
    target_cols: list,
    target_scalers: dict,
    df_raw: pd.DataFrame,
) -> dict:
    """
    Undo per-output StandardScaler scaling and ratio encoding.

    Returns a dict  {physical_col_name: np.ndarray}  covering all primary
    display targets.  Ratio-encoded targets are multiplied back to mm using
    the physics baselines already in df_raw.
    """
    result = {}
    for i, col in enumerate(target_cols):
        sc = target_scalers.get(col)
        if sc is None:
            continue
        unscaled = sc.inverse_transform(y_sc[:, i:i+1]).ravel()

        if col == "Total_Cost":
            result["Total_Cost"] = np.exp(unscaled)
        elif col == "log_Total_Cost":
            pass  # aux target — skip
        elif col == "Core_Width_Ratio":
            result["Core_Width"] = unscaled * df_raw["Theoretical_Core_Width"].values
        elif col == "LV_to_HV_Gap_Ratio":
            result["LV_to_HV_Gap"] = unscaled * df_raw["Theoretical_Gap"].values
        elif col == "LV_Width_Dia_Ratio":
            theo_w = df_raw["Theoretical_LV_Area"].values / np.maximum(
                df_raw.get("LV_Thickness", pd.Series(np.ones(len(df_raw)))).values, 0.1
            )
            result["LV_Width_Dia"] = unscaled * np.maximum(theo_w, 1.0)
        else:
            result[col] = unscaled

    return result


def _derive_lv_turns(result: dict, df_raw: pd.DataFrame) -> np.ndarray:
    """Faraday's law: N = V_LV / (4.44 × f × B × A)"""
    core_w = result.get("Core_Width", np.ones(len(df_raw)) * 300)
    flux   = result.get("Flux_Density", np.ones(len(df_raw)) * 1.6)
    freq   = df_raw["Frequency"].apply(
        lambda x: float(x) if str(x).replace(".", "").isdigit() else 50.0
    ).values
    lv_v   = df_raw["LV_Line_Voltage"].values
    area_m2 = (core_w ** 2) * 0.95 / 1e6
    turns   = lv_v / (4.44 * freq * flux * area_m2)
    return np.maximum(1.0, turns)


def _apply_blend(
    mlp_res: dict, xgb_a_res: dict, xgb_b_res: dict, blend_weights: dict
) -> dict:
    """
    Per-output weighted blend.

    blend_weights format (from saved artifact):
      { col: { 'mlp_w': float, 'xgb_w': float, 'xgb_kind': 'cost'|'geo'|None } }

    xgb_kind='cost' → use xgb_a_res (cost-optimised model)
    xgb_kind='geo'  → use xgb_b_res (geometry-regularised model)
    xgb_kind=None   → MLP only (xgb_w will be 0.0 anyway)

    Special case — Total_Cost sanity check:
    The XGB cost model uses an asymmetric 5:1 objective that aggressively
    penalises under-prediction.  For small distribution transformers this
    causes XGB to over-predict by an order of magnitude while the MLP stays
    within the correct range.  If the XGB cost prediction is more than 4×
    the MLP cost prediction we fall back to MLP, which is better calibrated
    at the small end.
    """
    blended = {}
    all_cols = set(mlp_res) | set(xgb_a_res) | set(xgb_b_res)
    for col in all_cols:
        cfg = blend_weights.get(col)
        if cfg is None:
            blended[col] = mlp_res.get(col, xgb_a_res.get(col, xgb_b_res.get(col)))
            continue

        mw   = cfg.get("mlp_w", 1.0)
        xw   = cfg.get("xgb_w", 0.0)
        kind = cfg.get("xgb_kind")

        xgb_src = xgb_b_res if kind == "geo" else xgb_a_res

        m = mlp_res.get(col,  np.zeros(1))
        x = xgb_src.get(col, np.zeros(1))

        # Sanity check for Total_Cost: if XGB is >4× MLP, trust MLP instead
        if col == "Total_Cost" and xw > 0:
            mlp_val = float(np.mean(m))
            xgb_val = float(np.mean(x))
            if mlp_val > 0 and xgb_val / mlp_val > 4.0:
                blended[col] = m   # fall back to MLP
                continue

        blended[col] = mw * m + xw * x
    return blended


# ---------------------------------------------------------------------------
# APP STATE
# ---------------------------------------------------------------------------

class ModelState:
    mlp            = None
    xgb_model      = None
    xgb_geo        = None
    blend_weights  = None
    feature_scaler = None
    target_scalers = None
    label_encoders = None
    feature_cols   = None   # list[str] — read from checkpoint
    target_cols    = None   # list[str] — read from checkpoint
    device         = None
    ready          = False


state = ModelState()


def load_artifacts():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # ── Load checkpoint — read schema from it ─────────────────────────────────
    ckpt = torch.load(
        os.path.join(ARTIFACT_DIR, "mlp_best.pt"),
        map_location=device,
        weights_only=False,
    )

    # Pull dims from checkpoint; fall back to keys if not explicitly stored
    n_in  = ckpt.get("n_in",  None)
    n_out = ckpt.get("n_out", None)

    feature_cols = ckpt.get("feature_cols", None)
    target_cols  = ckpt.get("target_cols",  None)

    # Derive n_in / n_out from the state_dict if not explicitly saved
    if n_in is None:
        n_in = ckpt["state_dict"]["input_bn.weight"].shape[0]
    if n_out is None:
        n_out = ckpt["state_dict"]["output_head.weight"].shape[0]

    print(f"[Checkpoint] n_in={n_in}  n_out={n_out}")
    if feature_cols:
        print(f"[Checkpoint] feature_cols ({len(feature_cols)}): {feature_cols[:5]} ...")
    if target_cols:
        print(f"[Checkpoint] target_cols  ({len(target_cols)}): {target_cols}")

    mlp = TransformerMLP(
        n_in=n_in, n_out=n_out,
        hidden=ckpt["hidden"], dropout=ckpt["dropout"],
    )
    mlp.load_state_dict(ckpt["state_dict"])
    mlp.to(device).eval()

    # ── Other artifacts ────────────────────────────────────────────────────────
    xgb_model      = joblib.load(os.path.join(ARTIFACT_DIR, "xgb_model.pkl"))
    feature_scaler = joblib.load(os.path.join(ARTIFACT_DIR, "feature_scaler.pkl"))
    label_encoders = joblib.load(os.path.join(ARTIFACT_DIR, "label_encoders.pkl"))

    # target_scalers — handle both naming conventions
    ts_path = os.path.join(ARTIFACT_DIR, "target_scalers.pkl")
    if not os.path.exists(ts_path):
        ts_path = os.path.join(ARTIFACT_DIR, "target_scaler.pkl")
    target_scalers = joblib.load(ts_path)

    geo_path   = os.path.join(ARTIFACT_DIR, "xgb_geo_model.pkl")
    blend_path = os.path.join(ARTIFACT_DIR, "blend_weights.pkl")
    xgb_geo       = joblib.load(geo_path)   if os.path.exists(geo_path)   else None
    blend_weights = joblib.load(blend_path) if os.path.exists(blend_path) else None

    # If the checkpoint didn't store feature_cols, derive from the scaler shape
    if feature_cols is None:
        # We can't recover the names but we can at least check count
        expected = feature_scaler.n_features_in_
        print(f"[Warning] feature_cols not in checkpoint — scaler expects {expected} features")
        # Build a generic list; encoding will still work because we select by position
        feature_cols = [f"f{i}" for i in range(expected)]

    if target_cols is None:
        # Fall back: infer from target_scalers keys (may not preserve order)
        target_cols = list(target_scalers.keys())
        print(f"[Warning] target_cols not in checkpoint — inferred: {target_cols}")

    # Persist to state
    state.mlp            = mlp
    state.xgb_model      = xgb_model
    state.xgb_geo        = xgb_geo
    state.blend_weights  = blend_weights
    state.feature_scaler = feature_scaler
    state.target_scalers = target_scalers
    state.label_encoders = label_encoders
    state.feature_cols   = feature_cols
    state.target_cols    = target_cols
    state.device         = device
    state.ready          = True
    print("[Artifacts] Loaded successfully.")


def run_prediction(specs_df: pd.DataFrame) -> tuple[dict, dict]:
    """
    Returns (mlp_results, hybrid_results) where each is a dict
    {physical_col_name: float} for all display targets.
    """
    df_eng = add_engineered_features(specs_df)
    X      = _encode(df_eng, state.feature_cols, state.feature_scaler, state.label_encoders)
    X_t    = torch.from_numpy(X).to(state.device)

    state.mlp.eval()
    with torch.no_grad():
        mlp_out_sc, hidden_features = state.mlp(X_t)

    mlp_out_np = mlp_out_sc.cpu().numpy()
    deep_np    = hidden_features.cpu().numpy()

    xgb_a_sc = state.xgb_model.predict(deep_np)
    xgb_b_sc = state.xgb_geo.predict(deep_np) if state.xgb_geo is not None else xgb_a_sc

    # Inverse-transform all three sets of predictions to physical units
    mlp_res   = _inverse_transform_targets(mlp_out_np, state.target_cols, state.target_scalers, df_eng)
    xgb_a_res = _inverse_transform_targets(xgb_a_sc,  state.target_cols, state.target_scalers, df_eng)
    xgb_b_res = _inverse_transform_targets(xgb_b_sc,  state.target_cols, state.target_scalers, df_eng)

    # Blend
    if state.blend_weights is not None:
        hybrid_res = _apply_blend(mlp_res, xgb_a_res, xgb_b_res, state.blend_weights)
    else:
        hybrid_res = xgb_a_res

    # Derive LV_Turns via Faraday's law (not a model target)
    mlp_res["LV_Turns"]    = _derive_lv_turns(mlp_res,    df_eng)
    hybrid_res["LV_Turns"] = _derive_lv_turns(hybrid_res, df_eng)

    # Return scalar dicts (single-row inference)
    mlp_out    = {k: float(v[0]) for k, v in mlp_res.items()    if k in _PRIMARY_TARGET_DISPLAY}
    hybrid_out = {k: float(v[0]) for k, v in hybrid_res.items() if k in _PRIMARY_TARGET_DISPLAY}
    return mlp_out, hybrid_out


# ---------------------------------------------------------------------------
# FASTAPI APP
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    load_artifacts()
    yield


app = FastAPI(
    title="Optimus Prime - Transformer Design Predictor",
    description="Predicts optimal design parameters and cost for power transformers.",
    version="1.0.0",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# PYDANTIC INPUT MODEL  (29 raw user-facing fields)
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

_HTML_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "index.html")

@app.get("/", response_class=HTMLResponse)
async def index():
    with open(_HTML_FILE, encoding="utf-8") as f:
        return HTMLResponse(content=f.read())

@app.get("/health")
async def health():
    return {
        "status": "ready" if state.ready else "loading",
        "n_in":   len(state.feature_cols) if state.feature_cols else None,
        "n_out":  len(state.target_cols)  if state.target_cols  else None,
    }


@app.post("/predict")
async def predict(spec: TransformerSpec):
    if not state.ready:
        raise HTTPException(status_code=503, detail="Model not loaded yet.")

    specs_df = pd.DataFrame([spec.model_dump()])

    try:
        mlp_out, hybrid_out = run_prediction(specs_df)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    # Out-of-range warnings
    warnings_out = []
    for col, val in hybrid_out.items():
        lo, hi = _TYPICAL.get(col, (None, None))
        if lo is not None and (val < lo or val > hi):
            warnings_out.append(
                f"{col} = {val:.3g} is outside the p5–p95 training range "
                f"({lo:.3g} – {hi:.3g})"
            )

    # Format for display
    formatted_hybrid, formatted_mlp = {}, {}
    for col in _PRIMARY_TARGET_DISPLAY:
        unit = TARGET_UNITS.get(col, "")
        h = hybrid_out.get(col, 0.0)
        m = mlp_out.get(col, 0.0)
        if col == "Total_Cost":
            formatted_hybrid[col] = {"value": round(h, 0), "display": f"₹ {h:,.0f}", "unit": unit, "lakh": f"{h/1e5:.2f} L"}
            formatted_mlp[col]    = {"value": round(m, 0), "display": f"₹ {m:,.0f}", "unit": unit, "lakh": f"{m/1e5:.2f} L"}
        else:
            formatted_hybrid[col] = {"value": round(h, 3), "display": f"{h:.3f}", "unit": unit}
            formatted_mlp[col]    = {"value": round(m, 3), "display": f"{m:.3f}", "unit": unit}

    return {
        "hybrid":   formatted_hybrid,
        "mlp":      formatted_mlp,
        "warnings": warnings_out,
    }


# ---------------------------------------------------------------------------
# LOCAL DEV ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)