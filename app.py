"""
app.py — FastAPI web service for the Transformer Design Prediction model (v4.2).

Loads all artifacts once in a background thread at startup so Uvicorn binds
0.0.0.0:$PORT immediately (preventing Render port-scan timeouts), then serves:
  GET/HEAD /        -> HTML frontend (templates/index.html)
  GET      /health  -> Startup status & loaded schema diagnostics
  POST     /predict -> JSON prediction API
"""

import os
import threading
import warnings
from contextlib import asynccontextmanager
from typing import Any, Optional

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

# Keep CPU thread count low on Render's shared containers
torch.set_num_threads(1)

# ---------------------------------------------------------------------------
# PATHS & CONSTANTS
# ---------------------------------------------------------------------------

ARTIFACT_DIR = os.environ.get("ARTIFACT_DIR", "artifacts")
_HTML_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "templates", "index.html")

CATEGORICAL_COLS = [
    "Frequency",
    "Vector_Group",
    "Cooling_Type",
    "Conductor_Material",
    "Core_Grade",
]

_PRIMARY_TARGET_DISPLAY = [
    "Total_Cost",
    "Core_Width",
    "Flux_Density",
    "LV_Turns",
    "LV_Width_Dia",
    "LV_Thickness",
    "HV_Width_Dia",
    "LV_to_HV_Gap",
    "LV_Edge_Strip",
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

# p5-p95 training ranges used for out-of-range warnings
_TYPICAL = {
    "Total_Cost":    (409_721, 56_435_784),
    "Core_Width":    (218,     1245),
    "Flux_Density":  (1.40,    1.70),
    "LV_Turns":      (2,       116),
    "LV_Width_Dia":  (14,      216),
    "LV_Thickness":  (2.7,     20.0),
    "HV_Width_Dia":  (5.0,     172),
    "LV_to_HV_Gap":  (25,      393),
    "LV_Edge_Strip": (3.8,     10.2),
}

_RATIO_TO_PHYSICAL = {
    "Core_Width_Ratio":   "Core_Width",
    "LV_to_HV_Gap_Ratio": "LV_to_HV_Gap",
    "LV_Width_Dia_Ratio": "LV_Width_Dia",
}
_PHYSICAL_TO_RATIO = {v: k for k, v in _RATIO_TO_PHYSICAL.items()}


# ---------------------------------------------------------------------------
# MLP ARCHITECTURE — built dynamically from checkpoint / schema dims
# ---------------------------------------------------------------------------

class TransformerMLP(nn.Module):
    def __init__(self, n_in: int, n_out: int, hidden: list[int], dropout: float = 0.15):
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
        self.shared_body = nn.Sequential(*layers)
        self.output_head = nn.Linear(in_dim, n_out)
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor):
        x = self.input_bn(x)
        hidden_features = self.shared_body(x)
        x = self.final_dropout(hidden_features)
        predictions = self.output_head(x)
        return predictions, hidden_features


# ---------------------------------------------------------------------------
# FEATURE ENGINEERING (40-input v4.2 schema)
# ---------------------------------------------------------------------------

def _parse_freq(series: pd.Series) -> np.ndarray:
    return series.apply(
        lambda x: float(x) if str(x).replace(".", "", 1).isdigit() else 50.0
    ).values.astype(np.float64)


def _lv_phase_voltage(df_raw: pd.DataFrame) -> np.ndarray:
    """
    IEC vector group rule:
      Lowercase 'y' or 'z' (e.g., Dyn11, Dyn1, Dzn0, YNyn0) -> Star/Zigzag LV -> V_line / sqrt(3)
      Lowercase 'd' (e.g., YNd11)                          -> Delta LV       -> V_line
    """
    lv_v = df_raw["LV_Line_Voltage"].values.astype(np.float64)
    vgs = df_raw["Vector_Group"].astype(str).values
    is_star_lv = np.array([("y" in vg or "z" in vg) for vg in vgs], dtype=bool)
    return np.where(is_star_lv, lv_v / np.sqrt(3.0), lv_v)


def add_engineered_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Derive Al strip rate if not collected in the form (standard 0.55x Cu factor)
    if "LV_Strip_Al_SE" not in df.columns:
        df["LV_Strip_Al_SE"] = df["LV_Strip_Cu_SE"] * 0.55

    # Group 1: core scaling & electrical ratios
    df["log_Rating"] = np.log(df["Rating"].clip(lower=1.0))
    df["Rating_cbrt"] = np.cbrt(df["Rating"])
    df["kVA_per_HV_kV"] = df["Rating"] / (df["HV_Line_Voltage"] / 1000.0).clip(lower=0.1)
    df["volt_ratio"] = df["LV_Line_Voltage"] / df["HV_Line_Voltage"].clip(lower=1.0)
    df["Al_conductor_rate"] = df["LV_Strip_Al_SE"]

    freq = _parse_freq(df["Frequency"])
    phi_max = (df["Core_Area_max"].values / 1e6) * df["Max_Flux_Density_max"].values
    df["EMF_per_turn_proxy"] = df["LV_Line_Voltage"].values / np.clip(4.44 * freq * phi_max, 1e-6, None)

    # Group 2: theoretical geometry baselines
    vt_proxy = 0.45 * np.sqrt(df["Rating"].values)
    theoretical_core_area_m2 = vt_proxy / np.clip(4.44 * freq * df["Max_Flux_Density_max"].values, 0.1, None)
    df["Theoretical_Core_Width"] = np.clip(
        np.sqrt((theoretical_core_area_m2 * 1e6) / 0.95), 10.0, None
    )

    df["LV_Current_Amps"] = (df["Rating"] * 1000.0) / (1.732 * df["LV_Line_Voltage"].clip(lower=1.0))
    df["HV_Current_Amps"] = (df["Rating"] * 1000.0) / (1.732 * df["HV_Line_Voltage"].clip(lower=1.0))
    df["Theoretical_LV_Area"] = df["LV_Current_Amps"] / 3.0
    df["Theoretical_Gap"] = (df["HV_Line_Voltage"] / 1000.0) * 1.2 + 10.0
    df["Impedance_Rating_Coupling"] = df["Rating"] / df["Target_Pct_Impedance"].clip(lower=1.0)

    return df


# ---------------------------------------------------------------------------
# INFERENCE HELPERS
# ---------------------------------------------------------------------------

def _encode(df: pd.DataFrame, feature_cols: list[str], feature_scaler, label_encoders: dict) -> np.ndarray:
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col not in df.columns or col not in label_encoders:
            continue
        le = label_encoders[col]
        known = set(le.classes_)
        df[col] = df[col].astype(str).apply(lambda x: x if x in known else le.classes_[0])
        df[col] = le.transform(df[col])

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required model features: {missing}")

    return feature_scaler.transform(
        df[feature_cols].values.astype(np.float64)
    ).astype(np.float32)


def _unscale_all(y_sc: np.ndarray, target_cols: list[str], target_scalers: dict) -> dict[str, np.ndarray]:
    """Undo per-target StandardScaler only (keeps ratio targets in ratio space)."""
    unscaled = {}
    for i, col in enumerate(target_cols):
        sc = target_scalers.get(col)
        if sc is None:
            continue
        unscaled[col] = sc.inverse_transform(y_sc[:, i:i + 1]).ravel()
    return unscaled


def _to_physical(unscaled_map: dict[str, np.ndarray], df_raw: pd.DataFrame) -> dict[str, np.ndarray]:
    """
    Two-pass conversion from unscaled target space to physical units.
    Pass 1 recovers direct targets (including LV_Thickness and Total_Cost).
    Pass 2 multiplies ratio-encoded targets using predicted LV_Thickness.
    """
    result: dict[str, np.ndarray] = {}

    # Pass 1: direct / log targets
    for col, vals in unscaled_map.items():
        if col == "Total_Cost":
            result["Total_Cost"] = np.exp(np.clip(vals, -20.0, 25.0))
        elif col == "log_Total_Cost" or col in _RATIO_TO_PHYSICAL:
            continue
        else:
            result[col] = vals

    # Pass 2: ratio-encoded targets
    if "Core_Width_Ratio" in unscaled_map:
        result["Core_Width"] = unscaled_map["Core_Width_Ratio"] * df_raw["Theoretical_Core_Width"].values

    if "LV_to_HV_Gap_Ratio" in unscaled_map:
        result["LV_to_HV_Gap"] = unscaled_map["LV_to_HV_Gap_Ratio"] * df_raw["Theoretical_Gap"].values

    if "LV_Width_Dia_Ratio" in unscaled_map:
        lv_thick = np.maximum(result.get("LV_Thickness", np.full(len(df_raw), 5.0)), 0.5)
        theo_w = np.maximum(df_raw["Theoretical_LV_Area"].values / lv_thick, 1.0)
        result["LV_Width_Dia"] = unscaled_map["LV_Width_Dia_Ratio"] * theo_w

    return result


def _derive_lv_turns(phys: dict[str, np.ndarray], df_raw: pd.DataFrame) -> np.ndarray:
    """Faraday's law using LV phase voltage: N = V_phase / (4.44 * f * B * A)."""
    core_w = np.maximum(phys.get("Core_Width", np.full(len(df_raw), 300.0)), 10.0)
    flux = np.maximum(phys.get("Flux_Density", np.full(len(df_raw), 1.6)), 0.2)
    freq = _parse_freq(df_raw["Frequency"])
    v_phase = _lv_phase_voltage(df_raw)
    area_m2 = (core_w ** 2) * 0.95 / 1e6
    turns = v_phase / (4.44 * freq * flux * area_m2)
    return np.maximum(1.0, turns)


def _xgb_predict_one(model: Any, X_skip: np.ndarray, X_deep: np.ndarray) -> np.ndarray:
    """Supports both XGBRegressor and raw xgboost.Booster, auto-matching 296 vs 256 dims."""
    is_booster = model.__class__.__name__ == "Booster"
    expected_dim = None
    if is_booster and hasattr(model, "num_features"):
        expected_dim = model.num_features()
    elif hasattr(model, "n_features_in_"):
        expected_dim = int(model.n_features_in_)

    X_in = X_deep if expected_dim == X_deep.shape[1] else X_skip

    if is_booster:
        import xgboost as xgb
        return np.asarray(model.predict(xgb.DMatrix(X_in)), dtype=np.float64).ravel()
    return np.asarray(model.predict(X_in), dtype=np.float64).ravel()


def _parse_blend_entry(entry: Any) -> tuple[float, float, Optional[str]]:
    """
    Normalizes blend_weights.pkl entries across schema formats:
      - {'mlp_w': 0.6, 'xgb_w': 0.4, 'xgb_kind': 'geo'}
      - {'mlp': 0.6, 'xgb': 0.4}
      - (0.6, 0.4) or [0.6, 0.4]
      - float (interpreted as mlp_w if <= 1.0)
    """
    if entry is None:
        return 1.0, 0.0, None
    if isinstance(entry, dict):
        mw = float(entry.get("mlp_w", entry.get("mlp", 1.0)))
        xw = float(entry.get("xgb_w", entry.get("xgb", 1.0 - mw)))
        kind = entry.get("xgb_kind")
        return mw, xw, kind
    if isinstance(entry, (tuple, list)) and len(entry) >= 2:
        return float(entry[0]), float(entry[1]), None
    if isinstance(entry, (int, float)):
        mw = float(np.clip(entry, 0.0, 1.0))
        return mw, 1.0 - mw, None
    return 1.0, 0.0, None


def _lookup_blend(col: str, blend_weights: Optional[dict]) -> tuple[float, float, Optional[str]]:
    if not blend_weights:
        return 1.0, 0.0, None
    if col in blend_weights:
        return _parse_blend_entry(blend_weights[col])
    alt = _RATIO_TO_PHYSICAL.get(col) or _PHYSICAL_TO_RATIO.get(col)
    if alt and alt in blend_weights:
        return _parse_blend_entry(blend_weights[alt])
    return 1.0, 0.0, None


# ---------------------------------------------------------------------------
# APP STATE & BACKGROUND ARTIFACT LOADER
# ---------------------------------------------------------------------------

class ModelState:
    mlp: Optional[TransformerMLP] = None
    xgb_models: Optional[dict[str, Any]] = None   # v4.2 dict: {target_col: model}
    xgb_legacy_cost: Any = None                   # fallback for older single-matrix pkl
    xgb_legacy_geo: Any = None
    blend_weights: Optional[dict] = None
    feature_scaler: Any = None
    target_scalers: Optional[dict] = None
    label_encoders: Optional[dict] = None
    feature_cols: Optional[list[str]] = None
    target_cols: Optional[list[str]] = None
    mode: str = "loading"
    device: Optional[torch.device] = None
    ready: bool = False
    error: Optional[str] = None
    ready_event: threading.Event = threading.Event()


state = ModelState()


def load_artifacts():
    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load optional schema.pkl (v4.2) and mlp_best.pt
        schema_path = os.path.join(ARTIFACT_DIR, "schema.pkl")
        schema = joblib.load(schema_path) if os.path.exists(schema_path) else {}

        ckpt = torch.load(
            os.path.join(ARTIFACT_DIR, "mlp_best.pt"),
            map_location=device,
            weights_only=False,
        )

        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

        feature_cols = (
            (schema.get("feature_cols") if isinstance(schema, dict) else None)
            or (ckpt.get("feature_cols") if isinstance(ckpt, dict) else None)
        )
        target_cols = (
            (schema.get("target_cols") if isinstance(schema, dict) else None)
            or (ckpt.get("target_cols") if isinstance(ckpt, dict) else None)
        )

        n_in = (
            (ckpt.get("n_in") if isinstance(ckpt, dict) else None)
            or (len(feature_cols) if feature_cols else state_dict["input_bn.weight"].shape[0])
        )
        n_out = (
            (ckpt.get("n_out") if isinstance(ckpt, dict) else None)
            or (len(target_cols) if target_cols else state_dict["output_head.weight"].shape[0])
        )
        hidden = (
            (ckpt.get("hidden") if isinstance(ckpt, dict) else None)
            or (schema.get("hidden") if isinstance(schema, dict) else None)
            or [256, 512, 512, 256]
        )
        dropout = float(
            (ckpt.get("dropout") if isinstance(ckpt, dict) else None)
            or (schema.get("dropout") if isinstance(schema, dict) else None)
            or 0.15
        )

        mlp = TransformerMLP(n_in=n_in, n_out=n_out, hidden=hidden, dropout=dropout)
        mlp.load_state_dict(state_dict)
        mlp.to(device).eval()

        # 2. Load scalers & encoders
        feature_scaler = joblib.load(os.path.join(ARTIFACT_DIR, "feature_scaler.pkl"))
        label_encoders = joblib.load(os.path.join(ARTIFACT_DIR, "label_encoders.pkl"))

        ts_path = os.path.join(ARTIFACT_DIR, "target_scalers.pkl")
        if not os.path.exists(ts_path):
            ts_path = os.path.join(ARTIFACT_DIR, "target_scaler.pkl")
        target_scalers = joblib.load(ts_path)

        if target_cols is None:
            target_cols = list(target_scalers.keys())

        blend_path = os.path.join(ARTIFACT_DIR, "blend_weights.pkl")
        blend_weights = joblib.load(blend_path) if os.path.exists(blend_path) else None

        # 3. Load v4.2 xgb_models.pkl (dict of 5 active models) or legacy files
        xgb_dict_path = os.path.join(ARTIFACT_DIR, "xgb_models.pkl")
        if os.path.exists(xgb_dict_path):
            loaded_xgb = joblib.load(xgb_dict_path)
            if isinstance(loaded_xgb, dict):
                state.xgb_models = loaded_xgb
                state.mode = "v4.2-dict"
            else:
                state.xgb_legacy_cost = loaded_xgb
                state.mode = "legacy-single"
        else:
            legacy_cost = os.path.join(ARTIFACT_DIR, "xgb_model.pkl")
            legacy_geo = os.path.join(ARTIFACT_DIR, "xgb_geo_model.pkl")
            state.xgb_legacy_cost = joblib.load(legacy_cost) if os.path.exists(legacy_cost) else None
            state.xgb_legacy_geo = joblib.load(legacy_geo) if os.path.exists(legacy_geo) else None
            state.mode = "legacy-split"

        state.mlp = mlp
        state.blend_weights = blend_weights
        state.feature_scaler = feature_scaler
        state.target_scalers = target_scalers
        state.label_encoders = label_encoders
        state.feature_cols = list(feature_cols) if feature_cols is not None else None
        state.target_cols = list(target_cols)
        state.device = device
        state.ready = True

        print(f"[Startup] Mode={state.mode} | n_in={n_in} | n_out={n_out} | targets={state.target_cols}", flush=True)
        if state.xgb_models:
            print(f"[Startup] Active XGB targets: {list(state.xgb_models.keys())}", flush=True)
        if state.blend_weights:
            print(f"[Startup] Blend keys: {list(state.blend_weights.keys())}", flush=True)

    except Exception as exc:
        state.error = str(exc)
        print(f"[Startup ERROR] {exc}", flush=True)
    finally:
        state.ready_event.set()


def run_prediction(specs_df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    """
    Returns (mlp_out, hybrid_out, meta) where mlp_out and hybrid_out map
    physical display target names -> scalar floats.
    """
    df_eng = add_engineered_features(specs_df)
    X = _encode(df_eng, state.feature_cols, state.feature_scaler, state.label_encoders)
    X_t = torch.from_numpy(X).to(state.device)

    state.mlp.eval()
    with torch.no_grad():
        mlp_out_sc, hidden_features = state.mlp(X_t)

    mlp_out_np = mlp_out_sc.cpu().numpy()
    deep_np = hidden_features.cpu().numpy()
    skip_np = np.hstack([X, deep_np])  # 40 raw scaled + 256 deep = 296 dims

    mlp_unscaled = _unscale_all(mlp_out_np, state.target_cols, state.target_scalers)
    hybrid_unscaled: dict[str, np.ndarray] = {}
    cost_source = "XGB (100%)"

    if state.xgb_models is not None:
        # v4.2 path: per-target active XGBoost dict
        xgb_unscaled: dict[str, np.ndarray] = {}
        for col, model in state.xgb_models.items():
            sc = state.target_scalers.get(col)
            if sc is None:
                continue
            pred_sc = _xgb_predict_one(model, skip_np, deep_np).reshape(-1, 1)
            xgb_unscaled[col] = sc.inverse_transform(pred_sc).ravel()

        for col in state.target_cols:
            if col not in mlp_unscaled:
                continue
            if col in xgb_unscaled:
                mw, xw, _ = _lookup_blend(col, state.blend_weights)
                if col == "Total_Cost":
                    # Blend Total_Cost in INR space with outlier guard
                    mlp_inr = np.exp(np.clip(mlp_unscaled[col], -20.0, 25.0))
                    xgb_inr = np.exp(np.clip(xgb_unscaled[col], -20.0, 25.0))
                    ratio = float(xgb_inr[0] / max(mlp_inr[0], 1.0))
                    if not np.isfinite(xgb_inr[0]) or ratio > 4.0 or ratio < 0.25:
                        hybrid_unscaled[col] = mlp_unscaled[col]
                        cost_source = "MLP fallback (XGB outlier guard)"
                    else:
                        blended_inr = mw * mlp_inr + xw * xgb_inr
                        hybrid_unscaled[col] = np.log(np.maximum(blended_inr, 1.0))
                        cost_source = f"XGB ({int(round(xw * 100))}%)" if mw == 0 else f"Blend ({int(round(mw * 100))}% MLP / {int(round(xw * 100))}% XGB)"
                else:
                    hybrid_unscaled[col] = mw * mlp_unscaled[col] + xw * xgb_unscaled[col]
            else:
                hybrid_unscaled[col] = mlp_unscaled[col]
    else:
        # Legacy path: multi-output xgb_model.pkl + xgb_geo_model.pkl
        xgb_a_sc = state.xgb_legacy_cost.predict(deep_np) if state.xgb_legacy_cost is not None else mlp_out_np
        xgb_b_sc = state.xgb_legacy_geo.predict(deep_np) if state.xgb_legacy_geo is not None else xgb_a_sc
        xgb_a_unscaled = _unscale_all(xgb_a_sc, state.target_cols, state.target_scalers)
        xgb_b_unscaled = _unscale_all(xgb_b_sc, state.target_cols, state.target_scalers)

        for col in state.target_cols:
            if col not in mlp_unscaled:
                continue
            mw, xw, kind = _lookup_blend(col, state.blend_weights)
            src = xgb_b_unscaled if kind == "geo" else xgb_a_unscaled
            if col in src and xw > 0:
                if col == "Total_Cost":
                    mlp_inr = np.exp(np.clip(mlp_unscaled[col], -20.0, 25.0))
                    xgb_inr = np.exp(np.clip(src[col], -20.0, 25.0))
                    ratio = float(xgb_inr[0] / max(mlp_inr[0], 1.0))
                    if not np.isfinite(xgb_inr[0]) or ratio > 4.0 or ratio < 0.25:
                        hybrid_unscaled[col] = mlp_unscaled[col]
                        cost_source = "MLP fallback (XGB outlier guard)"
                    else:
                        hybrid_unscaled[col] = np.log(np.maximum(mw * mlp_inr + xw * xgb_inr, 1.0))
                else:
                    hybrid_unscaled[col] = mw * mlp_unscaled[col] + xw * src[col]
            else:
                hybrid_unscaled[col] = mlp_unscaled[col]

    # Convert both MLP and Hybrid to physical units (two-pass so LV_Width_Dia uses predicted LV_Thickness)
    mlp_phys = _to_physical(mlp_unscaled, df_eng)
    hybrid_phys = _to_physical(hybrid_unscaled, df_eng)

    # Derive LV_Turns via phase-voltage Faraday's law
    mlp_phys["LV_Turns"] = _derive_lv_turns(mlp_phys, df_eng)
    hybrid_phys["LV_Turns"] = _derive_lv_turns(hybrid_phys, df_eng)

    mlp_out = {k: float(v[0]) for k, v in mlp_phys.items() if k in _PRIMARY_TARGET_DISPLAY}
    hybrid_out = {k: float(v[0]) for k, v in hybrid_phys.items() if k in _PRIMARY_TARGET_DISPLAY}

    # Physics diagnostics for warnings
    lv_area_mm2 = hybrid_out.get("LV_Width_Dia", 0.0) * hybrid_out.get("LV_Thickness", 0.0)
    lv_current_a = float(df_eng["LV_Current_Amps"].iloc[0])
    j_lv = lv_current_a / max(lv_area_mm2, 1e-3)
    theo_core_area_mm2 = (float(df_eng["Theoretical_Core_Width"].iloc[0]) ** 2) * 0.95

    meta = {
        "mode": state.mode,
        "cost_source": cost_source,
        "lv_turns_rounded": int(round(hybrid_out.get("LV_Turns", 1.0))),
        "lv_conductor_area_mm2": round(lv_area_mm2, 2),
        "lv_current_density_a_mm2": round(j_lv, 2),
        "theoretical_core_area_mm2": round(theo_core_area_mm2, 0),
    }
    return mlp_out, hybrid_out, meta


# ---------------------------------------------------------------------------
# FASTAPI APP
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    thread = threading.Thread(target=load_artifacts, daemon=True)
    thread.start()
    yield


app = FastAPI(
    title="Optimus Prime - Transformer Design Predictor",
    description="Predicts optimal design parameters and cost for power transformers (v4.2).",
    version="4.2.0",
    lifespan=lifespan,
)


# ---------------------------------------------------------------------------
# PYDANTIC INPUT MODEL
# ---------------------------------------------------------------------------

class TransformerSpec(BaseModel):
    Rating:               float = Field(..., description="kVA rating (25-150000)")
    HV_Line_Voltage:      float = Field(..., description="HV side line voltage (V)")
    LV_Line_Voltage:      float = Field(..., description="LV side line voltage (V)")
    Frequency:            float = Field(50,  description="50 or 60 Hz")
    Vector_Group:         str   = Field(..., description="Dyn1 | Dyn11 | Dzn0 | YNd11 | YNyn0")
    Target_Pct_Impedance: float = Field(..., description="% impedance (4-14)")
    Cooling_Type:         str   = Field(..., description="ONAN | ONAF | OFAF | ODAF")
    Standard_BIL:         float = Field(..., description="kV BIL (75/95/125/170/325/550/650/950)")
    Conductor_Material:   str   = Field(..., description="Cu or Al")
    Core_Grade:           str   = Field(..., description="AMST | Hi-B | M4 | M5 | M6 | ZDKH")
    Max_Flux_Density_max: float = Field(..., description="Max flux density (T, 1.30-1.75)")
    No_Load_Loss:         float = Field(..., description="Guaranteed no-load loss (W)")
    Load_Loss:            float = Field(..., description="Guaranteed load loss (W)")
    Capitalization:       int   = Field(0,   description="0 = no capitalisation, 1 = capitalised")
    AMTSA1:               float = Field(..., description="CRGO/AMST core steel (INR/kg)")
    LV_Strip_Cu_SE:       float = Field(..., description="LV conductor Cu (INR/kg)")
    HV_Wire_Cu_SE:        float = Field(..., description="HV conductor Cu (INR/kg)")
    Oil_Cost:             float = Field(..., description="Transformer oil (INR/litre)")
    MS_Cost:              float = Field(..., description="Mild steel tank (INR/kg)")
    PS_Radiator_Cost:     float = Field(..., description="Radiator panel (INR/kg or INR/unit)")
    Insulation_Cost:      float = Field(..., description="Insulation paper (INR/kg)")
    Other_Material_Cost:  float = Field(..., description="Sundry materials (INR)")
    Core_Area_min:        float = Field(..., description="Min core cross-section (mm^2)")
    Core_Area_max:        float = Field(..., description="Max core cross-section (mm^2)")
    Window_Height_min:    float = Field(..., description="Min window height (mm)")
    Window_Height_max:    float = Field(..., description="Max window height (mm)")
    Window_Width_min:     float = Field(..., description="Min window width (mm)")
    Window_Width_max:     float = Field(..., description="Max window width (mm)")


# ---------------------------------------------------------------------------
# ROUTES
# ---------------------------------------------------------------------------

@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def index():
    with open(_HTML_FILE, encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/health")
async def health():
    return {
        "status": "ready" if state.ready else ("error" if state.error else "loading"),
        "mode": state.mode,
        "error": state.error,
        "n_in": len(state.feature_cols) if state.feature_cols else None,
        "n_out": len(state.target_cols) if state.target_cols else None,
        "active_xgb": list(state.xgb_models.keys()) if state.xgb_models else [],
    }


@app.post("/predict")
async def predict(spec: TransformerSpec):
    # Wait briefly if the server just booted and artifacts are still loading
    if not state.ready:
        state.ready_event.wait(timeout=15.0)
    if state.error:
        raise HTTPException(status_code=500, detail=f"Model load failed: {state.error}")
    if not state.ready:
        raise HTTPException(status_code=503, detail="Model is still loading. Retry in a few seconds.")

    specs_df = pd.DataFrame([spec.model_dump()])

    try:
        mlp_out, hybrid_out, meta = run_prediction(specs_df)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    # 1. p5-p95 range warnings
    warnings_out: list[str] = []
    for col, val in hybrid_out.items():
        lo, hi = _TYPICAL.get(col, (None, None))
        if lo is not None and (val < lo or val > hi):
            warnings_out.append(
                f"{col} = {val:.3g} is outside the p5-p95 training range ({lo:.3g} - {hi:.3g})"
            )

    # 2. Engineering & input sanity warnings
    flux = hybrid_out.get("Flux_Density", 0.0)
    if flux > spec.Max_Flux_Density_max:
        warnings_out.append(
            f"Flux_Density ({flux:.3f} T) exceeds Max_Flux_Density_max ({spec.Max_Flux_Density_max:.3f} T)"
        )

    j_lv = meta["lv_current_density_a_mm2"]
    if j_lv < 1.0 or j_lv > 4.5:
        warnings_out.append(
            f"Implied LV current density ({j_lv:.2f} A/mm^2) is outside typical range (1.2 - 4.0 A/mm^2)"
        )

    theo_area = meta["theoretical_core_area_mm2"]
    if spec.Core_Area_max > theo_area * 3.5 or spec.Core_Area_min > theo_area * 3.0:
        warnings_out.append(
            f"Input Core_Area bounds ({spec.Core_Area_min:,.0f}-{spec.Core_Area_max:,.0f} mm^2) look oversized for {spec.Rating:g} kVA (expected ~{theo_area:,.0f} mm^2)"
        )

    if meta["cost_source"].startswith("MLP fallback"):
        warnings_out.append("Cost fell back to MLP because XGBoost deviated >4x from MLP.")

    # Format for frontend (no trailing 'L' in 'lakh' to prevent '4.67 L Lakh' duplication)
    formatted_hybrid, formatted_mlp = {}, {}
    for col in _PRIMARY_TARGET_DISPLAY:
        unit = TARGET_UNITS.get(col, "")
        h = hybrid_out.get(col, 0.0)
        m = mlp_out.get(col, 0.0)
        if col == "Total_Cost":
            formatted_hybrid[col] = {
                "value": round(h, 0),
                "display": f"₹ {h:,.0f}",
                "unit": unit,
                "lakh": f"{h / 1e5:.2f}",
            }
            formatted_mlp[col] = {
                "value": round(m, 0),
                "display": f"₹ {m:,.0f}",
                "unit": unit,
                "lakh": f"{m / 1e5:.2f}",
            }
        else:
            formatted_hybrid[col] = {"value": round(h, 3), "display": f"{h:.3f}", "unit": unit}
            formatted_mlp[col] = {"value": round(m, 3), "display": f"{m:.3f}", "unit": unit}

    return {
        "hybrid": formatted_hybrid,
        "mlp": formatted_mlp,
        "warnings": warnings_out,
        "meta": meta,
    }


# ---------------------------------------------------------------------------
# ENTRY POINT
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)