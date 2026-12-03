"""
app.py — FastAPI web service for the Transformer Design Prediction model (v4.2).

Uses already-uploaded v4.2 artifacts + artifacts/input_priors.json (no retraining):
  GET/HEAD /           -> HTML frontend (templates/index.html)
  GET      /health     -> Startup status & loaded schema diagnostics
  GET      /priors     -> Dataset-verified presets & rating-curve anchors
  GET      /defaults   -> Log-interpolated geometry bounds & median rates for any kVA
  POST     /predict    -> Hybrid MLP + XGBoost prediction with Indian INR / Lakhs / Crores formatting
"""

import json
import math
import os
import sys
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
from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

warnings.filterwarnings("ignore")
torch.set_num_threads(1)

# ---------------------------------------------------------------------------
# CUSTOM TRAINING CALLABLES (REQUIRED TO UNPICKLE xgb_models.pkl ON UVICORN)
# ---------------------------------------------------------------------------

def asymmetric_cost_objective(y_true, y_pred):
    diff = y_pred - y_true
    weight = np.where(diff < 0, 5.0, 1.0)
    return 2.0 * weight * diff, 2.0 * weight


def asymmetric_cost_metric(y_true, y_pred):
    diff = y_pred - y_true
    weight = np.where(diff < 0, 5.0, 1.0)
    return float(np.mean(weight * (diff ** 2)))


def _register_main_stubs():
    main_mod = sys.modules.get("__main__")
    if main_mod is not None:
        if not hasattr(main_mod, "asymmetric_cost_objective"):
            setattr(main_mod, "asymmetric_cost_objective", asymmetric_cost_objective)
        if not hasattr(main_mod, "asymmetric_cost_metric"):
            setattr(main_mod, "asymmetric_cost_metric", asymmetric_cost_metric)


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

# Fallback global p5-p95 ranges if input_priors.json is absent
_GLOBAL_TYPICAL = {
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
# INDIAN CURRENCY FORMATTING HELPERS
# ---------------------------------------------------------------------------

def _format_inr(amount: float) -> str:
    """Format INR with Indian grouping: 41139546 -> '₹ 4,11,39,546'."""
    n = int(round(amount))
    sign = "-" if n < 0 else ""
    s = str(abs(n))
    if len(s) <= 3:
        return f"{sign}₹ {s}"
    last3, rest = s[-3:], s[:-3]
    groups = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    return f"{sign}₹ {','.join(reversed(groups))},{last3}"


def _format_lakhs_crores(amount: float, short: bool = False) -> str:
    """Format INR in Crores (>= 1 Cr) or Lakhs (>= 1 L)."""
    sign = "-" if amount < 0 else ""
    abs_val = abs(amount)
    if abs_val >= 1e7:
        val = abs_val / 1e7
        unit = "Cr" if short else ("Crore" if round(val, 2) == 1.0 else "Crores")
        return f"{sign}₹ {val:.2f} {unit}"
    if abs_val >= 1e5:
        val = abs_val / 1e5
        unit = "L" if short else ("Lakh" if round(val, 2) == 1.0 else "Lakhs")
        return f"{sign}₹ {val:.2f} {unit}"
    return _format_inr(amount)


# ---------------------------------------------------------------------------
# MLP ARCHITECTURE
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
# PRIORS INTERPOLATION HELPERS (input_priors.json)
# ---------------------------------------------------------------------------

def _lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def interpolate_priors(rating_kva: float, rating_curve: list[dict]) -> Optional[dict[str, Any]]:
    """Log-rating interpolation of medians and p5-p95 bounds from input_priors.json."""
    if not rating_curve:
        return None

    curve = sorted(rating_curve, key=lambda x: x["rating_kva"])
    r = max(1.0, float(rating_kva))

    if r <= curve[0]["rating_kva"]:
        lo = hi = curve[0]
        t = 0.0
    elif r >= curve[-1]["rating_kva"]:
        lo = hi = curve[-1]
        t = 0.0
    else:
        lo, hi = curve[0], curve[-1]
        for i in range(len(curve) - 1):
            if curve[i]["rating_kva"] <= r <= curve[i + 1]["rating_kva"]:
                lo, hi = curve[i], curve[i + 1]
                break
        denom = math.log(hi["rating_kva"]) - math.log(lo["rating_kva"])
        t = (math.log(r) - math.log(lo["rating_kva"])) / denom if denom > 0 else 0.0

    medians = {}
    for k, v_lo in lo.get("medians", {}).items():
        v_hi = hi.get("medians", {}).get(k, v_lo)
        medians[k] = round(_lerp(float(v_lo), float(v_hi), t), 2)

    input_p5_p95 = {}
    for k, pair_lo in lo.get("input_p5_p95", {}).items():
        pair_hi = hi.get("input_p5_p95", {}).get(k, pair_lo)
        input_p5_p95[k] = [
            round(_lerp(float(pair_lo[0]), float(pair_hi[0]), t), 2),
            round(_lerp(float(pair_lo[1]), float(pair_hi[1]), t), 2),
        ]

    output_p5_p95 = {}
    for k, pair_lo in lo.get("output_p5_p95", {}).items():
        pair_hi = hi.get("output_p5_p95", {}).get(k, pair_lo)
        output_p5_p95[k] = [
            round(_lerp(float(pair_lo[0]), float(pair_hi[0]), t), 3),
            round(_lerp(float(pair_lo[1]), float(pair_hi[1]), t), 3),
        ]

    return {
        "rating_kva": rating_kva,
        "bracket_kva": [lo["rating_kva"], hi["rating_kva"]],
        "medians": medians,
        "input_p5_p95": input_p5_p95,
        "output_p5_p95": output_p5_p95,
    }


# ---------------------------------------------------------------------------
# FEATURE ENGINEERING (MATCHES schema.pkl v4.2)
# ---------------------------------------------------------------------------

def _parse_freq(series: pd.Series) -> np.ndarray:
    return series.apply(
        lambda x: float(x) if str(x).replace(".", "", 1).isdigit() else 50.0
    ).values.astype(np.float64)


def _lv_phase_voltage(df_raw: pd.DataFrame) -> np.ndarray:
    """Star/Zigzag LV (lowercase y/z in Vector_Group) -> V_line / sqrt(3); Delta LV -> V_line."""
    lv_v = df_raw["LV_Line_Voltage"].values.astype(np.float64)
    vgs = df_raw["Vector_Group"].astype(str).values
    is_star_lv = np.array([("y" in vg or "z" in vg) for vg in vgs], dtype=bool)
    return np.where(is_star_lv, lv_v / np.sqrt(3.0), lv_v)


def add_engineered_features(
    df: pd.DataFrame,
    stacking_factor: float = 0.95,
    std_cd_al: float = 2.0,
    std_cd_cu: float = 3.0,
) -> pd.DataFrame:
    df = df.copy()

    # Fallback if LV_Strip_Al_SE omitted (dataset median ratio is ~0.386x Cu)
    if "LV_Strip_Al_SE" not in df.columns or df["LV_Strip_Al_SE"].isna().any():
        df["LV_Strip_Al_SE"] = df["LV_Strip_Cu_SE"] * 0.386

    df["log_Rating"] = np.log(df["Rating"].clip(lower=1.0))
    df["Rating_cbrt"] = np.cbrt(df["Rating"])
    df["kVA_per_HV_kV"] = df["Rating"] / (df["HV_Line_Voltage"] / 1000.0).clip(lower=0.1)
    df["volt_ratio"] = df["LV_Line_Voltage"] / df["HV_Line_Voltage"].clip(lower=1.0)

    freq = _parse_freq(df["Frequency"])
    phi_max = (df["Core_Area_max"].values / 1e6) * df["Max_Flux_Density_max"].values
    df["EMF_per_turn_proxy"] = df["LV_Line_Voltage"].values / np.clip(4.44 * freq * phi_max, 1e-6, None)

    vt_proxy = 0.45 * np.sqrt(df["Rating"].values)
    theoretical_core_area_m2 = vt_proxy / np.clip(4.44 * freq * df["Max_Flux_Density_max"].values, 0.1, None)
    df["Theoretical_Core_Width"] = np.clip(
        np.sqrt((theoretical_core_area_m2 * 1e6) / stacking_factor), 10.0, None
    )

    df["LV_Current_Amps"] = (df["Rating"] * 1000.0) / (1.732 * df["LV_Line_Voltage"].clip(lower=1.0))
    df["HV_Current_Amps"] = (df["Rating"] * 1000.0) / (1.732 * df["HV_Line_Voltage"].clip(lower=1.0))

    std_cd = np.where(df["Conductor_Material"].astype(str).values == "Al", std_cd_al, std_cd_cu)
    df["Theoretical_LV_Area"] = df["LV_Current_Amps"].values / np.maximum(std_cd, 0.1)
    df["Theoretical_Gap"] = (df["HV_Line_Voltage"] / 1000.0) * 1.2 + 10.0
    df["Impedance_Rating_Coupling"] = df["Rating"] / df["Target_Pct_Impedance"].clip(lower=1.0)

    return df


# ---------------------------------------------------------------------------
# INFERENCE HELPERS
# ---------------------------------------------------------------------------

def _norm_cat(val: Any) -> str:
    if isinstance(val, (float, np.floating)) and float(val).is_integer():
        return str(int(val))
    return str(val).strip()


def _encode(df: pd.DataFrame, feature_cols: list[str], feature_scaler, label_encoders: dict) -> np.ndarray:
    df = df.copy()
    for col in CATEGORICAL_COLS:
        if col not in df.columns or col not in label_encoders:
            continue
        le = label_encoders[col]
        known = set(le.classes_)
        df[col] = df[col].apply(
            lambda x: _norm_cat(x) if _norm_cat(x) in known else le.classes_[0]
        )
        df[col] = le.transform(df[col])

    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required model features: {missing}")

    return feature_scaler.transform(
        df[feature_cols].values.astype(np.float64)
    ).astype(np.float32)


def _unscale_all(y_sc: np.ndarray, target_cols: list[str], target_scalers: dict) -> dict[str, np.ndarray]:
    unscaled = {}
    for i, col in enumerate(target_cols):
        sc = target_scalers.get(col)
        if sc is not None:
            unscaled[col] = sc.inverse_transform(y_sc[:, i:i + 1]).ravel()
    return unscaled


def _to_physical(unscaled_map: dict[str, np.ndarray], df_raw: pd.DataFrame) -> dict[str, np.ndarray]:
    """Two-pass conversion: recover LV_Thickness first, then convert ratio targets to mm."""
    result: dict[str, np.ndarray] = {}

    for col, vals in unscaled_map.items():
        if col == "Total_Cost":
            result["Total_Cost"] = np.exp(np.clip(vals, -20.0, 25.0))
        elif col == "log_Total_Cost" or col in _RATIO_TO_PHYSICAL:
            continue
        else:
            result[col] = vals

    if "Core_Width_Ratio" in unscaled_map:
        result["Core_Width"] = unscaled_map["Core_Width_Ratio"] * df_raw["Theoretical_Core_Width"].values

    if "LV_to_HV_Gap_Ratio" in unscaled_map:
        result["LV_to_HV_Gap"] = unscaled_map["LV_to_HV_Gap_Ratio"] * df_raw["Theoretical_Gap"].values

    if "LV_Width_Dia_Ratio" in unscaled_map:
        lv_thick = np.maximum(result.get("LV_Thickness", np.full(len(df_raw), 5.0)), 0.5)
        theo_w = np.maximum(df_raw["Theoretical_LV_Area"].values / lv_thick, 1.0)
        result["LV_Width_Dia"] = unscaled_map["LV_Width_Dia_Ratio"] * theo_w

    return result


def _derive_lv_turns(phys: dict[str, np.ndarray], df_raw: pd.DataFrame, stacking_factor: float) -> np.ndarray:
    core_w = np.maximum(phys.get("Core_Width", np.full(len(df_raw), 300.0)), 10.0)
    flux = np.maximum(phys.get("Flux_Density", np.full(len(df_raw), 1.6)), 0.2)
    freq = _parse_freq(df_raw["Frequency"])
    v_phase = _lv_phase_voltage(df_raw)
    area_m2 = (core_w ** 2) * stacking_factor / 1e6
    turns = v_phase / (4.44 * freq * flux * area_m2)
    return np.maximum(1.0, turns)


def _xgb_predict_one(model: Any, X_skip: np.ndarray, X_deep: np.ndarray) -> np.ndarray:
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


def _lookup_blend(col: str, blend_weights: Optional[dict]) -> tuple[float, float, Optional[str]]:
    if not blend_weights:
        return 1.0, 0.0, None
    entry = blend_weights.get(col)
    if entry is None:
        alt = _RATIO_TO_PHYSICAL.get(col) or _PHYSICAL_TO_RATIO.get(col)
        entry = blend_weights.get(alt) if alt else None
    if isinstance(entry, dict):
        mw = float(entry.get("mlp_w", 1.0))
        xw = float(entry.get("xgb_w", 1.0 - mw))
        return mw, xw, entry.get("xgb_kind")
    return 1.0, 0.0, None


# ---------------------------------------------------------------------------
# APP STATE & BACKGROUND ARTIFACT LOADER
# ---------------------------------------------------------------------------

class ModelState:
    mlp: Optional[TransformerMLP] = None
    xgb_models: Optional[dict[str, Any]] = None
    blend_weights: Optional[dict] = None
    feature_scaler: Any = None
    target_scalers: Optional[dict] = None
    label_encoders: Optional[dict] = None
    feature_cols: Optional[list[str]] = None
    target_cols: Optional[list[str]] = None
    priors: Optional[dict[str, Any]] = None
    stacking_factor: float = 0.95
    std_cd_al: float = 2.0
    std_cd_cu: float = 3.0
    device: Optional[torch.device] = None
    ready: bool = False
    error: Optional[str] = None
    ready_event: threading.Event = threading.Event()


state = ModelState()


def load_artifacts():
    try:
        _register_main_stubs()
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # 1. Load schema.pkl + mlp_best.pt
        schema_path = os.path.join(ARTIFACT_DIR, "schema.pkl")
        schema = joblib.load(schema_path) if os.path.exists(schema_path) else {}

        ckpt = torch.load(
            os.path.join(ARTIFACT_DIR, "mlp_best.pt"),
            map_location=device,
            weights_only=False,
        )
        state_dict = ckpt["state_dict"] if isinstance(ckpt, dict) and "state_dict" in ckpt else ckpt

        feature_cols = (
            schema.get("feature_names")
            or schema.get("feature_cols")
            or (ckpt.get("feature_cols") if isinstance(ckpt, dict) else None)
        )
        target_cols = (
            schema.get("target_names")
            or schema.get("target_cols")
            or (ckpt.get("target_cols") if isinstance(ckpt, dict) else None)
        )

        n_in = (ckpt.get("n_in") if isinstance(ckpt, dict) else None) or len(feature_cols)
        n_out = (ckpt.get("n_out") if isinstance(ckpt, dict) else None) or len(target_cols)
        hidden = (ckpt.get("hidden") if isinstance(ckpt, dict) else None) or [256, 512, 512, 256]
        dropout = float((ckpt.get("dropout") if isinstance(ckpt, dict) else None) or 0.15)

        mlp = TransformerMLP(n_in=n_in, n_out=n_out, hidden=hidden, dropout=dropout)
        mlp.load_state_dict(state_dict)
        mlp.to(device).eval()

        # 2. Load scalers, encoders, blend weights
        feature_scaler = joblib.load(os.path.join(ARTIFACT_DIR, "feature_scaler.pkl"))
        label_encoders = joblib.load(os.path.join(ARTIFACT_DIR, "label_encoders.pkl"))
        target_scalers = joblib.load(os.path.join(ARTIFACT_DIR, "target_scalers.pkl"))
        blend_weights = joblib.load(os.path.join(ARTIFACT_DIR, "blend_weights.pkl"))

        # 3. Load v4.2 xgb_models.pkl and force CPU on Render
        xgb_models = joblib.load(os.path.join(ARTIFACT_DIR, "xgb_models.pkl"))
        if device.type == "cpu" and isinstance(xgb_models, dict):
            for model in xgb_models.values():
                if hasattr(model, "set_params"):
                    try:
                        model.set_params(device="cpu", n_jobs=1)
                    except Exception:
                        pass
                if hasattr(model, "get_booster"):
                    try:
                        model.get_booster().set_param({"device": "cpu", "nthread": 1})
                    except Exception:
                        pass

        # 4. Load optional input_priors.json
        priors_path = os.path.join(ARTIFACT_DIR, "input_priors.json")
        priors = None
        if os.path.exists(priors_path):
            with open(priors_path, encoding="utf-8") as f:
                priors = json.load(f)

        state.mlp = mlp
        state.xgb_models = xgb_models
        state.blend_weights = blend_weights
        state.feature_scaler = feature_scaler
        state.target_scalers = target_scalers
        state.label_encoders = label_encoders
        state.feature_cols = list(feature_cols)
        state.target_cols = list(target_cols)
        state.priors = priors
        state.stacking_factor = float(schema.get("stacking_factor", 0.95))
        state.std_cd_al = float(schema.get("std_cd_al", 2.0))
        state.std_cd_cu = float(schema.get("std_cd_cu", 3.0))
        state.device = device
        state.ready = True

        print(
            f"[Startup] Ready | device={device} | n_in={n_in} | n_out={n_out} | "
            f"priors={'loaded' if priors else 'missing'} | active_xgb={list(xgb_models.keys())}",
            flush=True,
        )

    except Exception as exc:
        state.error = str(exc)
        print(f"[Startup ERROR] {exc}", flush=True)
    finally:
        state.ready_event.set()


def run_prediction(specs_df: pd.DataFrame) -> tuple[dict[str, float], dict[str, float], dict[str, Any]]:
    df_eng = add_engineered_features(
        specs_df,
        stacking_factor=state.stacking_factor,
        std_cd_al=state.std_cd_al,
        std_cd_cu=state.std_cd_cu,
    )
    X = _encode(df_eng, state.feature_cols, state.feature_scaler, state.label_encoders)
    X_t = torch.from_numpy(X).to(state.device)

    state.mlp.eval()
    with torch.no_grad():
        mlp_out_sc, hidden_features = state.mlp(X_t)

    mlp_out_np = mlp_out_sc.cpu().numpy()
    deep_np = hidden_features.cpu().numpy()
    skip_np = np.hstack([X, deep_np])

    mlp_unscaled = _unscale_all(mlp_out_np, state.target_cols, state.target_scalers)

    xgb_unscaled: dict[str, np.ndarray] = {}
    for col, model in state.xgb_models.items():
        sc = state.target_scalers.get(col)
        if sc is None:
            continue
        pred_sc = _xgb_predict_one(model, skip_np, deep_np).reshape(-1, 1)
        xgb_unscaled[col] = sc.inverse_transform(pred_sc).ravel()

    hybrid_unscaled: dict[str, np.ndarray] = {}
    cost_source = "XGB (100%)"

    for col in state.target_cols:
        if col not in mlp_unscaled:
            continue
        if col in xgb_unscaled:
            mw, xw, _ = _lookup_blend(col, state.blend_weights)
            if col == "Total_Cost":
                mlp_inr = np.exp(np.clip(mlp_unscaled[col], -20.0, 25.0))
                xgb_inr = np.exp(np.clip(xgb_unscaled[col], -20.0, 25.0))
                ratio = float(xgb_inr[0] / max(mlp_inr[0], 1.0))
                if not np.isfinite(xgb_inr[0]) or ratio > 4.0 or ratio < 0.25:
                    hybrid_unscaled[col] = mlp_unscaled[col]
                    cost_source = "MLP fallback (XGB outlier guard)"
                else:
                    blended_inr = mw * mlp_inr + xw * xgb_inr
                    hybrid_unscaled[col] = np.log(np.maximum(blended_inr, 1.0))
                    cost_source = (
                        "XGB (100%)"
                        if mw == 0
                        else f"Blend ({int(round(mw * 100))}% MLP / {int(round(xw * 100))}% XGB)"
                    )
            else:
                hybrid_unscaled[col] = mw * mlp_unscaled[col] + xw * xgb_unscaled[col]
        else:
            hybrid_unscaled[col] = mlp_unscaled[col]

    mlp_phys = _to_physical(mlp_unscaled, df_eng)
    hybrid_phys = _to_physical(hybrid_unscaled, df_eng)

    mlp_phys["LV_Turns"] = _derive_lv_turns(mlp_phys, df_eng, state.stacking_factor)
    hybrid_phys["LV_Turns"] = _derive_lv_turns(hybrid_phys, df_eng, state.stacking_factor)

    mlp_out = {k: float(v[0]) for k, v in mlp_phys.items() if k in _PRIMARY_TARGET_DISPLAY}
    hybrid_out = {k: float(v[0]) for k, v in hybrid_phys.items() if k in _PRIMARY_TARGET_DISPLAY}

    lv_area_mm2 = hybrid_out.get("LV_Width_Dia", 0.0) * hybrid_out.get("LV_Thickness", 0.0)
    lv_current_a = float(df_eng["LV_Current_Amps"].iloc[0])
    j_lv = lv_current_a / max(lv_area_mm2, 1e-3)

    meta = {
        "cost_source": cost_source,
        "lv_turns_rounded": int(round(hybrid_out.get("LV_Turns", 1.0))),
        "lv_conductor_area_mm2": round(lv_area_mm2, 2),
        "lv_current_density_a_mm2": round(j_lv, 2),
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
    version="4.2.2",
    lifespan=lifespan,
)


class TransformerSpec(BaseModel):
    Rating:               float = Field(..., gt=0, description="kVA rating (25-150000)")
    HV_Line_Voltage:      float = Field(..., gt=0, description="HV side line voltage (V)")
    LV_Line_Voltage:      float = Field(..., gt=0, description="LV side line voltage (V)")
    Frequency:            float = Field(50, description="50 or 60 Hz")
    Vector_Group:         str   = Field(..., description="Dy11y11 | Dyn1 | Dyn11 | Dzn0 | YNd11 | YNyn0")
    Target_Pct_Impedance: float = Field(..., gt=0, description="% impedance")
    Cooling_Type:         str   = Field(..., description="KNAF | KNAN | ODAF | OFAF | ONAF | ONAN")
    Standard_BIL:         float = Field(..., gt=0, description="kV BIL")
    Conductor_Material:   str   = Field(..., description="Cu or Al")
    Core_Grade:           str   = Field(..., description="AMST | Hi-B | M4 | M5 | M6 | NL-M4 | ZDKH")
    Max_Flux_Density_max: float = Field(..., gt=0, description="Max flux density (T)")
    No_Load_Loss:         float = Field(..., gt=0, description="Guaranteed no-load loss (W)")
    Load_Loss:            float = Field(..., gt=0, description="Guaranteed load loss (W)")
    Capitalization:       int   = Field(0, description="0 = no capitalisation, 1 = capitalised")
    AMTSA1:               float = Field(..., gt=0, description="Core steel (INR/kg)")
    LV_Strip_Al_SE:       Optional[float] = Field(None, gt=0, description="LV conductor Al (INR/kg)")
    LV_Strip_Cu_SE:       float = Field(..., gt=0, description="LV conductor Cu (INR/kg)")
    HV_Wire_Cu_SE:        float = Field(..., gt=0, description="HV conductor Cu (INR/kg)")
    Oil_Cost:             float = Field(..., gt=0, description="Transformer oil (INR/litre)")
    MS_Cost:              float = Field(..., gt=0, description="Mild steel tank (INR/kg)")
    PS_Radiator_Cost:     float = Field(..., gt=0, description="Radiator panel (INR/unit)")
    Insulation_Cost:      float = Field(..., gt=0, description="Insulation paper (INR/kg)")
    Other_Material_Cost:  float = Field(..., ge=0, description="Sundry materials (INR)")
    Core_Area_min:        float = Field(..., gt=0, description="Min core cross-section (mm^2)")
    Core_Area_max:        float = Field(..., gt=0, description="Max core cross-section (mm^2)")
    Window_Height_min:    float = Field(..., gt=0, description="Min window height (mm)")
    Window_Height_max:    float = Field(..., gt=0, description="Max window height (mm)")
    Window_Width_min:     float = Field(..., gt=0, description="Min window width (mm)")
    Window_Width_max:     float = Field(..., gt=0, description="Max window width (mm)")


@app.api_route("/", methods=["GET", "HEAD"], response_class=HTMLResponse)
async def index():
    with open(_HTML_FILE, encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


@app.get("/health")
async def health():
    return {
        "status": "ready" if state.ready else ("error" if state.error else "loading"),
        "error": state.error,
        "device": str(state.device) if state.device else None,
        "n_in": len(state.feature_cols) if state.feature_cols else None,
        "n_out": len(state.target_cols) if state.target_cols else None,
        "priors_loaded": state.priors is not None,
        "active_xgb": list(state.xgb_models.keys()) if state.xgb_models else [],
    }


@app.get("/priors")
async def get_priors():
    if not state.ready:
        state.ready_event.wait(timeout=15.0)
    if state.priors is None:
        return {"presets": {}, "anchors_kva": []}
    return {
        "presets": state.priors.get("presets", {}),
        "anchors_kva": [row["rating_kva"] for row in state.priors.get("rating_curve", [])],
    }


@app.get("/defaults")
async def get_defaults(rating: float = Query(..., gt=0, le=250000)):
    if not state.ready:
        state.ready_event.wait(timeout=15.0)
    if state.priors is None or not state.priors.get("rating_curve"):
        raise HTTPException(status_code=404, detail="input_priors.json not found in artifacts/.")
    result = interpolate_priors(rating, state.priors["rating_curve"])
    if result is None:
        raise HTTPException(status_code=404, detail="No rating anchors available.")
    return result


@app.post("/predict")
async def predict(spec: TransformerSpec):
    if not state.ready:
        state.ready_event.wait(timeout=15.0)
    if state.error:
        raise HTTPException(status_code=500, detail=f"Model load failed: {state.error}")
    if not state.ready:
        raise HTTPException(status_code=503, detail="Model is still loading. Retry in a few seconds.")

    row_dict = spec.model_dump()
    if row_dict.get("LV_Strip_Al_SE") is None:
        row_dict["LV_Strip_Al_SE"] = round(row_dict["LV_Strip_Cu_SE"] * 0.386, 2)

    specs_df = pd.DataFrame([row_dict])

    try:
        mlp_out, hybrid_out, meta = run_prediction(specs_df)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")

    warnings_out: list[str] = []

    # 1. Band-aware input & output p5-p95 checks using input_priors.json
    band_priors = (
        interpolate_priors(spec.Rating, state.priors.get("rating_curve", []))
        if state.priors else None
    )

    if band_priors:
        for col, (lo, hi) in band_priors["input_p5_p95"].items():
            val = float(row_dict.get(col, 0.0))
            if val < lo * 0.75 or val > hi * 1.35:
                warnings_out.append(
                    f"Input {col} = {val:,.1f} is outside typical {spec.Rating:g} kVA training bounds "
                    f"({lo:,.1f} – {hi:,.1f}) — click 'Auto-fill Bounds' to align"
                )

        for col, val in hybrid_out.items():
            bounds = band_priors["output_p5_p95"].get(col)
            if bounds is not None:
                lo, hi = bounds
                pad = max(abs(hi) * 0.08, 0.5) if lo == hi else 0.0
                if val < (lo - pad) or val > (hi + pad):
                    warnings_out.append(
                        f"{col} = {val:.3g} is outside the {spec.Rating:g} kVA p5–p95 range ({lo:.3g} – {hi:.3g})"
                    )
    else:
        for col, val in hybrid_out.items():
            lo, hi = _GLOBAL_TYPICAL.get(col, (None, None))
            if lo is not None and (val < lo or val > hi):
                warnings_out.append(
                    f"{col} = {val:.3g} is outside the global p5–p95 training range ({lo:.3g} – {hi:.3g})"
                )

    # 2. Physics sanity checks
    if hybrid_out.get("HV_Width_Dia", 1.0) <= 0:
        warnings_out.append("HV_Width_Dia predicted <= 0 mm (out-of-distribution input).")

    flux = hybrid_out.get("Flux_Density", 0.0)
    if flux > spec.Max_Flux_Density_max:
        warnings_out.append(
            f"Flux_Density ({flux:.3f} T) exceeds Max_Flux_Density_max ({spec.Max_Flux_Density_max:.3f} T)"
        )

    j_lv = meta["lv_current_density_a_mm2"]
    if j_lv < 1.0 or j_lv > 4.5:
        warnings_out.append(
            f"Implied LV current density ({j_lv:.2f} A/mm²) is outside typical range (1.2 – 4.0 A/mm²)"
        )

    if meta["cost_source"].startswith("MLP fallback"):
        warnings_out.append("Cost fell back to MLP because XGBoost deviated >4x from MLP.")

    # Format display payload with Indian comma grouping + Lakhs/Crores
    formatted_hybrid, formatted_mlp = {}, {}
    for col in _PRIMARY_TARGET_DISPLAY:
        unit = TARGET_UNITS.get(col, "")
        h = hybrid_out.get(col, 0.0)
        m = mlp_out.get(col, 0.0)
        if col == "Total_Cost":
            formatted_hybrid[col] = {
                "value": round(h, 0),
                "display": _format_inr(h),
                "unit": unit,
                "lakh": _format_lakhs_crores(h, short=False),
                "short": _format_lakhs_crores(h, short=True),
            }
            formatted_mlp[col] = {
                "value": round(m, 0),
                "display": _format_inr(m),
                "unit": unit,
                "lakh": _format_lakhs_crores(m, short=False),
                "short": _format_lakhs_crores(m, short=True),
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


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("app:app", host="0.0.0.0", port=port, reload=False)