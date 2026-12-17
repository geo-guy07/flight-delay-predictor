"""Lightweight FastAPI backend for Docker deployment (<200 MB deps, native LightGBM boosters)."""

from __future__ import annotations

import datetime as dt
import json
import sys
import types
from pathlib import Path

try:
    import scipy.sparse  # noqa: F401
except ImportError:
    _sp = types.ModuleType("scipy")
    _sps = types.ModuleType("scipy.sparse")

    class _SparseDummy:
        pass

    _sps.issparse = lambda x: False
    _sps.csr_matrix = _SparseDummy
    _sps.csc_matrix = _SparseDummy
    _sps.spmatrix = _SparseDummy
    _sp.sparse = _sps
    sys.modules["scipy"] = _sp
    sys.modules["scipy.sparse"] = _sps

import lightgbm as lgb
import numpy as np
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "model" if (ROOT / "model").exists() else ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"
STATIC_DIR = ROOT / "static"

US_HOLIDAYS_2015 = [
    dt.date(2015, 1, 1), dt.date(2015, 1, 19), dt.date(2015, 2, 16),
    dt.date(2015, 5, 25), dt.date(2015, 7, 4), dt.date(2015, 9, 7),
    dt.date(2015, 11, 26), dt.date(2015, 12, 25),
]

REF = json.loads((MODEL_DIR / "app_reference.json").read_text())
METRICS = json.loads((MODEL_DIR / "metrics_summary.json").read_text())
SPEC = json.loads((DATA_DIR / "feature_spec.json").read_text())

BOOSTERS = {
    "a_user": lgb.Booster(model_file=str(MODEL_DIR / "best_target_a_user.txt")),
    "b_user": lgb.Booster(model_file=str(MODEL_DIR / "best_target_b_user.txt")),
    "a_ind": lgb.Booster(model_file=str(MODEL_DIR / "best_target_a_industry.txt")),
    "b_ind": lgb.Booster(model_file=str(MODEL_DIR / "best_target_b_industry.txt")),
}

CAT_INDEX = {col: {v: i for i, v in enumerate(vals)} for col, vals in REF["categories"].items()}

app = FastAPI(title="Flight Delay Analyzer | MITS SIP 2026")
if FIG_DIR.exists():
    app.mount("/figures", StaticFiles(directory=str(FIG_DIR)), name="figures")


class PredictRequest(BaseModel):
    horizon: str = Field("user", pattern="^(user|industry)$")
    airline: str
    origin: str
    dest: str
    flight_date: str
    dep_time: str
    distance: int = Field(..., ge=30, le=5500)
    sched_time: int = Field(..., ge=20, le=700)
    threshold: float = Field(0.220, ge=0.05, le=0.95)
    leg_num: int = Field(1, ge=1, le=12)
    has_prior_leg: bool = True
    turnaround_min: float | None = 55.0
    prev_leg_known: bool = True
    prev_leg_delay: float | None = 28.0
    prev_leg_overdue: bool = False


def build_matrix(req: PredictRequest, horizon: str) -> tuple[np.ndarray, dict]:
    d = dt.date.fromisoformat(req.flight_date)
    hh, mm = (int(x) for x in req.dep_time.split(":")[:2])
    dow = d.isoweekday()
    ref_date = dt.date(2015, d.month, min(d.day, 28 if d.month == 2 else d.day))
    is_holiday = int(any(abs((ref_date - h).days) <= 2 for h in US_HOLIDAYS_2015))

    dep_min = hh * 60 + mm
    arr_min = (dep_min + req.sched_time) % 1440
    bank_factor = 0.07 if 6 <= hh <= 21 else 0.025

    al_p = REF["priors"]["airline"].get(req.airline, {"AIRLINE_PAST_LATE_RATE": 0.18})
    orig_p = REF["priors"]["origin"].get(req.origin, {"ORIG_PAST_LATE_RATE": 0.18, "ORIG_DAILY_FLIGHTS": 250.0})
    dest_p = REF["priors"]["dest"].get(req.dest, {"DEST_PAST_LATE_RATE": 0.18, "DEST_DAILY_FLIGHTS": 250.0})
    route_p = REF["priors"]["route"].get(
        f"{req.origin}-{req.dest}",
        {"ROUTE_PAST_LATE_RATE": (orig_p["ORIG_PAST_LATE_RATE"] + dest_p["DEST_PAST_LATE_RATE"]) / 2},
    )

    orig_daily = float(orig_p.get("ORIG_DAILY_FLIGHTS", 250.0))
    dest_daily = float(dest_p.get("DEST_DAILY_FLIGHTS", 250.0))

    vals = {
        "DAY_OF_WEEK": dow,
        "AIRLINE": CAT_INDEX["AIRLINE"].get(req.airline, np.nan),
        "ORIGIN_AIRPORT": CAT_INDEX["ORIGIN_AIRPORT"].get(req.origin, np.nan),
        "DESTINATION_AIRPORT": CAT_INDEX["DESTINATION_AIRPORT"].get(req.dest, np.nan),
        "DEP_MIN_OF_DAY": dep_min,
        "ARR_MIN_OF_DAY": arr_min,
        "SCHEDULED_TIME": float(req.sched_time),
        "DISTANCE": int(req.distance),
        "MONTH_SIN": float(np.sin(2 * np.pi * d.month / 12.0)),
        "MONTH_COS": float(np.cos(2 * np.pi * d.month / 12.0)),
        "IS_WEEKEND": int(dow in (6, 7)),
        "IS_HOLIDAY_WINDOW": is_holiday,
        "ORIG_DAILY_FLIGHTS": orig_daily,
        "DEST_DAILY_FLIGHTS": dest_daily,
        "ORIG_HOUR_FLIGHTS": max(1.0, round(orig_daily * bank_factor)),
        "ROUTE_PAST_LATE_RATE": float(route_p["ROUTE_PAST_LATE_RATE"]),
    }

    if horizon == "industry":
        turn = float(req.turnaround_min) if (req.has_prior_leg and req.turnaround_min is not None) else np.nan
        p_known = int(req.has_prior_leg and req.prev_leg_known)
        p_delay = float(req.prev_leg_delay) if (p_known and req.prev_leg_delay is not None) else np.nan
        p_over = int(req.has_prior_leg and not req.prev_leg_known and req.prev_leg_overdue)
        vals.update({
            "AIRCRAFT_LEG_NUM_TODAY": int(req.leg_num),
            "SCHED_TURNAROUND_MIN": turn,
            "PREV_LEG_KNOWN": p_known,
            "PREV_LEG_ARR_DELAY": p_delay,
            "PREV_LEG_OVERDUE": p_over,
        })
        cols = SPEC["horizon_b_industry_features"]
    else:
        cols = SPEC["horizon_a_user_features"]

    arr = np.array([[float(vals[c]) if vals[c] is not None else np.nan for c in cols]], dtype=np.float64)
    context = {
        "route_late_pct": round(float(route_p["ROUTE_PAST_LATE_RATE"]) * 100, 1),
        "origin_late_pct": round(float(orig_p["ORIG_PAST_LATE_RATE"]) * 100, 1),
        "dest_late_pct": round(float(dest_p["DEST_PAST_LATE_RATE"]) * 100, 1),
        "airline_late_pct": round(float(al_p["AIRLINE_PAST_LATE_RATE"]) * 100, 1),
        "national_avg_pct": 17.9,
        "is_holiday_window": bool(is_holiday),
        "arr_time": f"{arr_min // 60:02d}:{arr_min % 60:02d}",
    }
    return arr, context


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/meta")
def meta():
    return {
        "airlines": REF["airlines"],
        "airports": REF["airports"],
        "routes": REF["routes"],
        "metrics": METRICS,
    }


@app.post("/api/predict")
def predict(req: PredictRequest):
    if req.airline not in REF["airlines"] or req.origin not in REF["airports"] or req.dest not in REF["airports"]:
        raise HTTPException(status_code=400, detail="Unknown airline or airport code.")

    xu, ctx = build_matrix(req, "user")
    exp_user = float(BOOSTERS["a_user"].predict(xu)[0])
    prob_user = float(BOOSTERS["b_user"].predict(xu)[0])

    if req.horizon == "industry":
        xi, _ = build_matrix(req, "industry")
        exp_delay = float(BOOSTERS["a_ind"].predict(xi)[0])
        late_prob = float(BOOSTERS["b_ind"].predict(xi)[0])
    else:
        exp_delay, late_prob = exp_user, prob_user

    if late_prob >= 0.30:
        risk_level = "high"
    elif late_prob >= req.threshold:
        risk_level = "moderate"
    else:
        risk_level = "low"

    return {
        "expected_delay_min": round(exp_delay, 1),
        "late_probability": round(late_prob, 4),
        "user_baseline_delay_min": round(exp_user, 1),
        "user_baseline_probability": round(prob_user, 4),
        "risk_level": risk_level,
        "cancel_rate_pct": REF["airlines"][req.airline]["cancel_pct"],
        "context": ctx,
    }
