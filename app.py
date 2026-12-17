"""Flight Delay Analyzer — MITS SIP 2026 (Team 5)."""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Flight Delay Analyzer",
    layout="wide",
    initial_sidebar_state="collapsed",
)

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "processed"
MODEL_DIR = ROOT / "model" if (ROOT / "model").exists() else ROOT / "models"
FIG_DIR = ROOT / "reports" / "figures"

US_HOLIDAYS_2015 = [
    dt.date(2015, 1, 1), dt.date(2015, 1, 19), dt.date(2015, 2, 16),
    dt.date(2015, 5, 25), dt.date(2015, 7, 4), dt.date(2015, 9, 7),
    dt.date(2015, 11, 26), dt.date(2015, 12, 25),
]

SEASON_MAP = {
    12: "Winter", 1: "Winter", 2: "Winter",
    3: "Spring", 4: "Spring", 5: "Spring",
    6: "Summer", 7: "Summer", 8: "Summer",
    9: "Autumn", 10: "Autumn", 11: "Autumn",
}

st.markdown(
    """
    <style>
    .block-container { padding-top: 2rem; max-width: 1180px; }
    h1 { font-weight: 700; letter-spacing: -0.02em; margin-bottom: 0.15rem; }
    div[data-testid="stMetricValue"] { font-size: 1.75rem; font-weight: 700; }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_bundle():
    ref = json.loads((MODEL_DIR / "app_reference.json").read_text())
    metrics = json.loads((MODEL_DIR / "metrics_summary.json").read_text())
    spec_path = MODEL_DIR / "feature_spec.json"
    if not spec_path.exists():
        spec_path = DATA_DIR / "feature_spec.json"
    spec = json.loads(spec_path.read_text())
    models = {
        "a_user": joblib.load(MODEL_DIR / "best_target_a_user.joblib"),
        "b_user": joblib.load(MODEL_DIR / "best_target_b_user.joblib"),
        "a_ind": joblib.load(MODEL_DIR / "best_target_a_industry.joblib"),
        "b_ind": joblib.load(MODEL_DIR / "best_target_b_industry.joblib"),
    }
    return ref, metrics, spec, models


def build_feature_row(
    ref: dict,
    spec: dict,
    airline: str,
    origin: str,
    dest: str,
    flight_date: dt.date,
    dep_time: dt.time,
    distance: int,
    sched_time: int,
    horizon: str,
    leg_num: int = 1,
    turnaround_min: float | None = None,
    prev_leg_known: bool = False,
    prev_leg_delay: float | None = None,
    prev_leg_overdue: bool = False,
) -> pd.DataFrame:
    month = flight_date.month
    day = flight_date.day
    dow = flight_date.isoweekday()
    ref_date = dt.date(2015, month, min(day, 28 if month == 2 else day))
    is_holiday = int(any(abs((ref_date - h).days) <= 2 for h in US_HOLIDAYS_2015))

    dep_min = dep_time.hour * 60 + dep_time.minute
    arr_min = (dep_min + sched_time) % 1440
    dep_hr = dep_time.hour
    arr_hr = arr_min // 60

    if dep_hr <= 5:
        time_band = "Early_00_05"
    elif dep_hr <= 11:
        time_band = "Morning_06_11"
    elif dep_hr <= 17:
        time_band = "Afternoon_12_17"
    else:
        time_band = "Evening_18_23"

    al_p = ref["priors"]["airline"].get(airline, {"AIRLINE_PAST_LATE_RATE": 0.18, "AIRLINE_PAST_MEAN_DELAY": 4.4})
    orig_p = ref["priors"]["origin"].get(origin, {"ORIG_PAST_LATE_RATE": 0.18, "ORIG_PAST_MEAN_DELAY": 4.4, "ORIG_DAILY_FLIGHTS": 250.0})
    dest_p = ref["priors"]["dest"].get(dest, {"DEST_PAST_LATE_RATE": 0.18, "DEST_PAST_MEAN_DELAY": 4.4, "DEST_DAILY_FLIGHTS": 250.0})
    route_p = ref["priors"]["route"].get(
        f"{origin}-{dest}",
        {
            "ROUTE_PAST_LATE_RATE": (orig_p["ORIG_PAST_LATE_RATE"] + dest_p["DEST_PAST_LATE_RATE"]) / 2,
            "ROUTE_PAST_MEAN_DELAY": (orig_p["ORIG_PAST_MEAN_DELAY"] + dest_p["DEST_PAST_MEAN_DELAY"]) / 2,
        },
    )

    orig_geo = ref["airports"].get(origin, {})
    dest_geo = ref["airports"].get(dest, {})
    orig_daily = float(orig_p.get("ORIG_DAILY_FLIGHTS", 250.0))
    dest_daily = float(dest_p.get("DEST_DAILY_FLIGHTS", 250.0))
    bank_factor = 0.07 if 6 <= dep_hr <= 21 else 0.025

    row = {
        "MONTH": month, "DAY": day, "DAY_OF_WEEK": dow,
        "AIRLINE": airline, "ORIGIN_AIRPORT": origin, "DESTINATION_AIRPORT": dest,
        "DEP_HOUR": dep_hr, "ARR_HOUR": arr_hr, "DEP_MIN_OF_DAY": dep_min, "ARR_MIN_OF_DAY": arr_min,
        "SCHEDULED_TIME": float(sched_time), "DISTANCE": int(distance),
        "DEP_HOUR_SIN": float(np.sin(2 * np.pi * dep_min / 1440.0)),
        "DEP_HOUR_COS": float(np.cos(2 * np.pi * dep_min / 1440.0)),
        "MONTH_SIN": float(np.sin(2 * np.pi * month / 12.0)),
        "MONTH_COS": float(np.cos(2 * np.pi * month / 12.0)),
        "DOW_SIN": float(np.sin(2 * np.pi * dow / 7.0)),
        "DOW_COS": float(np.cos(2 * np.pi * dow / 7.0)),
        "TIME_BAND": time_band, "SEASON": SEASON_MAP[month],
        "IS_WEEKEND": int(dow in (6, 7)),
        "IS_RED_EYE": int(dep_hr >= 22 or dep_hr < 5),
        "IS_HOLIDAY_WINDOW": is_holiday,
        "SCHEDULED_SPEED_MPH": float(distance / max(sched_time / 60.0, 0.25)),
        "ORIGIN_LAT": orig_geo.get("lat"), "ORIGIN_LON": orig_geo.get("lon"),
        "DEST_LAT": dest_geo.get("lat"), "DEST_LON": dest_geo.get("lon"),
        "ORIG_DAILY_FLIGHTS": orig_daily, "DEST_DAILY_FLIGHTS": dest_daily,
        "ORIG_HOUR_FLIGHTS": max(1.0, round(orig_daily * bank_factor)),
        "DEST_HOUR_FLIGHTS": max(1.0, round(dest_daily * bank_factor)),
        "AIRLINE_PAST_LATE_RATE": float(al_p["AIRLINE_PAST_LATE_RATE"]),
        "AIRLINE_PAST_MEAN_DELAY": float(al_p["AIRLINE_PAST_MEAN_DELAY"]),
        "ORIG_PAST_LATE_RATE": float(orig_p["ORIG_PAST_LATE_RATE"]),
        "ORIG_PAST_MEAN_DELAY": float(orig_p["ORIG_PAST_MEAN_DELAY"]),
        "DEST_PAST_LATE_RATE": float(dest_p["DEST_PAST_LATE_RATE"]),
        "DEST_PAST_MEAN_DELAY": float(dest_p["DEST_PAST_MEAN_DELAY"]),
        "ROUTE_PAST_LATE_RATE": float(route_p["ROUTE_PAST_LATE_RATE"]),
        "ROUTE_PAST_MEAN_DELAY": float(route_p["ROUTE_PAST_MEAN_DELAY"]),
    }

    if horizon == "industry":
        row.update({
            "AIRCRAFT_LEG_NUM_TODAY": int(leg_num),
            "SCHED_TURNAROUND_MIN": np.nan if turnaround_min is None else float(turnaround_min),
            "PREV_LEG_KNOWN": int(prev_leg_known),
            "PREV_LEG_ARR_DELAY": float(prev_leg_delay) if (prev_leg_known and prev_leg_delay is not None) else np.nan,
            "PREV_LEG_OVERDUE": int(prev_leg_overdue and not prev_leg_known),
        })
        cols = spec["horizon_b_industry_features"]
    else:
        cols = spec["horizon_a_user_features"]

    frame = pd.DataFrame([row])[cols]
    for col, cats in ref["categories"].items():
        if col in frame.columns:
            frame[col] = pd.Categorical(frame[col], categories=cats)
    return frame


ref, metrics, spec, models = load_bundle()

st.title("Flight Delay Analyzer")
st.caption("MITS SIP 2026 · Team 5 | Pre-departure delay prediction trained on 2015 US DOT records (5.82M flights)")

tab_pred, tab_perf, tab_eda = st.tabs(["Predictor", "Model Evaluation", "EDA & Error Analysis"])

with tab_pred:
    left_col, right_col = st.columns([1.0, 1.3], gap="large")

    with left_col:
        with st.container(border=True):
            st.subheader("Flight Parameters")
            horizon_choice = st.radio(
                "Prediction Horizon",
                ["User (Schedule-Ahead)", "Industry Ops (2h Pre-Departure)"],
                horizontal=True,
            )
            is_industry = horizon_choice.startswith("Industry")

            airline_codes = sorted(ref["airlines"].keys())
            airline = st.selectbox(
                "Airline",
                airline_codes,
                index=airline_codes.index("AA") if "AA" in airline_codes else 0,
                format_func=lambda c: f"{c} — {ref['airlines'][c]['name']}",
            )

            c_o, c_d = st.columns(2)
            origin_codes = sorted(c for c in ref["routes"].keys() if c in ref["airports"])
            origin = c_o.selectbox(
                "Origin",
                origin_codes,
                index=origin_codes.index("ORD") if "ORD" in origin_codes else 0,
                format_func=lambda c: f"{c} — {ref['airports'][c]['city']}",
            )
            valid_dests = sorted(d for d in ref["routes"].get(origin, {}).keys() if d in ref["airports"])
            dest = c_d.selectbox(
                "Destination",
                valid_dests,
                index=valid_dests.index("LGA") if "LGA" in valid_dests else 0,
                format_func=lambda c: f"{c} — {ref['airports'][c]['city']}",
            )

            c_dt, c_tm = st.columns(2)
            flight_date = c_dt.date_input("Date", value=dt.date(2015, 12, 18), min_value=dt.date(2015, 1, 1), max_value=dt.date(2026, 12, 31))
            dep_time = c_tm.time_input("Scheduled Departure", value=dt.time(18, 30), step=dt.timedelta(minutes=15))

            default_dist, default_time = ref["routes"].get(origin, {}).get(dest, [800, 130])
            c_dist, c_dur = st.columns(2)
            distance = c_dist.number_input("Distance (miles)", min_value=30, max_value=5500, value=int(default_dist))
            sched_time = c_dur.number_input("Scheduled Time (min)", min_value=20, max_value=700, value=int(default_time))

            leg_num, turnaround_min, prev_known, prev_delay, prev_overdue = 1, None, False, None, False
            if is_industry:
                st.divider()
                st.markdown("**Aircraft Rotation (T - 120 min)**")
                ic1, ic2 = st.columns(2)
                leg_num = ic1.number_input("Leg # Today", min_value=1, max_value=10, value=3)
                has_turn = ic2.checkbox("Prior Leg Today", value=True)
                turnaround_min = ic1.number_input("Turnaround (min)", min_value=20, max_value=720, value=55, disabled=not has_turn) if has_turn else None
                prev_known = ic2.checkbox("Prior Leg Landed", value=True, disabled=not has_turn)
                if has_turn and prev_known:
                    prev_delay = st.slider("Prior Leg Arrival Delay (min)", min_value=-40, max_value=240, value=28)
                elif has_turn:
                    prev_overdue = st.checkbox("Prior Leg Overdue", value=True)

            alert_mode = st.selectbox(
                "Alert Threshold",
                ["High Recall (0.188)", "Balanced (0.220)", "High Confidence (0.350)"],
                index=1,
            )
            thr = {"High Recall (0.188)": 0.188, "Balanced (0.220)": 0.220, "High Confidence (0.350)": 0.350}[alert_mode]

    X_user = build_feature_row(ref, spec, airline, origin, dest, flight_date, dep_time, int(distance), int(sched_time), "user")
    exp_user = float(models["a_user"].predict(X_user)[0])
    prob_user = float(models["b_user"].predict_proba(X_user)[0, 1])

    if is_industry:
        X_active = build_feature_row(
            ref, spec, airline, origin, dest, flight_date, dep_time, int(distance), int(sched_time),
            "industry", leg_num, turnaround_min, prev_known, prev_delay, prev_overdue,
        )
        exp_delay = float(models["a_ind"].predict(X_active)[0])
        late_prob = float(models["b_ind"].predict_proba(X_active)[0, 1])
    else:
        X_active, exp_delay, late_prob = X_user, exp_user, prob_user

    arr_dt = dt.datetime.combine(flight_date, dep_time) + dt.timedelta(minutes=int(sched_time))
    o_info, d_info = ref["airports"][origin], ref["airports"][dest]
    cancel_pct = ref["airlines"][airline]["cancel_pct"]

    with right_col:
        with st.container(border=True):
            st.subheader(f"{origin} → {dest}  ·  {ref['airlines'][airline]['name']}")
            st.caption(
                f"{o_info['city']}, {o_info['state']} ({dep_time.strftime('%H:%M')}) to "
                f"{d_info['city']}, {d_info['state']} ({arr_dt.strftime('%H:%M')}) · "
                f"{int(distance):,} mi · {int(sched_time)} min · {flight_date.strftime('%a, %d %b %Y')}"
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Expected Delay (Target A)", f"{exp_delay:+.1f} min")
            m2.metric("Late >15m Risk (Target B)", f"{late_prob:.1%}")
            m3.metric("Carrier Cancel Rate", f"{cancel_pct:.2f}%")

            st.progress(min(1.0, max(0.0, late_prob)), text=f"Predicted delay probability: {late_prob:.1%} (alert cutoff: {thr:.1%})")

            if late_prob >= 0.30:
                st.error(f"High Delay Warning — Predicted risk ({late_prob:.1%}) exceeds 30%.")
            elif late_prob >= thr:
                st.warning(f"Delay Alert — Predicted risk ({late_prob:.1%}) exceeds {thr:.1%} cutoff.")
            else:
                st.success(f"Low Delay Risk — Predicted risk ({late_prob:.1%}) is below {thr:.1%} cutoff.")

            if is_industry:
                st.caption(
                    f"Schedule-Ahead baseline for this flight: {exp_user:+.1f} min expected delay, {prob_user:.1%} late probability."
                )

        with st.container(border=True):
            orig_late = float(ref["priors"]["origin"].get(origin, {}).get("ORIG_PAST_LATE_RATE", 0.179))
            dest_late = float(ref["priors"]["dest"].get(dest, {}).get("DEST_PAST_LATE_RATE", 0.179))
            al_late = float(ref["priors"]["airline"].get(airline, {}).get("AIRLINE_PAST_LATE_RATE", 0.179))
            route_late = float(X_active["ROUTE_PAST_LATE_RATE"].iloc[0])
            context_df = pd.DataFrame({
                "Segment": [
                    f"Route ({origin}-{dest})",
                    f"Origin ({origin})",
                    f"Destination ({dest})",
                    f"Carrier ({airline})",
                    "2015 National Avg",
                ],
                "Late >15m Rate (%)": [
                    round(route_late * 100, 1),
                    round(orig_late * 100, 1),
                    round(dest_late * 100, 1),
                    round(al_late * 100, 1),
                    17.9,
                ],
            })
            bars = (
                alt.Chart(context_df)
                .mark_bar(cornerRadiusEnd=3)
                .encode(
                    x=alt.X("Late >15m Rate (%):Q", title="Historical Late (>15m) Rate (%)", scale=alt.Scale(domain=[0, max(35, float(context_df["Late >15m Rate (%)"].max()) + 6)])),
                    y=alt.Y("Segment:N", sort="-x", title=None, axis=alt.Axis(labelLimit=180)),
                    color=alt.condition(
                        alt.datum.Segment == "2015 National Avg",
                        alt.value("#94A3B8"),
                        alt.value("#1D4ED8"),
                    ),
                    tooltip=["Segment", "Late >15m Rate (%)"],
                )
            )
            labels = (
                alt.Chart(context_df)
                .mark_text(align="left", baseline="middle", dx=5, color="#0F172A", fontSize=12)
                .encode(
                    x="Late >15m Rate (%):Q",
                    y=alt.Y("Segment:N", sort="-x"),
                    text=alt.Text("Late >15m Rate (%):Q", format=".1f"),
                )
            )
            chart = (
                (bars + labels)
                .properties(height=alt.Step(34), title="Historical Congestion Context (Strictly Past Priors)")
                .configure_view(strokeWidth=0)
            )
            st.altair_chart(chart, width="stretch")

with tab_perf:
    st.subheader("Month 12 Untouched Test Evaluation (469,717 Flights)")
    c1, c2 = st.columns(2)
    with c1:
        st.markdown("**Target A — Arrival Delay (Minutes)**")
        st.dataframe(pd.DataFrame(metrics["test_regression"]).T, width="stretch")
    with c2:
        st.markdown("**Target B — Late > 15 Min Classification**")
        st.dataframe(pd.DataFrame(metrics["test_classification"]).T, width="stretch")

    st.caption(
        "Note on Thresholds: 80.13% of Month 12 flights are on-time (Dummy accuracy = 80.13%, recall = 0%). "
        "F1-optimal cutoffs (0.188 User / 0.197 Industry) achieve 61.7%–68.2% accuracy with 45%–51% delay recall; cutoffs 0.35–0.50 restore 80.1%–80.8% accuracy."
    )

    for fname, caption in [
        ("07_threshold_and_decile_lift.png", "Threshold Tradeoff & Decile Risk Lift (Month 12 Test)"),
        ("08_shap_feature_importance.png", "TreeSHAP Global Feature Importance (User vs. Industry)"),
    ]:
        fpath = FIG_DIR / fname
        if fpath.exists():
            st.image(str(fpath), caption=caption, width="stretch")

with tab_eda:
    st.subheader("Full-Year EDA & Operational Recommendations")
    st.markdown(
        "- **Delay Causes:** Late Aircraft (`39.84%`), Airline (`32.20%`), and Air System (`22.88%`) drive `94.92%` of delay minutes; Weather drives `54.35%` of cancellations.\n"
        "- **Diurnal Cascade:** Late rates rise from `6.9%` at `05:00` to `25.5%` at `20:00`.\n"
        "- **Ops Actions:** Protect afternoon turnaround buffers on Leg 3+ aircraft, use dual alert thresholds for Ops vs. passengers, and de-peak `17:00–20:00` banks at `LGA`, `SFO`, `ORD`, and `JFK`."
    )
    for fname, caption in [
        ("02_delay_causes_breakdown.png", "Delay Causes & Hourly Cascade"),
        ("03_airline_delays.png", "Airline Performance Comparison"),
        ("05_temporal_delay_patterns.png", "Monthly, Weekday & Hourly Patterns"),
        ("09_error_analysis_airline_hour.png", "Test Set Error Breakdown by Airline & Hour"),
    ]:
        fpath = FIG_DIR / fname
        if fpath.exists():
            st.image(str(fpath), caption=caption, width="stretch")
