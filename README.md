# Flight Delay Analyzer (MITS SIP 2026 — Team 5)

Pre-departure US domestic flight delay prediction system built on the **2015 US DOT Flight Delays & Cancellations** dataset (`5.82M` flights, `14` airlines, `322` airports).

---

## Project Architecture

- **Dual Pre-Departure Horizons (Zero Leakage):**
  - **Horizon A — User Perspective (Schedule-Ahead):** Uses only airline, route, date, scheduled departure/arrival, distance, airport coordinates, published congestion banks, and 7-day lagged past priors.
  - **Horizon B — Industry Perspective (Day-of-Ops, `T - 120 min`):** Adds strictly pre-departure aircraft rotation features (`AIRCRAFT_LEG_NUM_TODAY`, `SCHED_TURNAROUND_MIN`, `PREV_LEG_KNOWN`, `PREV_LEG_ARR_DELAY`, `PREV_LEG_OVERDUE`).
- **Dual Targets (Completed Flights — Option A):**
  - **Target A:** Expected arrival delay in minutes (`LGBMRegressor`)
  - **Target B:** Probability of arriving `> 15` minutes late (`LGBMClassifier`) with selectable alert sensitivity (`0.131` High Recall / `0.220` Balanced / `0.350` High Confidence)

---

## Repository Structure

```text
├── app.py                              # Streamlit interactive demo (User & Industry modes)
├── Dockerfile                          # Production container (Streamlit on port 8501)
├── requirements.txt                    # Minimal inference & UI dependencies
├── docs/
│   └── leakage_audit.md                # Full 31-column leakage audit across both horizons
├── model/
│   ├── best_target_a_user.joblib       # Trained Target A (Horizon A) LightGBM model
│   ├── best_target_b_user.joblib       # Trained Target B (Horizon A) LightGBM model
│   ├── best_target_a_industry.joblib   # Trained Target A (Horizon B) LightGBM model
│   ├── best_target_b_industry.joblib   # Trained Target B (Horizon B) LightGBM model
│   ├── app_reference.json              # Lightweight 668 KB route/prior lookup for demo
│   └── metrics_summary.json            # Validation & Month 12 Test benchmarks
├── notebooks/
│   ├── 01_data_loading_and_audit.ipynb
│   ├── 02_eda_and_delay_causes.ipynb
│   ├── 03_split_and_feature_engineering.ipynb
│   ├── 04_modeling_and_evaluation.ipynb
│   └── 05_explainability_and_error_analysis.ipynb
└── reports/
    ├── final_report.md                 # Full 5-6 page project report
    └── figures/                        # EDA, calibration, SHAP, and error-analysis plots
```

---

## Reproducing the Pipeline

1. Place `flights.csv`, `airlines.csv`, and `airports.csv` (from Kaggle `usdot/flight-delays`) in `data/`.
2. Run notebooks in order:
   1. `notebooks/01_data_loading_and_audit.ipynb` — dtype compression, October 2015 DOT AirportID fix (`307` IDs → IATA), Parquet export.
   2. `notebooks/02_eda_and_delay_causes.ipynb` — full 5.82M-row EDA across carriers, airports, routes, seasonality, cancellations, and 5 delay causes.
   3. `notebooks/03_split_and_feature_engineering.ipynb` — chronological split (Months 1–10 Train / 11 Val / 12 Test), `1.2M` stratified sample fairness audit, and leak-free dual-horizon features.
   4. `notebooks/04_modeling_and_evaluation.ipynb` — baselines (`Dummy`, `Ridge`, `LogisticRegression`), matched tuning (`LightGBM`, `XGBoost`), threshold tuning, and one-shot Month 12 evaluation.
   5. `notebooks/05_explainability_and_error_analysis.ipynb` — threshold tradeoff, decile lift, TreeSHAP, error breakdown, and ops recommendations.

---

## Running the Streamlit Demo Locally

```bash
pip install -r requirements.txt
streamlit run app.py
```

---

## Docker Deployment (Server Port `8005` → App Port `8501`)

This project uses a standalone **`Dockerfile`** (no `docker-compose.yml`). Only `app.py`, `model/`, `data/processed/feature_spec.json`, and `reports/figures/` are copied into the image (raw CSVs and large `.parquet` files are excluded via `.dockerignore`).

### Build & Run Locally to Test
```bash
docker build -t team5-flight-delay .
docker run -d --name team5-flight-delay -p 127.0.0.1:8005:8501 --restart unless-stopped team5-flight-delay
```

### Deploy on the MITS SIP Server (`<your-domain>`)
1. SSH into the server (or copy the repo via `git clone` / `scp`):
   ```bash
   ssh <user>@<server-ip>
   ```
2. Inside the project directory on the server, build and run on `127.0.0.1:8005`:
   ```bash
   docker build -t team5-flight-delay .
   docker rm -f team5-flight-delay 2>/dev/null || true
   docker run -d --name team5-flight-delay -p 127.0.0.1:8005:8501 --restart unless-stopped team5-flight-delay
   ```
3. Verify the container is healthy:
   ```bash
   docker ps
   curl -I http://127.0.0.1:8005/_stcore/health
   ```
   Then open **https://<your-domain>**.
