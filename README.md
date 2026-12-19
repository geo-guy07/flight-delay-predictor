# Flight Delay Analyzer (MITS SIP 2026 - Team 5)

Pre-departure US domestic flight delay prediction system built on the **2015 US DOT Flight Delays & Cancellations** dataset (`5.82M` flights, `14` airlines, `322` airports).

---

## Project Architecture

- **Dual Pre-Departure Horizons (Zero Leakage):**
  - **Horizon A - User Perspective (Schedule-Ahead):** Uses only airline, route, date, scheduled departure/arrival, distance, airport coordinates, published congestion banks, and 7-day lagged past priors.
  - **Horizon B - Industry Perspective (Day-of-Ops, `T - 120 min`):** Adds strictly pre-departure aircraft rotation features (`AIRCRAFT_LEG_NUM_TODAY`, `SCHED_TURNAROUND_MIN`, `PREV_LEG_KNOWN`, `PREV_LEG_ARR_DELAY`, `PREV_LEG_OVERDUE`).
- **Dual Targets (Completed Flights — Option A):**
  - **Target A:** Expected arrival delay in minutes (`LGBMRegressor` with Huber loss, `alpha = 15.0`)
  - **Target B:** Probability of arriving `> 15` minutes late (`LGBMClassifier`) with selectable alert sensitivity (`0.188` High Recall / `0.220` Balanced / `0.350` High Confidence)

---

## Key Results (Untouched Month 12 Test · `469,717` Flights)

| Target A (Regression) | MAE (min) | RMSE (min) | $R^2$ |
| :--- | :---: | :---: | :---: |
| `Dummy_Median` | `21.455` | `45.887` | `-0.0621` |
| `User_Compact16_Huber` | `21.212` | `45.302` | `-0.0352` |
| **`Industry_Compact21_Huber`** | **`20.707`** | **`44.248`** | **`+0.0125`** |

| Target B (Late > 15 Min) | Threshold | PR-AUC | ROC-AUC | Recall | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `Dummy_MostFreq` | `0.500` | `0.1987` | `0.5000` | `0.0000` | `80.13%` |
| `User_Compact16_F1` | `0.188` | `0.2659` | `0.6128` | **`51.47%`** | `61.74%` |
| **`Industry_Compact21_F1`** | `0.197` | **`0.3416`** | **`0.6459`** | `45.42%` | `68.17%` |
| `Industry_Compact21_Thr0.50` | `0.500` | `0.3416` | `0.6459` | `5.16%` | **`80.83%`** *(Precision `75.56%`)* |

---

## Repository Structure

```text
├── app.py                              # Local Streamlit interactive demo (User & Industry modes)
├── server.py                           # Lightweight FastAPI server for Docker deployment
├── static/index.html                   # Single-page UI served by FastAPI
├── Dockerfile                          # Production container (FastAPI + LightGBM boosters on port 8000)
├── requirements.txt                    # Local Streamlit + notebook inference dependencies
├── requirements-docker.txt             # Minimal Docker dependencies (no Streamlit/PyArrow/scikit-learn)
├── docs/
│   └── leakage_audit.md                # Full 31-column leakage audit across both horizons
├── model/
│   ├── best_target_*_{user,industry}.joblib  # Trained LightGBM models (notebooks / local Streamlit)
│   ├── best_target_*_{user,industry}.txt     # Exported native LightGBM boosters (Docker inference)
│   ├── app_reference.json                    # Lightweight 668 KB route/prior lookup for demo
│   └── metrics_summary.json                  # Validation & Month 12 Test benchmarks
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

## Docker Deployment (Host Port `8005` → App Port `8000`)

This project uses a standalone **`Dockerfile`** (no `docker-compose.yml`). To keep the container lightweight, it serves `server.py` + `static/index.html` using native LightGBM `.txt` boosters (`requirements-docker.txt`).

### Build & Run Locally
```bash
docker build -t flight-delay-analyzer .
docker rm -f flight-delay-analyzer 2>/dev/null || true
docker run -d --name flight-delay-analyzer -p 127.0.0.1:8005:8000 --restart unless-stopped flight-delay-analyzer
```

Verify the container is healthy and open `http://127.0.0.1:8005` in your browser:
```bash
docker ps
curl -s http://127.0.0.1:8005/health
```

### Server / Reverse-Proxy Deployment (Ubuntu + Nginx)
On a remote Linux VM (behind an Nginx reverse proxy forwarding traffic to `127.0.0.1:8005`):
```bash
git pull origin main
docker build -t flight-delay-analyzer .
docker rm -f flight-delay-analyzer 2>/dev/null || true
docker run -d --name flight-delay-analyzer -p 127.0.0.1:8005:8000 --restart unless-stopped flight-delay-analyzer
curl -s http://127.0.0.1:8005/health
```
