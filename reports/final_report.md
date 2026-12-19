# Flight Delay Analyzer — Final Project Report

**MITS SIP 2026 | Project 2 of 5 | Supervised Machine Learning (Team 5)**

---

## 1. Problem Definition & Dual-Horizon Design

Flight delays cost airlines and travelers billions annually through missed connections, crew scheduling disruptions, and gate congestion. Using 2015 US Department of Transportation (DOT) domestic flight records (`5,819,078` cleaned scheduled flights across `14` airlines and `322` airports), we build a strictly pre-departure prediction system answering two targets:

- **Target A (Regression):** *By how many minutes will the flight arrive late (or early)?* (`ARRIVAL_DELAY`)
- **Target B (Binary Classification):** *Will the flight arrive more than 15 minutes late?* (`IS_LATE_15 = ARRIVAL_DELAY > 15`)

### Addressing the System Design Gaps
1. **Prediction Time & Dual Perspectives:** Rather than mixing booking-time and gate-time signals, we define two strictly pre-departure horizons:
   - **Horizon A — User Perspective (Schedule-Ahead):** Available days or weeks ahead when a passenger plans a trip (`16` compact leak-free features: `AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, weekday, cyclical month, holiday window, departure/arrival minutes, duration, distance, daily/hourly published airport traffic, and 7-day lagged route prior).
   - **Horizon B — Industry Perspective (Day-of-Ops, `T - 120 min`):** Adds `5` pre-departure aircraft rotation signals (`AIRCRAFT_LEG_NUM_TODAY`, `SCHED_TURNAROUND_MIN`, `PREV_LEG_KNOWN`, `PREV_LEG_ARR_DELAY`, `PREV_LEG_OVERDUE`) gated strictly to prior legs whose actual landing occurred on or before `T - 120 min` (`21` features total).
2. **Zero Post-Departure Leakage:** Actual timestamps (`DEPARTURE_TIME`, `DEPARTURE_DELAY`, `TAXI_OUT`, `WHEELS_OFF`, `ELAPSED_TIME`, `AIR_TIME`, `WHEELS_ON`, `TAXI_IN`, `ARRIVAL_TIME`) and post-arrival delay causes are strictly excluded from model inputs (full 31-column audit in [docs/leakage_audit.md](../docs/leakage_audit.md)).
3. **Cancelled & Diverted Flights (Option A):** Cancelled (`89,884`, `1.54%`) and diverted (`15,187`, `0.26%`) flights have `NaN` for `ARRIVAL_DELAY` and are modeled separately via carrier/monthly cancellation rates in EDA and surfaced as context in the app, keeping Targets A and B well-defined across the `5,714,007` completed flights.
4. **Class Imbalance & Naive Trap:** Only `17.91%` of completed flights arrive >15 minutes late (`14.62%` in Val Month 11, `19.87%` in Test Month 12). Predicting "Always On-Time" achieves `80.13%` Test accuracy with `0.00` recall — proving why accuracy alone is misleading and why **PR-AUC**, **ROC-AUC**, **Brier Score**, and **F1/Recall across thresholds** are required alongside **MAE/RMSE/$R^2$** for Target A.

---

## 2. Data Engineering & Quality Fixes

- **Memory Compression (`01_data_loading_and_audit.ipynb`):** Raw CSV ingestion consumed `~1.53 GB` RAM. Assigning compact types (`int8`, `int16`, `float32`, `category`) reduced RAM usage to `~518–565 MB` and disk size to **`141.2 MB`** (`flights_clean.parquet`).
- **October 2015 Airport-ID Quirk:** Auditing against `airports.csv` revealed **`486,165` rows in Month 10** replaced 3-letter IATA codes with 5-digit US DOT numeric `AirportID` values (`306` unique origins, `307` destinations). Using the BTS `L_AIRPORT_ID` lookup (cross-validated 100% against non-October schedule signatures with `0` discrepancies), all **307** IDs were mapped back to IATA codes with **0 unmatched airports**.

---

## 3. Exploratory Data Analysis & Top Delay Causes (`02_eda_and_delay_causes.ipynb`)

Analyzing all `5,819,078` rows revealed five operational drivers:

1. **Late Aircraft & Airline Operations Dominate:** Among delayed flights (`ARRIVAL_DELAY >= 15`), **Late Aircraft (`39.84%`)**, **Airline (`32.20%`)**, and **Air System (`22.88%`)** account for **`94.92%`** of all delay minutes (`~59.5M` minutes). Direct **Weather** represents `4.95%` of delay minutes (averaging `47.91` min when present) but drives **`54.35%`** of all cancellations.
2. **Morning-to-Evening Cascade:** Flights departing `05:00–06:00` are late only **`6.90%–8.58%`** of the time (mean `-3.78` to `-2.61` min), rising steadily to **`25.10%–25.52%`** between `18:00–20:00` (mean `+9.78` to `+10.11` min) as late-aircraft delays compound across rotations.
3. **Carrier Spread:** **Spirit (`NK`: `28.79%` late, `+14.47` min mean)** and **Frontier (`F9`: `25.36%` late, `+12.50` min)** experience more than double the delay rate of **Hawaiian (`HA`: `10.53%`)**, **Alaska (`AS`: `12.34%`)**, and **Delta (`DL`: `13.00%`)**. **American Eagle (`MQ`)** combines `21.03%` late arrivals with the highest cancellation rate (**`5.10%`**).
4. **Airport & Route Bottlenecks (`>=10k` flights / `>=1k` route flights):** **LaGuardia (`LGA`)** ranks worst as both origin (`22.70%` late) and destination (`24.75%` late, `+9.67` min), alongside `ORD` (`22.40%` origin), `EWR`, `JFK`, and `SFO`. Four of the top seven delayed routes involve `LGA` (`RDU-LGA` `32.46%`, `LGA-CMH` `32.42%`, `RIC-LGA` `31.34%`, `LGA-RDU` `30.54%`).
5. **Bimodal Seasonality & Weekday Effect:** Delays peak in **June (`22.73%`)** and **February (`22.52%`)**, drop in **September–October (`12.45%` / `11.85%`)**, and rebound in **December (`19.87%`)**. **Thursday (`19.25%`)** and **Monday (`19.07%`)** are worst; **Saturday (`15.38%`)** is safest.

---

## 4. Split Strategy, Feature Pruning & Modeling (`03` & `04`)

### Chronological Split & Stratified Representativeness
- **Train (Months 1–10):** `4,781,923` rows → drew a **`1,200,008`-row** stratified sample (`MONTH × AIRLINE × IS_LATE_15`). Mean delay (`4.607` vs `4.561` min), median (`-5.0` vs `-5.0`), late rate (`18.039%` vs `18.039%`), and max airline/month share drift (`0.0002%`) verify exact representativeness.
- **Validation (Month 11):** `462,367` flights (`14.62%` late, 100% kept) used for early stopping and threshold tuning.
- **Test (Month 12):** `469,717` flights (`19.87%` late, 100% kept untouched) evaluated once.

### Feature Pruning Ablation (`40/45` → `16/21`) & Class-Weighting Check
- **Why pruning improved generalization:** Keeping raw integer `MONTH` (`1–10` in Train) caused LightGBM to split on `MONTH > 8`, forcing September–October's quiet `~12%` rate onto December's `19.9%` holiday peak and stopping early at `51–55` trees. Removing raw `MONTH` (retaining smooth `MONTH_SIN`/`MONTH_COS`) and redundant priors increased Test PR-AUC (`0.2494 → 0.2659` User; `0.3246 → 0.3416` Industry) and boosted F1-optimal accuracy by **`+14` points**.
- **Class weighting (`scale_pos_weight`):** Testing balanced weighting degraded both PR-AUC (`0.2205 → 0.1903` Val) and Brier calibration (`0.1226 → 0.1265`), confirming unweighted probability estimation + Validation threshold tuning is superior.
- **Huber Loss for Target A:** Switching from L2 to Huber (`alpha=15.0`) prevented extreme `+1971` min outliers from pulling predictions up, beating `Dummy_Median` on Test MAE (`21.21` / `20.71` vs `21.46`).

### Why Each Model Underperformed or Failed (Diagnostic Comparison)
- **`Dummy` Baselines:** Always predicting `-5m` / `On-Time` yields `80.13%` Test accuracy with **`0.00` recall** and **`-0.0621` $R^2$**, proving accuracy alone is an artifact of the `80.1%` majority class.
- **`Ridge` & `LogisticRegression`:** Linear models treat schedule features additively and cannot learn non-linear interaction effects (e.g., `18:00` departure *specifically* at `SFO`/`LGA`, or tight turnaround `<50m` *when* the prior leg is delayed), causing `Ridge` Test MAE (`22.158m`) to underperform `Dummy_Median` (`21.455m`).
- **`LightGBM L2` & `XGBoost L2` (Target A):** Minimizing squared error (`RMSE`) forces trees to pull predictions upward toward the right-skewed mean (`+4.61m`) to avoid large squared penalties on rare `+500 to +1971m` storm delays — hurting Val/Test **MAE** (`18.59m` Val / `23.73m` Test). Switching to **Huber loss (`alpha=15`)** fixed this outlier pull and beat `Dummy_Median` (`21.21m` User / `20.71m` Industry).
- **Full `40/45` Features vs `Compact 16/21`:** Raw integer `MONTH` (`1..10` in Train) caused LightGBM to split on `MONTH > 8`, projecting Sept–Oct's calm `~12%` rate onto December's `19.9%` peak and halting early at `51–55` trees. Removing raw `MONTH` (keeping `MONTH_SIN/COS`) and overlapping priors let trees train to `107–129` rounds and lifted F1-optimal accuracy by **`+14` points**.
- **`scale_pos_weight` (Balanced Weighting):** Stopped at `iter=1` and degraded both Val PR-AUC (`0.2205 → 0.1903`) and Brier calibration (`0.1226 → 0.1265`) because probability reweighting distorted log-loss early stopping without adding ranking signal.

### Results on Untouched Month 12 Test (`469,717` Flights)

| Target A Model | MAE (min) | RMSE (min) | $R^2$ | P90 Abs Error |
| :--- | :---: | :---: | :---: | :---: |
| `Dummy_Median` | `21.455` | `45.887` | `-0.0621` | `45.00` |
| `Ridge_HorizonA` | `22.158` | `45.065` | `-0.0244` | `42.75` |
| `User_Compact16_Huber` | `21.212` | `45.302` | `-0.0352` | `42.50` |
| **`Industry_Compact21_Huber`** | **`20.707`** | **`44.248`** | **`+0.0125`** | **`41.84`** |

| Target B Model | Thr | PR-AUC | ROC-AUC | Brier | Precision | Recall | F1 | Accuracy |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Dummy_MostFreq` | `0.500` | `0.1987` | `0.5000` | `0.1987` | `0.0000` | `0.0000` | `0.0000` | `0.8013` |
| `LogReg_HorizonA` | `0.131` | `0.2516` | `0.5928` | `0.1651` | `0.2555` | `0.3882` | `0.3082` | `0.6538` |
| `User_Compact16_F1` (`LGBM`) | `0.188` | `0.2659` | `0.6128` | `0.1567` | `0.2632` | **`0.5147`** | `0.3483` | `0.6174` |
| **`Industry_Compact21_F1`** (`LGBM`) | `0.197` | **`0.3416`** | **`0.6459`** | **`0.1507`** | `0.3007` | `0.4542` | **`0.3618`** | `0.6817` |
| `Industry_Compact21_HighConf` | `0.350` | `0.3416` | `0.6459` | `0.1507` | `0.4907` | `0.1084` | `0.1776` | `0.8005` |
| `Industry_Compact21_Thr0.50` | `0.500` | `0.3416` | `0.6459` | `0.1507` | **`0.7556`** | `0.0516` | `0.0965` | **`0.8083`** |

---

## 5. Explainability & Error Analysis (`05_explainability_and_error_analysis.ipynb`)

- **Threshold vs. Accuracy Tradeoff:** F1-optimal thresholds (`0.188` / `0.197`) achieve `61.8%–68.1%` accuracy while capturing `45%–51%` of delays; raising the cutoff to `0.350–0.500` reaches **`80.05%–80.83%` accuracy** with **`49.1%–75.6%` precision** (beating the `80.13%` majority baseline).
- **TreeSHAP Drivers:** **`DEP_MIN_OF_DAY` (`0.261`)**, `AIRLINE` (`0.144`), `DESTINATION_AIRPORT` (`0.119`), `ARR_MIN_OF_DAY` (`0.117`), `MONTH_COS` (`0.115`), `ORIGIN_AIRPORT` (`0.115`), and `ROUTE_PAST_LATE_RATE` (`0.108`) lead Horizon A, while **`SCHED_TURNAROUND_MIN` (`0.217`)** jumps to #2 in Horizon B.
- **Hardest Conditions:** Worst MAE occurs on **Frontier (`F9`: `28.73` min)**, **Virgin America (`VX`: `27.57` min)**, **JetBlue (`B6`: `26.54` min)**, and **United (`UA`: `26.14` min)**, and congested hubs **SFO (`28.85` min)**, **JFK (`27.13` min)**, **PBI (`26.38` min)**, and **LGA (`25.23` min)**. Extreme misses (`|error| >= 60` min, `6.8%` of Test) are dominated by unscheduled **Late Aircraft (`57.10` min avg)**, **Airline (`40.81` min)**, and **Weather (`8.81` min — >88× normal)**.

---

## 6. Actionable Recommendations, Limitations & Conclusions

### Operational Recommendations
1. **Protect Late-Day Turnaround Buffers:** Add `+10–15` min turnaround padding on Leg 3+ aircraft rotations and trigger tail swaps whenever `PREV_LEG_ARR_DELAY > 15` or `PREV_LEG_OVERDUE == 1` at `T - 120 min`.
2. **Deploy Dual-Threshold Alerting:** Use `0.188–0.197` internally for Ops watchlists (high recall) and `0.22–0.35` for passengers to avoid alert fatigue.
3. **De-Peak `SFO`, `JFK`, `LGA`, `EWR`, and `ORD` Evening Banks:** Shift discretionary frequencies out of `17:00–20:00` peaks (`23.7%–25.5%` late) toward `05:00–09:00` (`6.9%–13.6%` late).

### Limitations & Conclusion
- **Limitations:** No real-time FAA weather/ATC feeds; single-year 2015 dataset (e.g., `US` Airways merged into `AA` mid-year, creating regime shift by December); Horizon A cannot foresee day-of mechanical or storm disruptions.
- **Conclusion:** Strictly enforcing pre-departure boundaries confirms that schedule-ahead prediction provides calibrated risk separation (`PR-AUC 0.2659` vs `0.1987` baseline) matching leak-free literature (`~0.61–0.65` ROC-AUC), while adding pre-departure aircraft rotation in **Horizon B** boosts PR-AUC to **`0.3416`** (`+72%` relative lift) and achieves **`80.83%`** high-confidence accuracy.
