# Leakage Audit & Prediction Horizon Specification

**Project:** Flight Delay Analyzer (MITS SIP 2026)  
**Dataset:** 2015 US DOT Flight Delays & Cancellations (`flights.csv`, `airlines.csv`, `airports.csv`)

---

## 1. Dual Prediction Horizons

Because the system serves both **passengers (User Perspective)** and **airline operations teams (Industry Perspective)**, we define two strictly pre-departure prediction points and audit every column against both.

| Horizon                                                         | When Prediction Is Made                                     | Who Uses It                       | Additional Signals Allowed                                                                                                                                                                                                                                                                           |
| :-------------------------------------------------------------- | :---------------------------------------------------------- | :-------------------------------- | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Horizon A - User Perspective (Schedule-Ahead)**               | Days or weeks before departure (at booking / trip planning) | Passengers & travel planners      | Published schedule (`AIRLINE`, `ORIGIN_AIRPORT`, `DESTINATION_AIRPORT`, `MONTH`, `DAY`, `DAY_OF_WEEK`, `SCHEDULED_DEPARTURE`, `SCHEDULED_ARRIVAL`, `SCHEDULED_TIME`, `DISTANCE`), static airport metadata, and **strictly past** historical delay/traffic statistics.                                |
| **Horizon B - Industry Perspective (Day-of-Ops Pre-Departure)** | 2–3 hours before scheduled departure (prior to pushback)    | Airline dispatch, crew & gate ops | Everything in Horizon A **plus** day-of operational schedule context: `TAIL_NUMBER`, `FLIGHT_NUMBER`, same-day scheduled traffic load, and **already-completed** prior-leg delay of the same aircraft (`TAIL_NUMBER`) whose `ARRIVAL_TIME` occurred strictly before this flight's prediction cutoff. |

> **Zero-Leakage Rule:** Neither horizon may ever use any column generated at or after the flight's actual pushback/departure (`DEPARTURE_TIME`, `DEPARTURE_DELAY`, `TAXI_OUT`, etc.) or any target/post-arrival outcome (`ARRIVAL_DELAY`, delay-cause breakdown, `CANCELLED`, `DIVERTED`).

---

## 2. Full 31-Column Leakage Audit (`flights.csv`)

|  #  | Column                | Category                   | Known at Horizon A (User)? | Known at Horizon B (Industry, Pre-Departure)? | Decision & Rationale                                                                                                                                                   |
| :-: | :-------------------- | :------------------------- | :------------------------: | :-------------------------------------------: | :--------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
|  1  | `YEAR`                | Schedule / Date            |            Yes             |                      Yes                      | Constant `2015`; drop as feature (used only to construct `FLIGHT_DATE`).                                                                                               |
|  2  | `MONTH`               | Schedule / Date            |            Yes             |                      Yes                      | **Keep** - captures seasonal demand and weather patterns.                                                                                                              |
|  3  | `DAY`                 | Schedule / Date            |            Yes             |                      Yes                      | **Keep** - used to build `FLIGHT_DATE`, holiday proximity, and chronological split.                                                                                    |
|  4  | `DAY_OF_WEEK`         | Schedule / Date            |            Yes             |                      Yes                      | **Keep** - captures weekday business vs. weekend leisure traffic.                                                                                                      |
|  5  | `AIRLINE`             | Schedule / Carrier         |            Yes             |                      Yes                      | **Keep** - carrier-level operational performance and turnaround structure.                                                                                             |
|  6  | `FLIGHT_NUMBER`       | Schedule / Identifier      |        Conditional         |                      Yes                      | **Drop in Horizon A** (unstable/non-generalizable for passenger UI); optional identifier in Horizon B.                                                                 |
|  7  | `TAIL_NUMBER`         | Ops / Aircraft             |           **No**           |                    **Yes**                    | **Drop in Horizon A** (aircraft swaps happen until day-of); **Keep in Horizon B** only to link _completed_ earlier legs of the same aircraft before prediction cutoff. |
|  8  | `ORIGIN_AIRPORT`      | Schedule / Location        |            Yes             |                      Yes                      | **Keep** (after normalizing Oct 2015 DOT numeric IDs to 3-letter IATA codes).                                                                                          |
|  9  | `DESTINATION_AIRPORT` | Schedule / Location        |            Yes             |                      Yes                      | **Keep** (after normalizing Oct 2015 DOT numeric IDs to 3-letter IATA codes).                                                                                          |
| 10  | `SCHEDULED_DEPARTURE` | Schedule / Time            |            Yes             |                      Yes                      | **Keep** - converted to minutes since midnight, departure hour, time-of-day band, and cyclical sin/cos.                                                                |
| 11  | `DEPARTURE_TIME`      | Actual / Post-departure    |           **No**           |                    **No**                     | **EXCLUDE (Leakage)** - only observed after aircraft pushes back from the gate.                                                                                        |
| 12  | `DEPARTURE_DELAY`     | Actual / Post-departure    |           **No**           |                    **No**                     | **EXCLUDE (Severe Leakage)** - `ARRIVAL_DELAY` is largely `DEPARTURE_DELAY` plus air/taxi variance; unavailable before departure.                                      |
| 13  | `TAXI_OUT`            | Actual / Post-departure    |           **No**           |                    **No**                     | **EXCLUDE (Leakage)** - taxi-out duration only known after wheels-off.                                                                                                 |
| 14  | `WHEELS_OFF`          | Actual / Post-departure    |           **No**           |                    **No**                     | **EXCLUDE (Leakage)** - takeoff timestamp only known after departure.                                                                                                  |
| 15  | `SCHEDULED_TIME`      | Schedule / Duration        |            Yes             |                      Yes                      | **Keep** - scheduled block time in minutes (captures airline schedule padding).                                                                                        |
| 16  | `ELAPSED_TIME`        | Actual / Post-arrival      |           **No**           |                    **No**                     | **EXCLUDE (Leakage)** - actual gate-to-gate duration only known after arrival.                                                                                         |
| 17  | `AIR_TIME`            | Actual / Post-arrival      |           **No**           |                    **No**                     | **EXCLUDE (Leakage)** - airborne duration only known after landing.                                                                                                    |
| 18  | `DISTANCE`            | Schedule / Route           |            Yes             |                      Yes                      | **Keep** - great-circle route distance in miles; fixed per airport pair.                                                                                               |
| 19  | `WHEELS_ON`           | Actual / Post-arrival      |           **No**           |                    **No**                     | **EXCLUDE (Leakage)** - landing timestamp only known after arrival.                                                                                                    |
| 20  | `TAXI_IN`             | Actual / Post-arrival      |           **No**           |                    **No**                     | **EXCLUDE (Leakage)** - taxi-in duration only known at arrival gate.                                                                                                   |
| 21  | `SCHEDULED_ARRIVAL`   | Schedule / Time            |            Yes             |                      Yes                      | **Keep** - scheduled arrival time (useful for arrival congestion bank & overnight/red-eye indicator).                                                                  |
| 22  | `ARRIVAL_TIME`        | Actual / Post-arrival      |           **No**           |                    **No**                     | **EXCLUDE (Leakage)** - actual gate arrival timestamp.                                                                                                                 |
| 23  | `ARRIVAL_DELAY`       | **Target A**               |      **No (Target)**       |                **No (Target)**                | **Target Variable** - Regression target (`ARRIVAL_DELAY` in min) and Binary Target B (`ARRIVAL_DELAY > 15`).                                                           |
| 24  | `DIVERTED`            | Outcome / Post-departure   |           **No**           |                    **No**                     | **EXCLUDE from features** - flight outcome; filtered out during Option A modeling (analyzed separately in EDA).                                                        |
| 25  | `CANCELLED`           | Outcome / Post-departure   |           **No**           |                    **No**                     | **EXCLUDE from features** - flight outcome; filtered out during Option A modeling (analyzed separately in EDA).                                                        |
| 26  | `CANCELLATION_REASON` | Outcome / Post-departure   |           **No**           |                    **No**                     | **EXCLUDE from features** - EDA-only column explaining why flights cancelled (`A` Carrier, `B` Weather, `C` NAS, `D` Security).                                        |
| 27  | `AIR_SYSTEM_DELAY`    | Delay Cause / Post-arrival |           **No**           |                    **No**                     | **EXCLUDE from features** - EDA-only breakdown of delay attribution (only populated when `ARRIVAL_DELAY >= 15`).                                                       |
| 28  | `SECURITY_DELAY`      | Delay Cause / Post-arrival |           **No**           |                    **No**                     | **EXCLUDE from features** - EDA-only breakdown of delay attribution.                                                                                                   |
| 29  | `AIRLINE_DELAY`       | Delay Cause / Post-arrival |           **No**           |                    **No**                     | **EXCLUDE from features** - EDA-only breakdown of delay attribution.                                                                                                   |
| 30  | `LATE_AIRCRAFT_DELAY` | Delay Cause / Post-arrival |           **No**           |                    **No**                     | **EXCLUDE from features** - EDA-only breakdown of delay attribution.                                                                                                   |
| 31  | `WEATHER_DELAY`       | Delay Cause / Post-arrival |           **No**           |                    **No**                     | **EXCLUDE from features** - EDA-only breakdown of delay attribution.                                                                                                   |

---

## 3. Auxiliary Tables (`airlines.csv` & `airports.csv`)

| Table          | Columns                                                                     | Known Pre-Departure? | Use                                                                                         |
| :------------- | :-------------------------------------------------------------------------- | :------------------: | :------------------------------------------------------------------------------------------ |
| `airlines.csv` | `IATA_CODE`, `AIRLINE`                                                      |         Yes          | Static lookup for readable carrier names in EDA, error analysis, and demo UI.               |
| `airports.csv` | `IATA_CODE`, `AIRPORT`, `CITY`, `STATE`, `COUNTRY`, `LATITUDE`, `LONGITUDE` |         Yes          | Static lookup for origin/destination coordinates, state/region, and readable airport names. |

---

## 4. Cancelled & Diverted Flights Decision (Option A)

- **Decision:** Exclude cancelled (`CANCELLED == 1`) and diverted (`DIVERTED == 1`) flights from the **Target A (regression)** and **Target B (classification)** training/evaluation sets, because they have `NaN` for `ARRIVAL_DELAY` and represent a distinct operational failure mode rather than a continuous arrival delay.
- **Justification & Mitigation:**
  1. Target A asks _"By how many minutes will the flight arrive late (or early)?"_ and Target B asks _"Will the flight arrive more than 15 minutes late?"_ - both presuppose an arrival delay measurement.
  2. Imputing an arbitrary delay (e.g., `+999` min) to cancelled flights would distort regression loss (MAE/RMSE) and confound delay minutes with cancellation probability.
  3. Instead, we **quantify and analyze cancellations/diversions separately in EDA** (by airline, airport, month, and `CANCELLATION_REASON`) and document this scope boundary clearly in both the UI and the Limitations section of the report.
