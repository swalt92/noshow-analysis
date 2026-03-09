# 🏥 Medical Appointment No-Shows — Data Cleaning Project

A data cleaning and feature engineering pipeline built on the
[Kaggle Medical Appointment No-Shows dataset](https://www.kaggle.com/datasets/joniarroba/noshowappointments).

This project simulates a real-world analyst scenario: a Brazilian healthcare team
needs their messy appointment data cleaned and prepared for a no-show prediction model.

---

## 📁 Project Structure

```
noshow-analysis/
├── data/
│   ├── raw/                        # Original CSV — never modified
│   │   └── KaggleV2-May-2016.csv
│   └── cleaned/                    # Pipeline output
│       └── noshow_cleaned.csv
├── notebooks/
│   └── 01_eda.ipynb                # Exploratory data analysis
├── src/
│   └── clean.py                    # Modular cleaning pipeline
└── README.md
```

---

## 📊 Dataset Overview

| Property | Value |
|----------|-------|
| Source | Kaggle — Brazilian public health system |
| Raw rows | 110,527 |
| Raw columns | 14 |
| Cleaned rows | 71,959 |
| Final columns | 18 (4 engineered) |

---

## 🔍 Data Quality Issues Found

During EDA, the following issues were identified and documented before any cleaning began:

| # | Issue | Column | Decision |
|---|-------|--------|----------|
| 1 | Impossible age value (-1) | `Age` | Dropped 1 row — data entry error, imputation inappropriate |
| 2 | Column name typo | `Hipertension` | Renamed to `Hypertension` |
| 3 | Misleading double-negative column | `No-show` | Renamed to `Showed_Up`, values flipped |
| 4 | Date columns stored as strings | `ScheduledDay`, `AppointmentDay` | Parsed to `datetime` with `errors='coerce'` |
| 5 | Unexpected non-binary values | `Handcap` | Renamed to `Handicap`, flagged for source review |
| 6 | PatientId stored as float64 | `PatientId` | Cast float → int → string (IDs should never be numeric) |
| 7 | AppointmentDay precedes ScheduledDay | `WaitDays` | Dropped 38,567 rows — scheduling after appointment is impossible |

> ⚠️ **Note on issue #7:** 38,567 rows (~35% of dataset) were removed due to impossible scheduling dates. This volume suggests a systematic data entry issue in the source system and has been flagged for review with the data engineering team.

---

## ⚙️ Feature Engineering

Four new columns were derived from existing data:

| New Column | Source | Rationale |
|------------|--------|-----------|
| `WaitDays` | `AppointmentDay - ScheduledDay` | Days between booking and appointment — longer wait may predict no-show |
| `ScheduledMonth` | `ScheduledDay.dt.month` | Captures seasonality in scheduling behaviour |
| `AppointmentMonth` | `AppointmentDay.dt.month` | Captures seasonality in attendance behaviour |
| `AppointmentDayOfWeek` | `AppointmentDay.dt.day_name()` | Day of week may predict attendance (e.g. Mondays vs Fridays) |

---

## 🛠️ Pipeline

The cleaning pipeline in `src/clean.py` is fully modular — each issue has its own documented function:

```
load_data()         → Load raw CSV
rename_columns()    → Fix typos and misleading names
fix_patient_id()    → Cast IDs from float64 to string
fix_age()           → Remove biologically impossible ages
fix_dates()         → Parse dates, engineer WaitDays, drop impossible rows
fix_no_show()       → Binarize Showed_Up column
clean_pipeline()    → Orchestrates all of the above
```

Each function includes:
- A docstring explaining **what** it does and **why**
- A print statement providing an **audit trail** when the pipeline runs

---

## ▶️ Running the Pipeline

**1. Clone the repo and set up your environment:**

```bash
python -m venv .venv
.venv\Scripts\Activate.ps1       # Windows
source .venv/bin/activate         # Mac/Linux
pip install pandas numpy
```

**2. Download the dataset** from [Kaggle](https://www.kaggle.com/datasets/joniarroba/noshowappointments) and place it in `data/raw/`.

**3. Run the pipeline:**

```bash
cd noshow-analysis
python src/clean.py
```

**Expected output:**
```
Loaded 110527 rows and 14 columns.
PatientId dtype: str, AppointmentID dtype: str
Removed 1 rows with invalid age values.
ScheduledDay NaT values after parsing: 0
AppointmentDay NaT values after parsing: 0
Removed 38567 rows where appointment preceded scheduling.
Showed_Up value counts after mapping:
Showed_Up
1    51437
0    20522
✅ Pipeline complete. Final shape: (71959, 18)
Cleaned data saved to 'data/cleaned/noshow_cleaned.csv'
```

---

## 🔮 Next Steps

- [ ] EDA notebook — visualise no-show rates by `WaitDays`, `AppointmentDayOfWeek`, `Neighbourhood`
- [ ] Investigate the 35% impossible scheduling dates with the source data team
- [ ] Clarify `Handicap` severity scale (values 0–4) with domain experts
- [ ] Build a no-show prediction model (logistic regression / random forest baseline)

---

## 🧰 Tech Stack

- Python 3.x
- pandas
- numpy