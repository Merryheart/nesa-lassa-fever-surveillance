# nesa-lassa-fever-surveillance
Patient-level Lassa fever surveillance analysis for Nigeria, 2020–2024. Covers data cleaning, epidemiological analysis, predictive modelling, and Power BI dashboard. Built on a synthetic dataset grounded in real NCDC statistics.
# NESA Lassa Fever Surveillance Analysis
**Nigeria Epidemiological Surveillance Agency (NESA)** — Fictional Organisation

> *Protecting Nigeria. Predicting Tomorrow.*

---

## Background

Lassa fever remains one of Nigeria's most persistent public health threats, endemic across multiple states with case fatality rates far exceeding WHO's recommended threshold. Every year, Nigeria loses hundreds of lives — many of them preventable.

This project asks a specific question on behalf of decision-makers at NESA:

**Are patients dying because they arrive too late for treatment to work — or because treatment fails even when they arrive in time?**

The answer determines where limited intervention budget goes: community surveillance and early detection, or treatment capacity at facility level.

---

## Project Structure

```
nesa-lassa-fever-surveillance/
│
├── data/
│   ├── raw/                        # Raw dataset as generated
│   └── cleaned/                    # Cleaned dataset after processing
│
├── notebooks/
│   ├── 00_data_generation.py       # Synthetic data generation script
│   ├── 01_data_cleaning.ipynb      # Data cleaning pipeline
│   ├── 02_analysis.ipynb           # Epidemiological analysis (5 angles)
│   └── 03_ml_model.ipynb           # Predictive modelling
│
├── outputs/                        # Generated charts and exports
├── dashboard/                      # Power BI .pbix file
└── README.md
```

---

## Dataset

- **File:** `nesa_lassa_raw_2020_2024.csv`
- **Rows:** 100,400 patient records
- **Columns:** 51 variables
- **Period:** 2020 – 2024
- **Level:** Patient-level surveillance records

The dataset is synthetic but epidemiologically grounded — all statistical relationships (CFR by state, seasonal patterns, mortality risk factors, treatment outcomes) are anchored to published NCDC and WHO literature on Lassa fever in Nigeria.

> **Disclaimer:** NESA is a fictional organisation created for this portfolio project. This dataset is synthetic and does not represent real patient records. The project is in no way affiliated with the Nigeria Centre for Disease Control (NCDC) or the Federal Ministry of Health.

---

## Analytical Questions

| Question | Notebook |
|---|---|
| What patient and clinical factors drive Lassa fever mortality? | `02_analysis.ipynb` |
| Is the burden seasonal and does it differ by geopolitical zone? | `02_analysis.ipynb` |
| Are healthcare workers disproportionately affected? | `02_analysis.ipynb` |
| Does the diagnostic pathway (RDT vs PCR) affect reported CFR? | `02_analysis.ipynb` |
| Which states cluster together by epidemiological profile? | `02_analysis.ipynb` |
| Can we predict patient mortality from clinical features? | `03_ml_model.ipynb` |

---

## Tools & Stack

| Layer | Tool |
|---|---|
| Data generation | Python (NumPy, Pandas) |
| Data cleaning | Python (Pandas, dateutil, rapidfuzz) |
| Analysis & modelling | Python (Pandas, Matplotlib, Seaborn, Scikit-learn, SHAP) |
| Dashboard | Microsoft Power BI |
| Version control | Git / GitHub |

---

## Key Findings

*To be updated as analysis progresses.*

---

## Author

**Peter Merryheart Nmadinachim**
GitHub: [github.com/Merryheart](https://github.com/Merryheart)
