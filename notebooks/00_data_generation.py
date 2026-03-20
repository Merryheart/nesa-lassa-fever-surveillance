# =============================================================================
# NESA LASSA FEVER PATIENT SURVEILLANCE — DATA GENERATION SCRIPT
# Nigeria Epidemiological Surveillance Agency (NESA) — Fictional Organisation
# Dataset: nesa_lassa_raw_2020_2024.csv
# Author: Portfolio Project
# Description:
#   Generates a synthetic but epidemiologically grounded patient-level dataset
#   of Lassa fever cases in Nigeria, 2020–2024. All statistical relationships
#   are anchored to published NCDC/WHO literature. Realistic dirty data elements
#   are deliberately injected to simulate a real surveillance pipeline.
# =============================================================================

import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import random
import warnings
warnings.filterwarnings("ignore")

np.random.seed(42)
random.seed(42)

# =============================================================================
# SECTION 1: CONFIGURATION — Real-world anchors from literature
# =============================================================================

# --- Nigerian states grouped by geopolitical zone ---
STATES_BY_ZONE = {
    "North Central": ["Benue", "Kogi", "Kwara", "Nasarawa", "Niger", "Plateau", "FCT"],
    "North East":    ["Adamawa", "Bauchi", "Borno", "Gombe", "Taraba", "Yobe"],
    "North West":    ["Jigawa", "Kaduna", "Kano", "Katsina", "Kebbi", "Sokoto", "Zamfara"],
    "South East":    ["Abia", "Anambra", "Ebonyi", "Enugu", "Imo"],
    "South South":   ["Akwa Ibom", "Bayelsa", "Cross River", "Delta", "Edo", "Rivers"],
    "South West":    ["Ekiti", "Lagos", "Ogun", "Ondo", "Osun", "Oyo"],
}

# Reverse lookup: state -> zone
STATE_TO_ZONE = {s: z for z, states in STATES_BY_ZONE.items() for s in states}

# --- Case burden weights by state (anchored to NCDC reports) ---
# High burden: Edo, Ondo, Bauchi, Taraba, Ebonyi, Imo, Kogi, Plateau
# Low burden: Lagos, Kano, Rivers etc. (spillover only)
STATE_CASE_WEIGHTS = {
    "Edo": 0.18, "Ondo": 0.15, "Bauchi": 0.10, "Ebonyi": 0.08,
    "Taraba": 0.07, "Imo": 0.06, "Kogi": 0.05, "Plateau": 0.04,
    "Adamawa": 0.03, "Gombe": 0.03, "Nasarawa": 0.03, "Benue": 0.02,
    "Anambra": 0.02, "Enugu": 0.02, "Delta": 0.02, "Abia": 0.01,
    "Cross River": 0.01, "Ekiti": 0.01, "Niger": 0.01, "Kaduna": 0.01,
    # Remaining states share the residual weight (~0.04 total)
    "Lagos": 0.005, "Rivers": 0.005, "Oyo": 0.004, "Kano": 0.003,
    "Ogun": 0.003, "Osun": 0.003, "Kwara": 0.003, "Borno": 0.002,
    "Kebbi": 0.002, "Sokoto": 0.002, "Zamfara": 0.002, "Yobe": 0.002,
    "Katsina": 0.002, "Jigawa": 0.002, "Akwa Ibom": 0.002, "Bayelsa": 0.002,
    "FCT": 0.003,
}

# Normalise weights to sum to 1
total_w = sum(STATE_CASE_WEIGHTS.values())
STATE_CASE_WEIGHTS = {k: v / total_w for k, v in STATE_CASE_WEIGHTS.items()}

ALL_STATES = list(STATE_CASE_WEIGHTS.keys())
STATE_WEIGHTS_LIST = [STATE_CASE_WEIGHTS[s] for s in ALL_STATES]

# --- State-level CFR anchors (from literature) ---
# Ebonyi ~41%, Taraba ~37%, Ondo ~17%, Bauchi ~21%, Edo ~11%
STATE_BASE_CFR = {
    "Ebonyi": 0.41, "Taraba": 0.37, "Bauchi": 0.21, "Ondo": 0.17,
    "Gombe": 0.16, "Adamawa": 0.15, "Imo": 0.14, "Edo": 0.11,
    "Kogi": 0.13, "Plateau": 0.12, "Benue": 0.12, "Nasarawa": 0.11,
    "Anambra": 0.10, "Enugu": 0.10, "Delta": 0.10, "Abia": 0.09,
}
DEFAULT_CFR = 0.10  # For states not listed

# --- LGAs per state (sample, not exhaustive) ---
LGAS_BY_STATE = {
    "Edo":      ["Oredo", "Egor", "Ikpoba-Okha", "Etsako West", "Etsako East", "Owan West", "Uhunmwonde"],
    "Ondo":     ["Owo", "Akoko North-East", "Akoko South-West", "Ose", "Ile-Oluji/Okeigbo", "Idanre"],
    "Bauchi":   ["Bauchi", "Tafawa Balewa", "Dass", "Ganjuwa", "Ningi", "Toro"],
    "Ebonyi":   ["Abakaliki", "Onicha", "Ohaukwu", "Ezza South", "Ishielu", "Ikwo"],
    "Taraba":   ["Takum", "Sardauna", "Zing", "Gashaka", "Karim-Lamido", "Lau"],
    "Imo":      ["Owerri Municipal", "Orlu", "Okigwe", "Ohaji/Egbema", "Oguta", "Nkwerre"],
    "Kogi":     ["Okene", "Lokoja", "Okehi", "Adavi", "Ijumu", "Kabba/Bunu"],
    "Plateau":  ["Jos North", "Jos South", "Barkin Ladi", "Riyom", "Shendam", "Pankshin"],
    "Adamawa":  ["Yola North", "Yola South", "Numan", "Ganye", "Girei", "Maiha"],
    "Gombe":    ["Gombe", "Balanga", "Funakaye", "Kaltungo", "Shongom", "Akko"],
    "Nasarawa": ["Lafia", "Akwanga", "Nassarawa", "Karu", "Obi", "Toto"],
    "Benue":    ["Makurdi", "Gboko", "Otukpo", "Vandeikya", "Ado", "Ogbadibo"],
    "Anambra":  ["Onitsha North", "Awka South", "Nnewi North", "Orumba North", "Ihiala", "Ekwusigo"],
    "Enugu":    ["Enugu North", "Igbo-Eze North", "Oji River", "Nkanu East", "Udi", "Awgu"],
    "Delta":    ["Oshimili South", "Ethiope East", "Isoko North", "Ughelli North", "Ndokwa East", "Bomadi"],
    "Abia":     ["Umuahia North", "Aba North", "Osisioma", "Ikwuano", "Ohafia", "Arochukwu"],
    "Lagos":    ["Lagos Mainland", "Kosofe", "Oshodi-Isolo", "Alimosho", "Ikorodu", "Surulere"],
    "Rivers":   ["Port Harcourt", "Obio-Akpor", "Eleme", "Ikwerre", "Etche", "Oyigbo"],
    "FCT":      ["Abuja Municipal", "Bwari", "Gwagwalada", "Kuje", "Kwali", "Abaji"],
}
DEFAULT_LGAS = ["LGA Central", "LGA North", "LGA South", "LGA East", "LGA West"]

# --- Occupations with exposure risk weighting ---
OCCUPATIONS = [
    ("Farmer", 0.25),
    ("Healthcare worker", 0.12),
    ("Trader", 0.12),
    ("Student", 0.10),
    ("Civil servant", 0.08),
    ("Housewife", 0.10),
    ("Artisan", 0.07),
    ("Teacher", 0.05),
    ("Unemployed", 0.06),
    ("Driver", 0.03),
    ("Clergy", 0.02),
]
OCC_NAMES   = [o[0] for o in OCCUPATIONS]
OCC_WEIGHTS = [o[1] for o in OCCUPATIONS]

# --- Facility types ---
FACILITY_TYPES = ["Primary Health Centre", "General Hospital", "Federal Medical Centre",
                  "Teaching Hospital", "Private Hospital", "Mission Hospital"]

FACILITY_CFR_MULTIPLIER = {
    "Primary Health Centre": 1.6,
    "General Hospital": 1.1,
    "Federal Medical Centre": 0.85,
    "Teaching Hospital": 0.75,
    "Private Hospital": 1.0,
    "Mission Hospital": 0.95,
}

# --- Epi week seasonality weights (weeks 1-52) ---
# Lassa peaks in dry season: weeks 1-13, trough in rainy season: weeks 20-40
def epi_week_weight(week):
    if 1 <= week <= 6:   return 3.5   # Peak dry season
    if 7 <= week <= 13:  return 2.5   # Late dry season
    if 14 <= week <= 19: return 1.2   # Transition
    if 20 <= week <= 35: return 0.4   # Rainy season trough
    if 36 <= week <= 43: return 0.8   # Transition back
    return 2.0                         # Weeks 44-52: early dry season build-up

EPI_WEEK_WEIGHTS = [epi_week_weight(w) for w in range(1, 53)]
EPI_WEEK_WEIGHTS_NORM = np.array(EPI_WEEK_WEIGHTS) / sum(EPI_WEEK_WEIGHTS)

# --- Annual case volume (anchored to NCDC trend: rising 2020-2021, stabilising) ---
ANNUAL_CASES = {2020: 18500, 2021: 22000, 2022: 21000, 2023: 20500, 2024: 18000}
TOTAL_CASES  = sum(ANNUAL_CASES.values())  # ~100,000

print(f"Target total patients: {TOTAL_CASES:,}")

# =============================================================================
# SECTION 2: HELPER FUNCTIONS
# =============================================================================

def pick_lga(state):
    lgas = LGAS_BY_STATE.get(state, DEFAULT_LGAS)
    return random.choice(lgas)

def pick_facility(state):
    """Higher-burden states have better facility access."""
    high_burden = ["Edo", "Ondo", "Bauchi", "Ebonyi", "Taraba", "Imo"]
    if state in high_burden:
        weights = [0.10, 0.25, 0.25, 0.25, 0.10, 0.05]
    else:
        weights = [0.35, 0.30, 0.15, 0.08, 0.08, 0.04]
    return np.random.choice(FACILITY_TYPES, p=weights)

def epi_week_to_date(year, epi_week):
    """Convert epi week + year to approximate date (Monday of that week)."""
    jan1 = datetime(year, 1, 1)
    day_of_year = (epi_week - 1) * 7
    return jan1 + timedelta(days=day_of_year)

def compute_death_probability(row_dict):
    """
    Core function: compute death probability from patient features.
    All adjustments anchored to published Lassa fever literature.
    Returns a float between 0 and 1.
    """
    state    = row_dict["state"]
    base_cfr = STATE_BASE_CFR.get(state, DEFAULT_CFR)
    log_odds = np.log(base_cfr / (1 - base_cfr))  # Start from state baseline

    # --- Delay to admission (days) ---
    delay = row_dict["days_to_admission"]
    if delay >= 7:   log_odds += 0.9
    elif delay >= 4: log_odds += 0.5
    elif delay <= 1: log_odds -= 0.4

    # --- Bleeding manifestation ---
    if row_dict["bleeding_manifestation"] == 1:
        log_odds += 1.2

    # --- Ribavirin ---
    if row_dict["ribavirin_given"] == 0:
        log_odds += 0.8
    elif row_dict["ribavirin_delay_days"] is not None:
        if row_dict["ribavirin_delay_days"] > 6:
            log_odds += 0.5
        elif row_dict["ribavirin_delay_days"] <= 2:
            log_odds -= 0.5

    # --- Age ---
    age = row_dict["age"]
    if age >= 60:    log_odds += 0.9
    elif age >= 45:  log_odds += 0.5
    elif age <= 15:  log_odds += 0.3
    elif age <= 30:  log_odds -= 0.2

    # --- Healthcare worker: faster admission, better care ---
    if row_dict["healthcare_worker"] == 1:
        log_odds -= 0.3

    # --- Facility type ---
    fac = row_dict["facility_type"]
    log_odds += np.log(FACILITY_CFR_MULTIPLIER.get(fac, 1.0))

    # --- Pregnancy (female patients only) ---
    if row_dict.get("pregnancy_status") == "Pregnant":
        log_odds += 0.8

    # --- PCR Ct value: low Ct = high viral load = worse ---
    ct = row_dict.get("pcr_ct_value")
    if ct is not None and not np.isnan(ct):
        if ct < 20:   log_odds += 0.7
        elif ct < 28: log_odds += 0.2
        elif ct > 34: log_odds -= 0.4

    # --- NEWS2 score (clinical severity) ---
    news2 = row_dict.get("news2_score")
    if news2 is not None:
        if news2 >= 7:   log_odds += 1.0
        elif news2 >= 5: log_odds += 0.5
        elif news2 <= 2: log_odds -= 0.4

    # --- Dialysis required ---
    if row_dict.get("dialysis_required") == 1:
        log_odds += 0.8

    # Convert log-odds back to probability
    # Apply calibration scalar to pull overall CFR toward ~19%
    prob = 1 / (1 + np.exp(-log_odds))
    prob = prob * 0.42   # Calibration factor derived empirically
    return float(np.clip(prob, 0.01, 0.97))


# =============================================================================
# SECTION 3: GENERATE PATIENT RECORDS
# =============================================================================

print("\nGenerating patient records...")
records = []

for year, n_cases in ANNUAL_CASES.items():
    print(f"  Generating {n_cases:,} records for {year}...")

    # Sample epi weeks for this year's cases
    epi_weeks = np.random.choice(range(1, 53), size=n_cases, p=EPI_WEEK_WEIGHTS_NORM)

    # Sample states
    states = np.random.choice(ALL_STATES, size=n_cases, p=STATE_WEIGHTS_LIST)

    for i in range(n_cases):
        state    = states[i]
        epi_week = int(epi_weeks[i])
        zone     = STATE_TO_ZONE[state]
        lga      = pick_lga(state)
        facility = pick_facility(state)

        # --- Demographics ---
        age = int(np.clip(np.random.lognormal(3.35, 0.45), 1, 85))
        sex = "Male" if np.random.random() < 0.52 else "Female"

        age_group = (
            "0-4" if age < 5 else
            "5-14" if age < 15 else
            "15-29" if age < 30 else
            "30-44" if age < 45 else
            "45-59" if age < 60 else "60+"
        )

        occupation = np.random.choice(OCC_NAMES, p=OCC_WEIGHTS)
        hcw = 1 if occupation == "Healthcare worker" else 0

        # --- Pregnancy status ---
        if sex == "Female" and 15 <= age <= 45:
            preg_status = np.random.choice(
                ["Pregnant", "Not pregnant", "Unknown"],
                p=[0.08, 0.80, 0.12]
            )
        else:
            preg_status = "N/A"

        # --- Exposure history ---
        rodent_contact    = int(np.random.random() < 0.65)
        rodent_household  = int(np.random.random() < 0.72)
        contact_lf_case   = int(np.random.random() < 0.18)
        burial_attendance = int(np.random.random() < 0.06)
        contact_traced    = int(contact_lf_case == 1 and np.random.random() < 0.55)

        # --- Dates ---
        onset_date     = epi_week_to_date(year, epi_week) + timedelta(days=random.randint(0, 6))
        days_to_pres   = max(1, int(np.random.lognormal(1.5, 0.7)))   # Days from onset to first presentation
        days_to_admit  = days_to_pres + max(0, int(np.random.lognormal(0.8, 0.9)))  # Days from onset to admission
        admission_date = onset_date + timedelta(days=days_to_admit)

        # --- Clinical presentation ---
        fever           = 1  # Near universal in Lassa
        sore_throat     = int(np.random.random() < 0.55)
        vomiting        = int(np.random.random() < 0.60)
        diarrhoea       = int(np.random.random() < 0.42)
        chest_pain      = int(np.random.random() < 0.38)
        hearing_loss    = int(np.random.random() < 0.25)

        # Bleeding more common in severe/older patients
        bleed_prob      = 0.12 + (0.10 if age >= 45 else 0) + (0.05 if hcw == 0 else 0)
        bleeding        = int(np.random.random() < bleed_prob)

        # NEWS2: higher in older, bleeding, delayed patients
        news2_base      = 3
        if age >= 45:       news2_base += 1
        if bleeding:        news2_base += 2
        if days_to_admit > 6: news2_base += 1
        news2_score     = int(np.clip(np.random.normal(news2_base, 1.5), 0, 14))

        # --- Lab results ---
        specimen_collected = int(np.random.random() < 0.88)
        rdt_result         = None
        pcr_result         = None
        pcr_ct_value       = np.nan
        case_classification = "Suspected"
        sormas_id          = f"NGA-{year}-{str(i+1).zfill(6)}"

        if specimen_collected:
            rdt_pos  = np.random.random() < 0.55
            rdt_result = "Positive" if rdt_pos else "Negative"
            if rdt_pos or np.random.random() < 0.30:  # PCR done for positives + some negatives
                pcr_pos = np.random.random() < 0.70 if rdt_pos else np.random.random() < 0.08
                pcr_result = "Positive" if pcr_pos else "Negative"
                if pcr_pos:
                    pcr_ct_value = round(np.random.normal(27, 5), 1)
                    pcr_ct_value = float(np.clip(pcr_ct_value, 12, 38))
                    case_classification = "Confirmed"
                else:
                    case_classification = "Probable" if rdt_pos else "Suspected"

        # --- Treatment ---
        # Ribavirin more likely at better facilities
        riba_prob = {"Teaching Hospital": 0.88, "Federal Medical Centre": 0.85,
                     "General Hospital": 0.70, "Mission Hospital": 0.68,
                     "Private Hospital": 0.55, "Primary Health Centre": 0.30}
        ribavirin_given = int(np.random.random() < riba_prob.get(facility, 0.60))

        ribavirin_delay = None
        if ribavirin_given:
            ribavirin_delay = max(0, int(np.random.lognormal(1.2, 0.8)))

        dialysis = int(np.random.random() < (0.12 if age >= 45 else 0.05))

        # --- Referral path ---
        first_facility_types = ["Primary Health Centre", "General Hospital", "Private Clinic",
                                 "Traditional Healer", "Chemist/Pharmacy"]
        first_facility_weights = [0.35, 0.28, 0.20, 0.10, 0.07]
        first_facility = np.random.choice(first_facility_types, p=first_facility_weights)

        # --- Assemble row dict for death probability ---
        row_dict = {
            "state": state, "age": age, "bleeding_manifestation": bleeding,
            "days_to_admission": days_to_admit, "ribavirin_given": ribavirin_given,
            "ribavirin_delay_days": ribavirin_delay, "healthcare_worker": hcw,
            "facility_type": facility, "pregnancy_status": preg_status,
            "pcr_ct_value": pcr_ct_value, "news2_score": news2_score,
            "dialysis_required": dialysis,
        }

        death_prob  = compute_death_probability(row_dict)
        outcome_val = "Died" if np.random.random() < death_prob else "Survived"
        los_days    = max(1, int(np.random.lognormal(2.1, 0.6))) if outcome_val == "Survived" else \
                      max(1, int(np.random.lognormal(1.8, 0.7)))

        outcome_date = admission_date + timedelta(days=los_days)

        # --- Facility name (generated) ---
        facility_name = f"{lga} {facility}"

        # --- Reporting completeness (state-level proxy) ---
        reporting_completeness = round(np.clip(np.random.normal(0.72, 0.12), 0.40, 0.99), 2)
        data_entry_source = np.random.choice(
            ["SORMAS", "Paper form", "Email report", "Phone call"],
            p=[0.45, 0.30, 0.15, 0.10]
        )

        records.append({
            "patient_id":               f"NESA-{year}-{str(len(records)+1).zfill(6)}",
            "sormas_id":                sormas_id,
            "report_year":              year,
            "epi_week":                 epi_week,
            "report_date":              onset_date.strftime("%Y-%m-%d"),
            "state":                    state,
            "lga":                      lga,
            "geopolitical_zone":        zone,
            "age":                      age,
            "age_group":                age_group,
            "sex":                      sex,
            "occupation":               occupation,
            "healthcare_worker":        hcw,
            "pregnancy_status":         preg_status,
            "rodent_contact":           rodent_contact,
            "rodent_in_household":      rodent_household,
            "contact_with_lf_case":     contact_lf_case,
            "contact_tracing_listed":   contact_traced,
            "burial_attendance":        burial_attendance,
            "symptom_onset_date":       onset_date.strftime("%Y-%m-%d"),
            "days_to_presentation":     days_to_pres,
            "fever":                    fever,
            "sore_throat":              sore_throat,
            "vomiting":                 vomiting,
            "diarrhoea":                diarrhoea,
            "chest_pain":               chest_pain,
            "hearing_loss":             hearing_loss,
            "bleeding_manifestation":   bleeding,
            "news2_score":              news2_score,
            "admission_date":           admission_date.strftime("%Y-%m-%d"),
            "days_to_admission":        days_to_admit,
            "first_health_facility":    first_facility,
            "referring_facility_type":  first_facility,
            "facility_name":            facility_name,
            "facility_type":            facility,
            "facility_lga":             lga,
            "facility_state":           state,
            "ribavirin_given":          ribavirin_given,
            "ribavirin_delay_days":     ribavirin_delay,
            "dialysis_required":        dialysis,
            "specimen_collected":       specimen_collected,
            "rdt_result":               rdt_result,
            "pcr_result":               pcr_result,
            "pcr_ct_value":             pcr_ct_value if not np.isnan(pcr_ct_value) else None,
            "case_classification":      case_classification,
            "outcome":                  outcome_val,
            "date_of_outcome":          outcome_date.strftime("%Y-%m-%d"),
            "length_of_stay":           los_days,
            "death_risk_score":         round(death_prob, 4),
            "reporting_completeness":   reporting_completeness,
            "data_entry_source":        data_entry_source,
        })

df = pd.DataFrame(records)
print(f"\nBase dataset generated: {len(df):,} rows x {len(df.columns)} columns")

# =============================================================================
# SECTION 4: INJECT DIRTY DATA — Realistic surveillance pipeline issues
# =============================================================================

print("\nInjecting dirty data elements...")
df_dirty = df.copy()

# --- 4a: State name variants (simulates different data entry operators) ---
STATE_VARIANTS = {
    "FCT":    ["Abuja", "Federal Capital Territory", "F.C.T", "FCT Abuja"],
    "Bauchi": ["bauchi", "BAUCHI", "Bauchi State"],
    "Ebonyi": ["ebonyi", "Ebonyi State", "EBONYI"],
    "Taraba": ["taraba", "Taraba State"],
    "Edo":    ["edo", "EDO", "Edo State"],
}
variant_mask = np.random.random(len(df_dirty)) < 0.04  # 4% of rows
for state, variants in STATE_VARIANTS.items():
    state_mask = (df_dirty["state"] == state) & variant_mask
    df_dirty.loc[state_mask, "state"] = np.random.choice(variants, size=state_mask.sum())

# --- 4b: LGA name inconsistencies ---
LGA_VARIANTS = {
    "Port Harcourt": ["Portharcourt", "Port-Harcourt", "PH"],
    "Owerri Municipal": ["Owerri", "Owerri-Municipal"],
    "Jos North": ["Jos-North", "jos north"],
    "Oredo": ["oredo", "OREDO"],
}
lga_variant_mask = np.random.random(len(df_dirty)) < 0.03
for lga, variants in LGA_VARIANTS.items():
    lga_mask = (df_dirty["lga"] == lga) & lga_variant_mask
    df_dirty.loc[lga_mask, "lga"] = np.random.choice(variants, size=lga_mask.sum())

# --- 4c: Age entered as range string instead of integer (~2% of rows) ---
age_range_mask = np.random.random(len(df_dirty)) < 0.02
df_dirty["age"] = df_dirty["age"].astype(object)
df_dirty.loc[age_range_mask, "age"] = df_dirty.loc[age_range_mask, "age"].apply(
    lambda x: f"{int(x)}-{int(x)+4}"
)

# --- 4d: Mixed date formats in report_date (~5% of rows) ---
date_format_mask = np.random.random(len(df_dirty)) < 0.05
df_dirty.loc[date_format_mask, "report_date"] = pd.to_datetime(
    df_dirty.loc[date_format_mask, "report_date"]
).dt.strftime("%d/%m/%Y")

# --- 4e: days_to_admission sometimes contradicts date difference (~1.5% of rows) ---
contradict_mask = np.random.random(len(df_dirty)) < 0.015
df_dirty.loc[contradict_mask, "days_to_admission"] = df_dirty.loc[
    contradict_mask, "days_to_admission"
].apply(lambda x: max(0, x + random.choice([-3, -2, 3, 4])))

# --- 4f: Missing values — realistic patterns ---
# PCR result missing where only RDT was done (already partial — add more NaN)
pcr_extra_missing = np.random.random(len(df_dirty)) < 0.08
df_dirty.loc[pcr_extra_missing & (df_dirty["pcr_result"].isna()), "pcr_result"] = None

# ribavirin_delay_days missing for some who received ribavirin (data entry gap)
riba_missing = (df_dirty["ribavirin_given"] == 1) & (np.random.random(len(df_dirty)) < 0.07)
df_dirty.loc[riba_missing, "ribavirin_delay_days"] = None

# news2_score missing for primary health centre records (~15% of PHC rows)
phc_mask = (df_dirty["facility_type"] == "Primary Health Centre") & \
           (np.random.random(len(df_dirty)) < 0.15)
df_dirty.loc[phc_mask, "news2_score"] = None

# hearing_loss missing — often not documented (~8%)
hearing_missing = np.random.random(len(df_dirty)) < 0.08
df_dirty.loc[hearing_missing, "hearing_loss"] = None

# pregnancy_status — extra unknowns
preg_missing = (df_dirty["pregnancy_status"] == "Unknown") | \
               ((df_dirty["sex"] == "Female") & (np.random.random(len(df_dirty)) < 0.05))
df_dirty.loc[preg_missing, "pregnancy_status"] = None

# outcome null for active/ongoing cases (~3%)
active_mask = np.random.random(len(df_dirty)) < 0.03
df_dirty.loc[active_mask, "outcome"] = None
df_dirty.loc[active_mask, "date_of_outcome"] = None
df_dirty.loc[active_mask, "length_of_stay"] = None

# --- 4g: Duplicate patient_id for ~0.4% of rows (data entry error) ---
n_dupes = int(len(df_dirty) * 0.004)
dupe_indices = np.random.choice(df_dirty.index, size=n_dupes, replace=False)
dupe_rows    = df_dirty.loc[dupe_indices].copy()
dupe_rows["data_entry_source"] = "Paper form"  # Duplicates often from paper re-entry
df_dirty = pd.concat([df_dirty, dupe_rows], ignore_index=True)

# --- 4h: CFR mismatch — some rows where outcome=Died but death_risk_score is low ---
# (simulates records where clinical notes were swapped)
mismatch_mask = (df_dirty["outcome"] == "Died") & \
                (df_dirty["death_risk_score"] < 0.15) & \
                (np.random.random(len(df_dirty)) < 0.008)
df_dirty.loc[mismatch_mask, "death_risk_score"] = round(
    np.random.uniform(0.05, 0.14), 4
)

# --- Shuffle rows (realistic: not ordered by patient ID) ---
df_dirty = df_dirty.sample(frac=1, random_state=42).reset_index(drop=True)

print(f"After dirty injection: {len(df_dirty):,} rows x {len(df_dirty.columns)} columns")

# =============================================================================
# SECTION 5: VALIDATION — Confirm key epidemiological patterns hold
# =============================================================================

print("\n--- VALIDATION CHECKS ---")

clean_outcome = df_dirty[df_dirty["outcome"].notna()]
overall_cfr   = (clean_outcome["outcome"] == "Died").mean()
print(f"Overall CFR:         {overall_cfr:.1%}  (expected ~18-20%)")

top_states = clean_outcome.groupby("state")["outcome"].apply(
    lambda x: (x == "Died").mean()
).sort_values(ascending=False).head(5)
print(f"\nTop 5 states by CFR:\n{top_states.round(3)}")

peak_weeks = df_dirty.groupby("epi_week").size()
print(f"\nPeak epi week: {peak_weeks.idxmax()} (expected 1-6)")
print(f"Trough epi week: {peak_weeks.idxmin()} (expected 20-35)")

dupe_count = df_dirty.duplicated(subset=["patient_id"]).sum()
print(f"\nDuplicate patient_ids: {dupe_count:,}")

missing_summary = df_dirty[["pcr_result", "ribavirin_delay_days",
                              "news2_score", "outcome"]].isna().mean()
print(f"\nMissing value rates:\n{missing_summary.round(3)}")

# =============================================================================
# SECTION 6: EXPORT
# =============================================================================

output_path = "/mnt/user-data/outputs/nesa_lassa_raw_2020_2024.csv"
df_dirty.to_csv(output_path, index=False)
print(f"\nDataset saved to: {output_path}")
print(f"Final shape: {df_dirty.shape[0]:,} rows x {df_dirty.shape[1]} columns")
print("\nDone. Ready for 01_data_cleaning.ipynb")
