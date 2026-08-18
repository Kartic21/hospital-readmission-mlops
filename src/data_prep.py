"""
data_prep.py — Stage 2: data cleaning, feature engineering, leakage-safe
preprocessing and splitting for the Hospital Readmission pipeline.

Implement the functions below; they are imported by Data_Preparation.ipynb and by
src/train.py. Expected end state: a model frame of ~69,973 rows at ~9% positive, and a
stratified train/val/test split with the preprocessor fit on the TRAIN split only.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

import config as cfg

ID_CODE_COLS = ["admission_type_id", "discharge_disposition_id", "admission_source_id"]

# ICD-9 range -> clinical category, following the grouping used in Strack et al. (2014)
# for this dataset. V/E-coded (supplementary/external-cause) records fall to "Other".
_ICD9_RANGES = [
    ("Circulatory",     390, 459),
    ("Respiratory",     460, 519),
    ("Digestive",       520, 579),
    ("Injury",          800, 999),
    ("Musculoskeletal", 710, 739),
    ("Genitourinary",   580, 629),
    ("Neoplasms",       140, 239),
]
_ICD9_SINGLE = {785: "Circulatory", 786: "Respiratory", 787: "Digestive", 788: "Genitourinary"}


def _icd9_group(code):
    """Map a raw ICD-9 diagnosis code (e.g. '250.83', 'V27', NaN) to a clinical category."""
    if pd.isna(code):
        return "Missing"
    code = str(code).strip()
    if not code or code[0] in ("V", "E"):
        return "Other"
    try:
        num = float(code)
    except ValueError:
        return "Other"
    if 250 <= num < 251:
        return "Diabetes"
    if int(num) in _ICD9_SINGLE:
        return _ICD9_SINGLE[int(num)]
    for name, lo, hi in _ICD9_RANGES:
        if lo <= num <= hi:
            return name
    return "Other"


def _age_midpoint(age_band):
    """Map an age band like '[70-80)' to its numeric midpoint (75.0)."""
    if pd.isna(age_band):
        return np.nan
    lo, hi = age_band.strip("[)").split("-")
    return (float(lo) + float(hi)) / 2.0


def load_raw():
    """Read cfg.RAW_CSV with '?' treated as NaN."""
    return pd.read_csv(cfg.RAW_CSV, na_values=["?"])


def clean(df):
    """Stage 2.1 — dedupe to first encounter per patient, drop expired/hospice
    discharges, derive the binary target, and drop unusable/constant columns."""
    df = df.copy()

    # 2.1.2 — first encounter per patient (prevents patient-level leakage)
    df = df.drop_duplicates(subset="patient_nbr", keep="first")

    # 2.1.2 — remove expired/hospice discharges (these patients cannot be readmitted)
    df = df[~df["discharge_disposition_id"].isin(cfg.EXPIRED_HOSPICE_DISPOSITIONS)]

    # 2.1.3 — binary target: readmitted within 30 days
    df[cfg.TARGET] = (df["readmitted"] == "<30").astype(int)
    df = df.drop(columns=["readmitted"])

    # 2.1.1 — drop identifiers, near-empty, and constant/zero-variance columns
    drop_present = [c for c in cfg.DROP_COLS if c in df.columns]
    df = df.drop(columns=drop_present)

    return df.reset_index(drop=True)


def engineer_features(df):
    """Stage 2.2 — ICD-9 grouping + engineered features (age midpoint, service
    utilisation, medication-change count, medical_specialty top-k grouping)."""
    df = df.copy()

    # 2.2.1 — group high-cardinality ICD-9 diagnosis codes into clinical categories
    for col in ("diag_1", "diag_2", "diag_3"):
        if col in df.columns:
            df[col] = df[col].apply(_icd9_group)

    # 2.2.2 — age midpoint: turns an ordinal band into a usable numeric feature
    df["age"] = df["age"].apply(_age_midpoint)

    # 2.2.2 — service_utilization: total prior care-system contacts (readmission risk proxy)
    df["service_utilization"] = (
        df["number_outpatient"] + df["number_emergency"] + df["number_inpatient"]
    )

    # 2.2.2 — num_med_changes: count of medication dose changes (regimen instability signal)
    med_cols_present = [c for c in cfg.MED_COLS if c in df.columns]
    df["num_med_changes"] = df[med_cols_present].isin(["Up", "Down"]).sum(axis=1)

    # 2.2.2 — collapse high-cardinality medical_specialty to top-k + 'Other'
    if "medical_specialty" in df.columns:
        df["medical_specialty"] = df["medical_specialty"].fillna("Missing")
        top_k = df["medical_specialty"].value_counts().head(9).index
        df["medical_specialty"] = np.where(
            df["medical_specialty"].isin(top_k) | (df["medical_specialty"] == "Missing"),
            df["medical_specialty"],
            "Other",
        )

    return df


def get_feature_lists(df):
    """Numeric vs categorical feature columns, excluding cfg.TARGET. The three
    *_id code columns are integer-coded categories, not ordinal quantities, so
    they are routed to the categorical branch regardless of dtype."""
    cols = [c for c in df.columns if c != cfg.TARGET]
    numeric_cols = [
        c for c in cols
        if pd.api.types.is_numeric_dtype(df[c]) and c not in ID_CODE_COLS
    ]
    categorical_cols = [c for c in cols if c not in numeric_cols]
    return numeric_cols, categorical_cols


def build_preprocessor(numeric, categorical):
    """Stage 2.3 — one leakage-safe ColumnTransformer (unfitted): numeric =
    median-impute + scale; categorical = constant-impute + one-hot encode."""
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("encoder", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric),
        ("cat", categorical_pipe, categorical),
    ])


def get_model_frame():
    return engineer_features(clean(load_raw()))


def get_splits(df=None):
    """Stage 2.4 — stratified train/val/test split, created BEFORE any fitting.
    Test is carved off the full frame first, then val is carved off the
    remaining train portion, so both splits are stratified on the target."""
    if df is None:
        df = get_model_frame()

    X = df.drop(columns=[cfg.TARGET])
    y = df[cfg.TARGET]

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=cfg.TEST_SIZE, stratify=y, random_state=cfg.RANDOM_STATE
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=cfg.VAL_SIZE,
        stratify=y_train_full, random_state=cfg.RANDOM_STATE,
    )
    return X_train, X_val, X_test, y_train, y_val, y_test
