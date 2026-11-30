"""FinanSafe — Banking Intelligence System.

JSON API + static host for the React frontend in ``frontend/``.

Business rules (behavioral scoring, loan recommendation) are unchanged from the
original server-rendered version; they now also return a factor breakdown so
the UI can explain each decision.
"""
from __future__ import annotations

import csv
import io
import json
import os
import pickle
import random
import sqlite3
import threading
import time
import urllib.request
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from flask import Flask, Response, abort, g, jsonify, request, send_from_directory
from sklearn.preprocessing import StandardScaler

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
DB_FILE = os.environ.get("FINANSAFE_DB", os.path.join(BASE_DIR, "finansafe.db"))
LEGACY_CSV = os.path.join(BASE_DIR, "assessments.csv")
# Full dataset if present locally, otherwise the compact sample committed to the repo.
FRAUD_CSV_CANDIDATES = ["creditcard.csv", "creditcard_sample.csv"]
FRONTEND_DIST = os.path.join(BASE_DIR, "frontend", "dist")

app = Flask(__name__, static_folder=None)
app.config["JSON_SORT_KEYS"] = False

# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------

# Small models load at startup.
MODEL_FILES = {
    "segment": "customer_segmentation_model.pkl",
    "fraud": "fraud_detection_model.pkl",
}
# The credit default model is large, so it is loaded lazily on the first assessment.
# The compact model is committed to the repo; the full 357 MB model is used only if
# it is the one present locally. If neither exists, it is downloaded from
# CREDIT_MODEL_URL (used by deployments that do not ship the file).
DEFAULT_MODEL_CANDIDATES = ["credit_default_model_small.pkl", "credit_default_model.pkl"]

# Values are fitted scikit-learn estimators (RandomForestClassifier / KMeans).
models: dict[str, Any] = {}
model_errors: dict[str, str] = {}
_default_model_lock = threading.Lock()

for key, filename in MODEL_FILES.items():
    path = os.path.join(MODELS_DIR, filename)
    try:
        with open(path, "rb") as f:
            models[key] = pickle.load(f)
    except Exception as exc:  # noqa: BLE001 - report any load failure to the UI
        model_errors[key] = f"{type(exc).__name__}: {exc}"
        print(f"[FinanSafe] Could not load {filename}: {exc}")


def _local_default_model_path() -> str | None:
    for name in DEFAULT_MODEL_CANDIDATES:
        path = os.path.join(MODELS_DIR, name)
        if os.path.exists(path):
            return path
    return None


def get_default_model():
    """Return the credit default model, loading (and if needed downloading) it once."""
    if "default" in models:
        return models["default"]
    with _default_model_lock:
        if "default" in models:  # another request loaded it while we waited
            return models["default"]
        try:
            path = _local_default_model_path()
            if path is None:
                url = os.environ.get("CREDIT_MODEL_URL")
                if not url:
                    raise FileNotFoundError(
                        "No credit default model in models/ and CREDIT_MODEL_URL is not set.")
                os.makedirs(MODELS_DIR, exist_ok=True)
                path = os.path.join(MODELS_DIR, DEFAULT_MODEL_CANDIDATES[0])
                print("[FinanSafe] Downloading credit default model...")
                urllib.request.urlretrieve(url, path + ".part")
                os.replace(path + ".part", path)  # never leave a half-written model behind
            print(f"[FinanSafe] Loading {os.path.basename(path)}...")
            with open(path, "rb") as f:
                models["default"] = pickle.load(f)
            model_errors.pop("default", None)
        except Exception as exc:  # noqa: BLE001 - report any load failure to the UI
            model_errors["default"] = f"{type(exc).__name__}: {exc}"
            print(f"[FinanSafe] Could not load credit default model: {exc}")
            return None
    return models["default"]

SEGMENT_NAMES = {
    0: "Budget Customer",
    1: "Premium Customer",
    2: "Impulsive Buyer",
    3: "Careful Spender",
    4: "Middle Customer",
}

DEFAULT_FEATURES = [
    "RevolvingUtilizationOfUnsecuredLines", "age",
    "NumberOfTime30-59DaysPastDueNotWorse", "DebtRatio",
    "MonthlyIncome", "NumberOfOpenCreditLinesAndLoans",
    "NumberOfTimes90DaysLate", "NumberRealEstateLoansOrLines",
    "NumberOfTime60-89DaysPastDueNotWorse", "NumberOfDependents",
]

# ---------------------------------------------------------------------------
# Fraud dataset (sampled for simulated transaction screening)
# ---------------------------------------------------------------------------

df_fraud = None
fraud_idx = legit_idx = None
original_amounts = original_times = None
fraud_feature_cols: list[str] = []
legit_mean = legit_std = None
fraud_dataset_file: str | None = None
fraud_dataset_error: str | None = None

for _name in FRAUD_CSV_CANDIDATES:
    _path = os.path.join(BASE_DIR, _name)
    if not os.path.exists(_path):
        continue
    try:
        df_fraud = pd.read_csv(_path)
        original_amounts = df_fraud["Amount"].copy()
        original_times = df_fraud["Time"].copy()
        scaler = StandardScaler()
        df_fraud["Amount_Scaled"] = scaler.fit_transform(df_fraud[["Amount"]])
        df_fraud["Time_Scaled"] = scaler.fit_transform(df_fraud[["Time"]])
        df_fraud.drop(columns=["Amount", "Time"], inplace=True)
        fraud_feature_cols = [c for c in df_fraud.columns if c != "Class"]
        fraud_idx = df_fraud.index[df_fraud["Class"] == 1].to_numpy()
        legit_idx = df_fraud.index[df_fraud["Class"] == 0].to_numpy()
        legit_frame = df_fraud.loc[legit_idx, fraud_feature_cols]
        legit_mean = legit_frame.mean()
        legit_std = legit_frame.std().replace(0, 1)
        fraud_dataset_file = _name
        fraud_dataset_error = None
        break
    except Exception as exc:  # noqa: BLE001 - try the next file, report the error to the UI
        df_fraud = fraud_idx = legit_idx = original_amounts = original_times = None
        legit_mean = legit_std = None
        fraud_dataset_error = f"{_name}: {type(exc).__name__}: {exc}"
        print(f"[FinanSafe] Could not load fraud dataset {fraud_dataset_error}")

CHANNELS = ["Online Purchase", "ATM Withdrawal", "POS Terminal",
            "International Transfer", "Mobile Payment", "E-commerce"]


def seconds_to_time(seconds: float) -> str:
    hours = int((seconds % 86400) / 3600)
    minutes = int((seconds % 3600) / 60)
    period = "AM" if hours < 12 else "PM"
    hours = hours % 12 or 12
    return f"{hours:02d}:{minutes:02d} {period}"


# ---------------------------------------------------------------------------
# Business rules (unchanged scoring; now with explanations)
# ---------------------------------------------------------------------------

def risk_label(score: float) -> str:
    if score >= 60:
        return "HIGH RISK"
    if score >= 30:
        return "MEDIUM RISK"
    return "LOW RISK"


def calculate_behavioral_risk(debt_ratio, utilization, late_30_59, late_60_89,
                              late_90, dependents, income, loan_amount):
    """Rule-based behavioral score. Returns (score, label, factors)."""
    factors = []

    def add(name, points, detail):
        if points:
            factors.append({"factor": name, "points": points, "detail": detail})

    if debt_ratio > 0.8:
        add("Debt ratio", 30, f"{debt_ratio:.2f} is above 0.80")
    elif debt_ratio > 0.5:
        add("Debt ratio", 15, f"{debt_ratio:.2f} is between 0.50 and 0.80")
    elif debt_ratio > 0.3:
        add("Debt ratio", 5, f"{debt_ratio:.2f} is between 0.30 and 0.50")

    if utilization > 0.8:
        add("Credit utilization", 25, f"{utilization:.0%} is above 80%")
    elif utilization > 0.5:
        add("Credit utilization", 12, f"{utilization:.0%} is between 50% and 80%")
    elif utilization > 0.3:
        add("Credit utilization", 5, f"{utilization:.0%} is between 30% and 50%")

    add("30–59 day late payments", late_30_59 * 8, f"{late_30_59} × 8 points")
    add("60–89 day late payments", late_60_89 * 12, f"{late_60_89} × 12 points")
    add("90+ day late payments", late_90 * 20, f"{late_90} × 20 points")

    if dependents > 4:
        add("Dependents", 10, f"{dependents} dependents (more than 4)")
    elif dependents > 2:
        add("Dependents", 5, f"{dependents} dependents (3–4)")

    annual_income = income * 12
    if annual_income > 0:
        lti = loan_amount / annual_income
        if lti > 5:
            add("Loan-to-income", 30, f"{lti:.1f}× annual income (above 5×)")
        elif lti > 3:
            add("Loan-to-income", 15, f"{lti:.1f}× annual income (3–5×)")
        elif lti > 1:
            add("Loan-to-income", 5, f"{lti:.1f}× annual income (1–3×)")

    raw = sum(f["points"] for f in factors)
    score = min(raw, 100)
    return score, risk_label(score), factors


def get_loan_recommendation(default_prob, behavioral_score, segment,
                            monthly_income, loan_amount):
    annual_income = monthly_income * 12
    loan_to_income = (loan_amount / annual_income) if annual_income > 0 else 999

    if loan_to_income > 5:
        return ("REJECTED", f"Loan amount is {loan_to_income:.1f}x annual income. Exceeds maximum allowed ratio of 5x.")
    if default_prob > 0.70:
        return ("REJECTED", "High credit default risk. Customer unlikely to repay loan.")
    if behavioral_score >= 60 and default_prob > 0.40:
        return ("REJECTED", "High behavioral risk combined with elevated default probability.")
    if default_prob < 0.20 and behavioral_score < 30 and segment in [1, 3] and loan_to_income <= 3:
        return ("APPROVED", f"Excellent profile. Low default risk with premium or careful spender segment. Loan is {loan_to_income:.1f}x annual income.")
    if default_prob < 0.30 and behavioral_score < 30 and loan_to_income <= 3:
        return ("APPROVED", f"Good profile. Low default and behavioral risk. Loan is {loan_to_income:.1f}x annual income.")
    if default_prob < 0.40 and behavioral_score < 40 and segment in [1, 3, 4] and loan_to_income <= 2:
        return ("APPROVED", "Acceptable risk profile. Loan approved with standard terms.")
    if default_prob < 0.50 and behavioral_score < 60:
        return ("REVIEW", f"Moderate risk profile. Loan is {loan_to_income:.1f}x annual income. Manual review recommended.")
    return ("REJECTED", "Combined risk indicators too high. Loan application rejected.")


# ---------------------------------------------------------------------------
# Persistence (SQLite; legacy assessments.csv is imported once)
# ---------------------------------------------------------------------------

SCHEMA = """
CREATE TABLE IF NOT EXISTS assessments (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at        TEXT NOT NULL,
    name              TEXT NOT NULL,
    age               INTEGER NOT NULL,
    monthly_income    REAL NOT NULL,
    annual_income     REAL NOT NULL,
    spending_score    INTEGER NOT NULL,
    debt_ratio        REAL NOT NULL,
    utilization       REAL NOT NULL,
    dependents        INTEGER NOT NULL,
    credit_lines      INTEGER NOT NULL,
    real_estate_loans INTEGER NOT NULL,
    late_30_59        INTEGER NOT NULL,
    late_60_89        INTEGER NOT NULL,
    late_90           INTEGER NOT NULL,
    loan_amount       REAL NOT NULL,
    loan_to_income    REAL,
    behavioral_score  INTEGER NOT NULL,
    behavioral_label  TEXT NOT NULL,
    behavioral_factors TEXT,
    default_score     REAL NOT NULL,
    default_label     TEXT NOT NULL,
    segment           TEXT NOT NULL,
    recommendation    TEXT NOT NULL,
    reason            TEXT,
    final_decision    TEXT,
    reviewer_note     TEXT,
    reviewed_at       TEXT
);
CREATE TABLE IF NOT EXISTS fraud_screenings (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at    TEXT NOT NULL,
    txn_id        TEXT NOT NULL,
    dataset_row   INTEGER NOT NULL,
    amount        REAL NOT NULL,
    txn_time      TEXT NOT NULL,
    channel       TEXT NOT NULL,
    risk_score    REAL NOT NULL,
    predicted     INTEGER NOT NULL,
    actual        INTEGER NOT NULL
);
"""


def get_db() -> sqlite3.Connection:
    if "db" not in g:
        g.db = sqlite3.connect(DB_FILE)
        g.db.row_factory = sqlite3.Row
    return g.db


@app.teardown_appcontext
def close_db(_exc):
    db = g.pop("db", None)
    if db is not None:
        db.close()


def init_db():
    con = sqlite3.connect(DB_FILE)
    con.executescript(SCHEMA)
    count = con.execute("SELECT COUNT(*) FROM assessments").fetchone()[0]
    if count == 0 and os.path.exists(LEGACY_CSV):
        imported = 0
        with open(LEGACY_CSV, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                try:
                    income = float(r["income"])
                    loan = float(r["loan_amount"])
                    lti = loan / (income * 12) if income > 0 else None
                    con.execute(
                        """INSERT INTO assessments (created_at, name, age, monthly_income, annual_income,
                           spending_score, debt_ratio, utilization, dependents, credit_lines,
                           real_estate_loans, late_30_59, late_60_89, late_90, loan_amount, loan_to_income,
                           behavioral_score, behavioral_label, default_score, default_label, segment,
                           recommendation)
                           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                        (r["timestamp"], r["name"], int(float(r["age"])), income, float(r["annual_income"]),
                         int(float(r["spending_score"])), float(r["debt_ratio"]), float(r["utilization"]),
                         int(float(r["dependents"])), int(float(r["credit_lines"])),
                         int(float(r["real_estate_loans"])), int(float(r["late_30_59"])),
                         int(float(r["late_60_89"])), int(float(r["late_90"])), loan, lti,
                         int(float(r["behavioral_score"])), r["behavioral_label"],
                         float(r["default_score"]), r["default_label"], r["segment"], r["recommendation"]),
                    )
                    imported += 1
                except (KeyError, ValueError) as exc:
                    print(f"[FinanSafe] Skipped legacy row: {exc}")
        print(f"[FinanSafe] Imported {imported} assessments from assessments.csv")
    con.commit()
    con.close()


init_db()


def row_to_assessment(row: sqlite3.Row) -> dict:
    d = dict(row)
    d["behavioral_factors"] = json.loads(d["behavioral_factors"]) if d.get("behavioral_factors") else None
    d["status"] = d["final_decision"] or d["recommendation"]
    return d


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

# field: (type, min, max, required)
ASSESSMENT_FIELDS = {
    "age": (int, 18, 100),
    "monthly_income": (float, 1, 10_000_000),
    "annual_income": (float, 1, 120_000_000),
    "spending_score": (int, 1, 100),
    "debt_ratio": (float, 0, 10),
    "utilization": (float, 0, 5),
    "dependents": (int, 0, 20),
    "credit_lines": (int, 0, 100),
    "real_estate_loans": (int, 0, 50),
    "late_30_59": (int, 0, 99),
    "late_60_89": (int, 0, 99),
    "late_90": (int, 0, 99),
    "loan_amount": (float, 1, 1_000_000_000),
}


def validate_assessment(payload: dict):
    errors: dict[str, str] = {}
    clean: dict = {}

    name = str(payload.get("name", "")).strip()
    if not name:
        errors["name"] = "Applicant name is required."
    elif len(name) > 100:
        errors["name"] = "Name must be 100 characters or fewer."
    clean["name"] = name

    for field, (typ, lo, hi) in ASSESSMENT_FIELDS.items():
        raw = payload.get(field)
        if raw is None or raw == "":
            errors[field] = "Required."
            continue
        try:
            value = float(raw)
        except (TypeError, ValueError):
            errors[field] = "Must be a number."
            continue
        if not np.isfinite(value):
            errors[field] = "Must be a number."
            continue
        if typ is int and value != int(value):
            errors[field] = "Must be a whole number."
            continue
        if value < lo or value > hi:
            errors[field] = f"Must be between {lo:,} and {hi:,}."
            continue
        clean[field] = typ(value)
    return clean, errors


def api_error(message: str, status: int, **extra):
    return jsonify({"error": message, **extra}), status


# ---------------------------------------------------------------------------
# API — system
# ---------------------------------------------------------------------------

def describe_model(key: str):
    m = models.get(key)
    if m is None:
        if key == "default" and key not in model_errors:
            if _local_default_model_path() or os.environ.get("CREDIT_MODEL_URL"):
                return {"loaded": False, "lazy": True,
                        "note": "Loads automatically on the first assessment."}
            return {"loaded": False,
                    "error": "No credit default model in models/ and CREDIT_MODEL_URL is not set."}
        return {"loaded": False, "error": model_errors.get(key, "Not loaded")}
    info = {"loaded": True, "algorithm": type(m).__name__}
    if hasattr(m, "n_estimators"):
        info["n_estimators"] = int(m.n_estimators)
    if hasattr(m, "feature_names_in_"):
        info["features"] = [str(x) for x in m.feature_names_in_]
    if hasattr(m, "n_clusters"):
        info["n_clusters"] = int(m.n_clusters)
        info["cluster_centers"] = [
            {"segment": SEGMENT_NAMES.get(i, f"Cluster {i}"),
             "annual_income_k": round(float(c[0]), 1), "spending_score": round(float(c[1]), 1)}
            for i, c in enumerate(m.cluster_centers_)
        ]
    if hasattr(m, "feature_importances_") and hasattr(m, "feature_names_in_"):
        pairs = sorted(zip(m.feature_names_in_, m.feature_importances_), key=lambda p: -p[1])
        info["top_features"] = [{"feature": str(n), "importance": round(float(v), 4)} for n, v in pairs[:10]]
    return info


@app.get("/api/system")
def system_status():
    return jsonify({
        "models": {
            "default": {**describe_model("default"), "name": "Credit default prediction",
                        "dataset": "Give Me Some Credit (Kaggle, 150k records)",
                        "reported_metrics": {"ROC-AUC": 0.82, "Accuracy": 0.82}},
            "segment": {**describe_model("segment"), "name": "Customer segmentation",
                        "dataset": "Mall Customer Segmentation (Kaggle)",
                        "reported_metrics": {"Silhouette": 0.55}},
            "fraud": {**describe_model("fraud"), "name": "Transaction fraud detection",
                      "dataset": "Credit Card Fraud Detection, ULB (284,807 transactions)",
                      "reported_metrics": {"ROC-AUC": 0.99, "Fraud recall": 0.85, "Accuracy": 0.99}},
        },
        "fraud_dataset": {
            "loaded": df_fraud is not None,
            "source": fraud_dataset_file,
            "error": fraud_dataset_error,
            "transactions": int(len(df_fraud)) if df_fraud is not None else 0,
            "fraud_cases": int(len(fraud_idx)) if fraud_idx is not None else 0,
        },
        "segments": SEGMENT_NAMES,
        "server_time": datetime.now().isoformat(timespec="seconds"),
    })


# ---------------------------------------------------------------------------
# API — credit assessments
# ---------------------------------------------------------------------------

@app.post("/api/assessments")
def create_assessment():
    if "segment" not in models:
        return api_error("The customer segmentation model is not loaded.", 503)

    payload = request.get_json(silent=True)
    if not isinstance(payload, dict):
        return api_error("Expected a JSON body.", 400)
    data, errors = validate_assessment(payload)
    if errors:
        return api_error("Some fields are invalid.", 422, fields=errors)

    default_model = get_default_model()  # loads on first use; may take a few seconds
    if default_model is None:
        return api_error("The credit default model could not be loaded: "
                         + model_errors.get("default", "unknown error"), 503)

    started = time.perf_counter()
    b_score, b_label, factors = calculate_behavioral_risk(
        data["debt_ratio"], data["utilization"], data["late_30_59"], data["late_60_89"],
        data["late_90"], data["dependents"], data["monthly_income"], data["loan_amount"],
    )

    features = pd.DataFrame([[
        data["utilization"], data["age"], data["late_30_59"], data["debt_ratio"],
        data["monthly_income"], data["credit_lines"], data["late_90"],
        data["real_estate_loans"], data["late_60_89"], data["dependents"],
    ]], columns=DEFAULT_FEATURES)
    default_prob = float(default_model.predict_proba(features)[0][1])
    default_score = round(default_prob * 100, 1)

    segment = int(models["segment"].predict(
        np.array([[data["annual_income"] / 1000, float(data["spending_score"])]]))[0])
    segment_name = SEGMENT_NAMES.get(segment, "Unknown")

    verdict, reason = get_loan_recommendation(
        default_prob, b_score, segment, data["monthly_income"], data["loan_amount"])
    lti = data["loan_amount"] / (data["monthly_income"] * 12)
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)

    db = get_db()
    cur = db.execute(
        """INSERT INTO assessments (created_at, name, age, monthly_income, annual_income, spending_score,
           debt_ratio, utilization, dependents, credit_lines, real_estate_loans, late_30_59, late_60_89,
           late_90, loan_amount, loan_to_income, behavioral_score, behavioral_label, behavioral_factors,
           default_score, default_label, segment, recommendation, reason)
           VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), data["name"], data["age"], data["monthly_income"],
         data["annual_income"], data["spending_score"], data["debt_ratio"], data["utilization"],
         data["dependents"], data["credit_lines"], data["real_estate_loans"], data["late_30_59"],
         data["late_60_89"], data["late_90"], data["loan_amount"], lti, b_score, b_label,
         json.dumps(factors), default_score, risk_label(default_score), segment_name, verdict, reason),
    )
    db.commit()
    row = db.execute("SELECT * FROM assessments WHERE id = ?", (cur.lastrowid,)).fetchone()
    result = row_to_assessment(row)
    result["processing_ms"] = elapsed_ms
    return jsonify(result), 201


@app.get("/api/assessments")
def list_assessments():
    rows = get_db().execute("SELECT * FROM assessments ORDER BY created_at DESC, id DESC").fetchall()
    return jsonify([row_to_assessment(r) for r in rows])


@app.get("/api/assessments/<int:assessment_id>")
def get_assessment(assessment_id: int):
    row = get_db().execute("SELECT * FROM assessments WHERE id = ?", (assessment_id,)).fetchone()
    if row is None:
        return api_error("Assessment not found.", 404)
    return jsonify(row_to_assessment(row))


@app.patch("/api/assessments/<int:assessment_id>/review")
def review_assessment(assessment_id: int):
    payload = request.get_json(silent=True) or {}
    decision = payload.get("final_decision")
    note = str(payload.get("reviewer_note", "")).strip()
    if decision not in ("APPROVED", "REJECTED"):
        return api_error("final_decision must be APPROVED or REJECTED.", 422,
                         fields={"final_decision": "Choose approve or reject."})
    if not note:
        return api_error("A reviewer note is required.", 422,
                         fields={"reviewer_note": "Explain the reason for this decision."})
    if len(note) > 2000:
        return api_error("Note is too long.", 422, fields={"reviewer_note": "Keep the note under 2,000 characters."})
    db = get_db()
    row = db.execute("SELECT id FROM assessments WHERE id = ?", (assessment_id,)).fetchone()
    if row is None:
        return api_error("Assessment not found.", 404)
    db.execute("UPDATE assessments SET final_decision = ?, reviewer_note = ?, reviewed_at = ? WHERE id = ?",
               (decision, note, datetime.now().strftime("%Y-%m-%d %H:%M:%S"), assessment_id))
    db.commit()
    return get_assessment(assessment_id)


EXPORT_COLUMNS = ["id", "created_at", "name", "age", "monthly_income", "annual_income", "spending_score",
                  "debt_ratio", "utilization", "dependents", "credit_lines", "real_estate_loans",
                  "late_30_59", "late_60_89", "late_90", "loan_amount", "loan_to_income",
                  "behavioral_score", "behavioral_label", "default_score", "default_label", "segment",
                  "recommendation", "reason", "final_decision", "reviewer_note", "reviewed_at"]


@app.get("/api/assessments/export.csv")
def export_assessments():
    rows = get_db().execute(
        f"SELECT {', '.join(EXPORT_COLUMNS)} FROM assessments ORDER BY created_at DESC, id DESC").fetchall()
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(EXPORT_COLUMNS)
    for r in rows:
        # Neutralise spreadsheet formula injection in free-text fields.
        writer.writerow([("'" + v) if isinstance(v, str) and v[:1] in ("=", "+", "-", "@") else v
                         for v in tuple(r)])
    filename = f"finansafe-assessments-{datetime.now():%Y%m%d-%H%M}.csv"
    return Response(buf.getvalue(), mimetype="text/csv",
                    headers={"Content-Disposition": f"attachment; filename={filename}"})


# ---------------------------------------------------------------------------
# API — fraud screening
# ---------------------------------------------------------------------------

@app.post("/api/fraud/screen")
def screen_transaction():
    if "fraud" not in models:
        return api_error("Fraud model is not loaded.", 503)
    # All of these are set together when creditcard.csv loads; checking each one
    # also lets the type checker know they are not None below.
    if (df_fraud is None or fraud_idx is None or legit_idx is None or original_amounts is None
            or original_times is None or legit_mean is None or legit_std is None):
        return api_error(fraud_dataset_error or "Neither creditcard.csv nor creditcard_sample.csv was "
                         "found in the project root, so there are no transactions to screen.", 503)

    payload = request.get_json(silent=True) or {}
    kind = payload.get("type", "random")
    if kind not in ("fraud", "legit", "random"):
        return api_error("type must be fraud, legit or random.", 422)
    if kind == "random":
        kind = "fraud" if random.random() < 0.5 else "legit"
    row_idx = int(random.choice(fraud_idx if kind == "fraud" else legit_idx))

    # Plain dict of column -> scalar for this transaction.
    sample = df_fraud.loc[row_idx].to_dict()
    x = pd.DataFrame([[sample[c] for c in fraud_feature_cols]], columns=fraud_feature_cols)
    started = time.perf_counter()
    probability = float(models["fraud"].predict_proba(x)[0][1])
    prediction = int(models["fraud"].predict(x)[0])
    elapsed_ms = round((time.perf_counter() - started) * 1000, 1)
    actual = int(sample["Class"])

    # Signals: the model's most important features, with how far this transaction
    # sits from the average legitimate transaction (z-score).
    m = models["fraud"]
    importances = sorted(zip(fraud_feature_cols, m.feature_importances_), key=lambda p: -p[1])[:8]
    signals = [{
        "feature": f,
        "importance": round(float(imp), 4),
        "value": round(float(sample[f]), 3),
        "z_score": round(float((sample[f] - legit_mean[f]) / legit_std[f]), 2),
    } for f, imp in importances]

    record = {
        "txn_id": f"TXN-{random.randint(100000, 999999)}",
        "dataset_row": row_idx,
        "amount": round(float(original_amounts[row_idx]), 2),
        "txn_time": seconds_to_time(float(original_times[row_idx])),
        "channel": random.choice(CHANNELS),
        "risk_score": round(probability * 100, 1),
        "predicted": prediction,
        "actual": actual,
    }
    db = get_db()
    cur = db.execute(
        """INSERT INTO fraud_screenings (created_at, txn_id, dataset_row, amount, txn_time, channel,
           risk_score, predicted, actual) VALUES (?,?,?,?,?,?,?,?,?)""",
        (datetime.now().strftime("%Y-%m-%d %H:%M:%S"), record["txn_id"], row_idx, record["amount"],
         record["txn_time"], record["channel"], record["risk_score"], prediction, actual))
    db.commit()
    return jsonify({"id": cur.lastrowid, "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    **record, "signals": signals, "processing_ms": elapsed_ms}), 201


@app.get("/api/fraud/screenings")
def list_screenings():
    try:
        limit = max(1, min(int(request.args.get("limit", 200)), 1000))
    except ValueError:
        limit = 200
    db = get_db()
    rows = db.execute("SELECT * FROM fraud_screenings ORDER BY id DESC LIMIT ?", (limit,)).fetchall()
    totals = db.execute(
        """SELECT COUNT(*) AS total,
                  SUM(predicted = 1 AND actual = 1) AS tp,
                  SUM(predicted = 1 AND actual = 0) AS fp,
                  SUM(predicted = 0 AND actual = 0) AS tn,
                  SUM(predicted = 0 AND actual = 1) AS fn,
                  SUM(CASE WHEN predicted = 1 THEN amount ELSE 0 END) AS blocked_amount
           FROM fraud_screenings""").fetchone()
    return jsonify({"items": [dict(r) for r in rows],
                    "totals": {k: (totals[k] or 0) for k in totals.keys()}})


@app.delete("/api/fraud/screenings")
def clear_screenings():
    db = get_db()
    db.execute("DELETE FROM fraud_screenings")
    db.commit()
    return "", 204


# ---------------------------------------------------------------------------
# Frontend hosting (production build) + API 404s
# ---------------------------------------------------------------------------

@app.route("/api/<path:_unused>", methods=["GET", "POST", "PATCH", "DELETE", "PUT"])
def api_not_found(_unused):
    return api_error("Unknown API endpoint.", 404)


@app.route("/", defaults={"path": ""})
@app.route("/<path:path>")
def frontend(path: str):
    if not os.path.isdir(FRONTEND_DIST):
        return Response(
            "<h1>FinanSafe API is running</h1><p>The frontend has not been built yet. Run "
            "<code>npm install && npm run build</code> inside <code>frontend/</code>, or start the dev "
            "server with <code>npm run dev</code> and open http://localhost:5173.</p>",
            mimetype="text/html")
    file_path = os.path.join(FRONTEND_DIST, path)
    if path and os.path.isfile(file_path):
        return send_from_directory(FRONTEND_DIST, path)
    if path.startswith("assets/"):
        abort(404)
    return send_from_directory(FRONTEND_DIST, "index.html")


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", 5000)), debug=False)
