"""
train.py — Model training pipeline for ParaliLens

Trains an XGBoost classifier to predict crop stubble burn risk (LOW / MEDIUM / HIGH)
for each district × month combination across North India.

Usage:
    python train.py

Outputs:
    models/burn_risk_xgb.pkl       — serialised XGBoost model
    models/label_encoder.pkl       — serialised LabelEncoder for the target
    models/feature_importance.png  — bar chart of feature importances
    models/confusion_matrix.png    — confusion matrix heatmap
"""

import sys
import os

import numpy as np
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
import folium

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier
from xgboost import XGBClassifier

from utils import get_data_path, get_model_path, DISTRICTS

# ── reproducibility ──────────────────────────────────────────────────────────
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ── config ───────────────────────────────────────────────────────────────────
DATA_FILE  = "parali_master.csv"
MODEL_FILE = "burn_model.pkl"
LE_FILE    = "label_encoder.pkl"

FEATURES = [
    "temp_max_mean",
    "wind_speed_max_mean",
    "precipitation_sum_mean",
    "relative_humidity_mean",
    "rice_area_ha",
    "farm_holdings",
    "fire_per_area",
    "brightness_per_fire",
    "high_conf_ratio",
    "is_november",
    "year",
]

TARGET = "burn_risk"


# ─────────────────────────────────────────────────────────────────────────────
# STEP 1 — Load data
# ─────────────────────────────────────────────────────────────────────────────

def load_data(path) -> pd.DataFrame:
    print("\n── Step 1: Loading data ──────────────────────────────────────────")
    if not path.exists():
        print(f"[ERROR] File not found: {path}")
        print("        Run collect_data.py first to generate parali_master.csv.")
        sys.exit(1)

    df = pd.read_csv(path)
    print(f"  Shape   : {df.shape}")
    print(f"  Columns : {df.columns.tolist()}")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 2 — Feature engineering
# ─────────────────────────────────────────────────────────────────────────────

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n── Step 2: Feature engineering ──────────────────────────────────")
    eps = 1e-6

    df["is_november"]        = (df["month"] == 11).astype(int)
    df["fire_per_area"]      = df["fire_count"] / (df["rice_area_ha"] + eps)
    df["brightness_per_fire"]= df["avg_brightness"] / (df["fire_count"] + 1)
    df["high_conf_ratio"]    = df["high_confidence_count"] / (df["fire_count"] + 1)

    print(f"  Engineered features added: is_november, fire_per_area, "
          f"brightness_per_fire, high_conf_ratio")

    # sanity-check all required features are present
    missing = [f for f in FEATURES if f not in df.columns]
    if missing:
        print(f"[ERROR] Missing feature columns after engineering: {missing}")
        sys.exit(1)

    print(f"  All {len(FEATURES)} feature columns confirmed present.")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# STEP 3 — Encode target & split
# ─────────────────────────────────────────────────────────────────────────────

def prepare_xy(df: pd.DataFrame):
    print("\n── Step 3: Encoding target & splitting data ──────────────────────")

    le = LabelEncoder()
    y  = le.fit_transform(df[TARGET])
    X  = df[FEATURES].copy()

    print(f"  Classes : {list(le.classes_)}  →  {list(range(len(le.classes_)))}")
    print(f"  X shape : {X.shape}   |   y shape : {y.shape}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=RANDOM_STATE,
        stratify=y,
    )
    print(f"  Train   : {X_train.shape[0]} samples")
    print(f"  Test    : {X_test.shape[0]} samples")

    return X_train, X_test, y_train, y_test, le


# ─────────────────────────────────────────────────────────────────────────────
# STEP 4 — Baseline (dummy classifier)
# ─────────────────────────────────────────────────────────────────────────────

def run_baseline(X_train, X_test, y_train, y_test):
    print("\n── Step 4: Baseline (DummyClassifier — most frequent) ───────────")
    dummy = DummyClassifier(strategy="most_frequent", random_state=RANDOM_STATE)
    dummy.fit(X_train, y_train)
    acc = accuracy_score(y_test, dummy.predict(X_test))
    print(f"  Baseline accuracy : {acc:.4f}")
    return acc


# ─────────────────────────────────────────────────────────────────────────────
# STEP 5 — Train XGBoost
# ─────────────────────────────────────────────────────────────────────────────

def train_xgb(X_train, y_train, n_classes: int) -> XGBClassifier:
    print("\n── Step 5: Training XGBoost ──────────────────────────────────────")

    model = XGBClassifier(
        n_estimators=300,
        max_depth=4,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        use_label_encoder=False,
        eval_metric="mlogloss",
        objective="multi:softmax",
        num_class=n_classes,
        random_state=RANDOM_STATE,
        verbosity=0,
    )

    # 5-fold cross-validation on training set
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    cv_scores = cross_val_score(model, X_train, y_train, cv=cv, scoring="accuracy")
    print(f"  CV accuracy : {cv_scores.mean():.4f} ± {cv_scores.std():.4f}")

    model.fit(X_train, y_train)
    print("  Training complete.")
    return model


# ─────────────────────────────────────────────────────────────────────────────
# STEP 6 — Evaluate on test set
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(model, X_test, y_test, le: LabelEncoder):
    print("\n── Step 6: Evaluation on held-out test set ───────────────────────")

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"  Test accuracy : {acc:.4f}\n")
    print(classification_report(
        y_test, y_pred,
        target_names=le.classes_,
        digits=4,
    ))
    return y_pred, acc


# ─────────────────────────────────────────────────────────────────────────────
# STEP 7 — Save model & label encoder
# ─────────────────────────────────────────────────────────────────────────────

def save_artifacts(model, le: LabelEncoder):
    print("\n── Step 7: Saving model artifacts ───────────────────────────────")

    model_path = get_model_path(MODEL_FILE)
    le_path    = get_model_path(LE_FILE)

    # Ensure models/ directory exists
    model_path.parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, model_path)
    joblib.dump(le, le_path)

    print(f"  Model saved  → {model_path}")
    print(f"  Encoder saved→ {le_path}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 8 — Save plots
# ─────────────────────────────────────────────────────────────────────────────

def save_feature_importance(model, feature_names: list):
    print("\n── Step 8a: Feature importance plot ─────────────────────────────")

    importances = model.feature_importances_
    idx         = np.argsort(importances)[::-1]
    sorted_feats = [feature_names[i] for i in idx]
    sorted_imp   = importances[idx]

    fig, ax = plt.subplots(figsize=(9, 5))
    colors  = ["#E85D24" if i == 0 else "#EF9F27" if i == 1 else "#1D9E75"
               for i in range(len(sorted_feats))]
    bars = ax.barh(sorted_feats[::-1], sorted_imp[::-1], color=colors[::-1])

    ax.set_xlabel("Feature Importance (F-score)", fontsize=11)
    ax.set_title("XGBoost Feature Importances — ParaliLens Burn Risk", fontsize=13)
    ax.bar_label(bars, fmt="%.4f", padding=3, fontsize=8)
    plt.tight_layout()

    out = get_model_path("feature_importance.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  Saved → {out}")


def save_confusion_matrix(y_test, y_pred, le: LabelEncoder):
    print("\n── Step 8b: Confusion matrix plot ───────────────────────────────")

    cm  = confusion_matrix(y_test, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="YlOrRd",
        xticklabels=le.classes_,
        yticklabels=le.classes_,
        ax=ax,
        linewidths=0.5,
    )
    ax.set_xlabel("Predicted", fontsize=11)
    ax.set_ylabel("Actual",    fontsize=11)
    ax.set_title("Confusion Matrix — Burn Risk Classifier", fontsize=13)
    plt.tight_layout()

    out = get_model_path("confusion_matrix.png")
    fig.savefig(out, dpi=130)
    plt.close(fig)
    print(f"  Saved → {out}")


# ─────────────────────────────────────────────────────────────────────────────
# STEP 9 — Generate Risk Map (Folium)
# ─────────────────────────────────────────────────────────────────────────────

def generate_risk_map(df: pd.DataFrame, model: XGBClassifier, le: LabelEncoder):
    print("\n── Step 9: Generating interactive risk map ───────────────────────")

    # Filter for the most recent year's data for each district
    latest_df = df.sort_values(["year", "month"], ascending=False).drop_duplicates("district")
    
    # Predict risk for these districts
    X_latest = latest_df[FEATURES]
    preds    = model.predict(X_latest)
    latest_df["predicted_risk"] = le.inverse_transform(preds)

    # Initialize map
    m = folium.Map(location=[28.5, 78.5], zoom_start=6, tiles="cartodbpositron")

    # Risk colors
    risk_colors = {
        "HIGH":   "#E85D24",
        "MEDIUM": "#EF9F27",
        "LOW":    "#1D9E75"
    }

    for _, row in latest_df.iterrows():
        dist_name = row["district"]
        if dist_name not in DISTRICTS:
            continue
            
        coords = DISTRICTS[dist_name]
        risk   = row["predicted_risk"]
        color  = risk_colors.get(risk, "gray")

        popup_text = f"""
        <div style="font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;">
            <b style="font-size: 14px;">{dist_name}</b><br>
            <span style="color: #666;">{coords['state']}</span><hr style="margin: 5px 0;">
            <b>Predicted Risk:</b> <span style="color: {color}; font-weight: bold;">{risk}</span>
        </div>
        """

        folium.CircleMarker(
            location=[coords["lat"], coords["lon"]],
            radius=8,
            color=color,
            fill=True,
            fill_color=color,
            fill_opacity=0.7,
            popup=folium.Popup(popup_text, max_width=250),
            tooltip=f"{dist_name}: {risk}"
        ).add_to(m)

    out_path = get_data_path("risk_map.html")
    m.save(out_path)
    print(f"  Risk map saved → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    print("=" * 64)
    print("  ParaliLens — Burn Risk Model Training Pipeline")
    print("=" * 64)

    # 1  load
    data_path = get_data_path(DATA_FILE)
    df = load_data(data_path)

    # 2  engineer features
    df = engineer_features(df)

    # 3  encode + split
    X_train, X_test, y_train, y_test, le = prepare_xy(df)
    n_classes = len(le.classes_)

    # 4  baseline
    baseline_acc = run_baseline(X_train, X_test, y_train, y_test)

    # 5  train
    model = train_xgb(X_train, y_train, n_classes)

    # 6  evaluate
    y_pred, test_acc = evaluate(model, X_test, y_test, le)
    print(f"  Improvement over baseline : "
          f"{(test_acc - baseline_acc):+.4f}")

    # 7  save model
    save_artifacts(model, le)

    # 8  save plots
    save_feature_importance(model, FEATURES)
    save_confusion_matrix(y_test, y_pred, le)

    # 9  generate risk map
    generate_risk_map(df, model, le)

    print("\n" + "=" * 64)
    print("  Training complete!")
    print(f"  Final test accuracy : {test_acc:.4f}")
    print("=" * 64 + "\n")


if __name__ == "__main__":
    main()
