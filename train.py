"""Training dan perbandingan model: Feedforward Neural Network vs XGBoost.

Pemakaian:  python train.py --data data/loan_data.csv
"""
import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.compose import ColumnTransformer
from sklearn.metrics import (ConfusionMatrixDisplay, accuracy_score, f1_score,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import RandomizedSearchCV, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.class_weight import compute_class_weight
from xgboost import XGBClassifier

SEED = 42
TARGET = "loan_status"
MODEL_DIR = Path("models")
REPORT_DIR = Path("reports")


def load_data(path):
    df = pd.read_csv(path).drop_duplicates()
    if TARGET not in df.columns:
        raise SystemExit(f"Kolom target '{TARGET}' tidak ditemukan di {path}")
    # Buang umur yang tidak masuk akal (outlier / salah input)
    before = len(df)
    df = df[df["person_age"] <= 100].dropna().reset_index(drop=True)
    print(f"Data dipakai: {len(df)} baris ({before - len(df)} baris dibuang)")
    return df


def build_fnn(n_features):
    model = tf.keras.Sequential([
        tf.keras.layers.Input(shape=(n_features,)),
        tf.keras.layers.Dense(128, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.3),
        tf.keras.layers.Dense(64, activation="relu"),
        tf.keras.layers.BatchNormalization(),
        tf.keras.layers.Dropout(0.2),
        tf.keras.layers.Dense(32, activation="relu"),
        tf.keras.layers.Dense(1, activation="sigmoid"),
    ])
    model.compile(optimizer=tf.keras.optimizers.Adam(1e-3),
                  loss="binary_crossentropy",
                  metrics=[tf.keras.metrics.AUC(name="auc")])
    return model


def metrics(y_true, proba):
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, proba),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/loan_data.csv")
    args = parser.parse_args()

    tf.keras.utils.set_random_seed(SEED)
    MODEL_DIR.mkdir(exist_ok=True)
    REPORT_DIR.mkdir(exist_ok=True)

    df = load_data(args.data)
    X, y = df.drop(columns=TARGET), df[TARGET].astype(int)

    # 70% train, 15% validasi, 15% test
    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED)
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

    num_cols = X.select_dtypes(include="number").columns.tolist()
    cat_cols = [c for c in X.columns if c not in num_cols]
    pre = ColumnTransformer([
        ("num", StandardScaler(), num_cols),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), cat_cols),
    ])
    # fit hanya di data train supaya tidak terjadi data leakage
    Xt_train = pre.fit_transform(X_train)
    Xt_val, Xt_test = pre.transform(X_val), pre.transform(X_test)

    # ---------- Model 1: Feedforward Neural Network ----------
    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=y_train)
    fnn = build_fnn(Xt_train.shape[1])
    history = fnn.fit(
        Xt_train, y_train, validation_data=(Xt_val, y_val),
        epochs=100, batch_size=256, verbose=2,
        class_weight={0: weights[0], 1: weights[1]},
        callbacks=[
            tf.keras.callbacks.EarlyStopping(monitor="val_auc", mode="max",
                                             patience=10, restore_best_weights=True),
            tf.keras.callbacks.ReduceLROnPlateau(monitor="val_loss", patience=4, factor=0.5),
        ])

    # ---------- Model 2: XGBoost + hyperparameter tuning ----------
    search = RandomizedSearchCV(
        XGBClassifier(eval_metric="logloss", random_state=SEED, n_jobs=-1,
                      scale_pos_weight=(y_train == 0).sum() / (y_train == 1).sum()),
        param_distributions={
            "n_estimators": [200, 300, 500],
            "max_depth": [3, 4, 5, 6, 8],
            "learning_rate": [0.03, 0.05, 0.1, 0.2],
            "subsample": [0.7, 0.85, 1.0],
            "colsample_bytree": [0.7, 0.85, 1.0],
            "min_child_weight": [1, 3, 5],
        },
        n_iter=20, cv=3, scoring="f1", random_state=SEED, verbose=1)
    search.fit(Xt_train, y_train)
    xgb = search.best_estimator_

    # ---------- Evaluasi ----------
    val_proba = {"FNN": fnn.predict(Xt_val, verbose=0).ravel(),
                 "XGBoost": xgb.predict_proba(Xt_val)[:, 1]}
    test_proba = {"FNN": fnn.predict(Xt_test, verbose=0).ravel(),
                  "XGBoost": xgb.predict_proba(Xt_test)[:, 1]}

    results = pd.DataFrame({n: metrics(y_test, p) for n, p in test_proba.items()}).T
    # Model terbaik dipilih dari data validasi, bukan data test
    best = max(val_proba, key=lambda n: metrics(y_val, val_proba[n])["f1"])
    print("\nHasil pada data test:\n", results.round(4))
    print("\nModel terbaik (berdasarkan F1 validasi):", best)
    results.round(4).to_csv(REPORT_DIR / "metrics.csv", index_label="model")

    # ---------- Grafik ----------
    results.plot(kind="bar", figsize=(9, 5), rot=0, ylim=(0, 1.05))
    plt.title("Perbandingan Model (data test)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "perbandingan_metrik.png", dpi=150)
    plt.close()

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (name, proba) in zip(axes, test_proba.items()):
        ConfusionMatrixDisplay.from_predictions(
            y_test, (proba >= 0.5).astype(int), ax=ax, colorbar=False,
            display_labels=["Ditolak", "Disetujui"])
        ax.set_title(name)
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 5))
    for name, proba in test_proba.items():
        fpr, tpr, _ = roc_curve(y_test, proba)
        plt.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
    plt.plot([0, 1], [0, 1], "k--", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "roc_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 4))
    plt.plot(history.history["loss"], label="train")
    plt.plot(history.history["val_loss"], label="validasi")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Kurva belajar FNN")
    plt.legend()
    plt.tight_layout()
    plt.savefig(REPORT_DIR / "kurva_fnn.png", dpi=150)
    plt.close()

    # ---------- Simpan artefak untuk web ----------
    fnn.save(MODEL_DIR / "fnn.keras")
    xgb.save_model(MODEL_DIR / "xgboost.json")
    joblib.dump(pre, MODEL_DIR / "preprocessor.joblib")

    meta = {
        "best_model": best,
        "columns": X.columns.tolist(),
        "numeric": {c: {"min": float(X_train[c].min()), "max": float(X_train[c].max()),
                        "median": float(X_train[c].median()),
                        "integer": bool((X_train[c] % 1 == 0).all())} for c in num_cols},
        "categorical": {c: sorted(X_train[c].astype(str).unique().tolist()) for c in cat_cols},
        "best_xgb_params": search.best_params_,
    }
    (MODEL_DIR / "meta.json").write_text(json.dumps(meta, indent=2))
    print("\nSelesai. Model ada di models/, grafik dan metrik di reports/")


if __name__ == "__main__":
    main()
