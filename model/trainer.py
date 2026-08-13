import json
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.naive_bayes import CategoricalNB
from sklearn.tree import DecisionTreeClassifier

from data.generator import STYLES, generate, to_dataframe


# Folder untuk menyimpan model dan hasil evaluasi
ARTIFACTS_DIR = Path(__file__).parent.parent / "artifacts"

# Folder untuk menyimpan dataset hasil generate
DATA_DIR = Path(__file__).parent.parent / "data"


def train_and_evaluate() -> dict:
    print("Generating synthetic data...")

    # Generate dataset sintetis
    X, y = generate(n_per_class=800)

    # Simpan dataset ke CSV agar bisa diperiksa dan dilampirkan
    dataset_path = DATA_DIR / "dataset.csv"

    to_dataframe(X, y).to_csv(
        dataset_path,
        index=False,
    )

    print(f"Dataset saved -> {dataset_path}")

    # Membagi data menjadi training dan testing
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    print(
        f"Train: {len(X_train)} samples | "
        f"Test: {len(X_test)} samples\n"
    )

    # Model yang akan dibandingkan
    models = {
        "Random Forest": RandomForestClassifier(
            n_estimators=100,
            max_depth=None,
            random_state=42,
            n_jobs=-1,
        ),

        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            random_state=42,
        ),

        "Naive Bayes": CategoricalNB(
            # Memastikan seluruh kategori tersedia
            min_categories=4,
        ),
    }

    results = {}

    # Training dan evaluasi setiap model
    for name, model in models.items():
        model.fit(X_train, y_train)

        # Prediksi data testing
        y_pred = model.predict(X_test)

        # Akurasi data testing
        acc = accuracy_score(y_test, y_pred)

        # Cross validation 5-fold
        cv_scores = cross_val_score(
            model,
            X,
            y,
            cv=5,
            scoring="accuracy",
        )

        results[name] = {
            "accuracy": round(acc, 4),
            "cv_mean": round(cv_scores.mean(), 4),
            "cv_std": round(cv_scores.std(), 4),
            "report": classification_report(
                y_test,
                y_pred,
                target_names=STYLES,
            ),
        }

        print(f"--- {name} ---")
        print(f"Test accuracy : {acc:.4f}")
        print(
            f"CV accuracy   : "
            f"{cv_scores.mean():.4f} +/- "
            f"{cv_scores.std():.4f}"
        )
        print(results[name]["report"])

    # =========================================================
    # Simpan Random Forest sebagai model utama
    # =========================================================

    rf_model = models["Random Forest"]

    ARTIFACTS_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    model_path = ARTIFACTS_DIR / "vark_rf.pkl"

    joblib.dump(
        rf_model,
        model_path,
    )

    print(f"Model saved -> {model_path}")

    # =========================================================
    # Feature Importance
    # =========================================================

    importances = rf_model.feature_importances_

    fi = {
        f"q{i + 1}": round(float(value), 4)
        for i, value in enumerate(importances)
    }

    print("\nFeature importance (per question):")

    for question, importance in sorted(
        fi.items(),
        key=lambda x: -x[1],
    ):
        print(
            f"  {question}: {importance}"
        )

    # =========================================================
    # Simpan hasil evaluasi ke metrics.json
    # =========================================================

    metrics = {
        name: {
            key: value
            for key, value in result.items()
            if key != "report"
        }
        for name, result in results.items()
    }

    metrics["feature_importance"] = fi

    metrics_path = ARTIFACTS_DIR / "metrics.json"

    with open(
        metrics_path,
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            metrics,
            file,
            indent=2,
        )

    print(f"Metrics saved -> {metrics_path}")

    return results


if __name__ == "__main__":
    train_and_evaluate()