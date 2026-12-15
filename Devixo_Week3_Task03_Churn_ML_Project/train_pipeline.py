"""
Devixo Solutions AI/ML Internship - Week 3 Task 03
End-to-End Machine Learning Project: Telco Customer Churn Prediction
Includes: Data Preparation, Feature Engineering, 4 ML Models, Hyperparameter Tuning,
Cross-Validation, Feature Importance, and Joblib/Pickle Serialization.
"""

import warnings
warnings.filterwarnings("ignore")

import joblib
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-specific customer lifecycle and billing features."""
    data = df.copy()
    data["TenureGroup"] = pd.cut(
        data["tenure"],
        bins=[-1, 12, 24, 48, 72],
        labels=["0-1 Year", "1-2 Years", "2-4 Years", "4-6 Years"]
    ).astype(str)

    service_cols = [
        "PhoneService", "MultipleLines", "OnlineSecurity", "OnlineBackup",
        "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies"
    ]
    data["TotalServices"] = (data[service_cols] == "Yes").sum(axis=1)
    data["AvgMonthlySpend"] = np.where(
        data["tenure"] > 0,
        data["TotalCharges"] / data["tenure"],
        data["MonthlyCharges"]
    )
    data["ChargeRatio"] = data["MonthlyCharges"] / (data["AvgMonthlySpend"] + 1e-5)
    return data


def main():
    # ---------------------------------------------------------
    # PART 1: DATA PREPARATION
    # ---------------------------------------------------------
    df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    # Convert TotalCharges to numeric & handle missing values
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df = df.drop_duplicates().copy()
    df["TotalCharges"] = df["TotalCharges"].fillna(df["TotalCharges"].median())

    if "customerID" in df.columns:
        df.drop(columns=["customerID"], inplace=True)

    # Feature Engineering
    df = engineer_features(df)

    X = df.drop(columns=["Churn"])
    y = (df["Churn"] == "Yes").astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    num_cols = X.select_dtypes(include=["int64", "float64"]).columns.tolist()
    cat_cols = X.select_dtypes(include=["object", "category"]).columns.tolist()

    # Preprocessing & Scaling
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", Pipeline([
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ]), num_cols),
            ("cat", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
            ]), cat_cols)
        ]
    )

    # ---------------------------------------------------------
    # PART 2: MODEL DEVELOPMENT (4+ MODELS)
    # ---------------------------------------------------------
    models = {
        "Decision Tree": DecisionTreeClassifier(random_state=42, max_depth=8),
        "Random Forest": RandomForestClassifier(n_estimators=150, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=150, random_state=42),
        "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=42)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, clf in models.items():
        pipe = Pipeline([
            ("preprocessor", preprocessor),
            ("selector", SelectKBest(score_func=f_classif, k=25)),
            ("classifier", clf)
        ])
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc", n_jobs=-1).mean()
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        print(
            f"{name:24s} | CV AUC: {cv_auc:.4f} | "
            f"Test Acc: {accuracy_score(y_test, y_pred):.4f} | "
            f"F1: {f1_score(y_test, y_pred):.4f} | "
            f"Test AUC: {roc_auc_score(y_test, y_prob):.4f}"
        )

    # ---------------------------------------------------------
    # PART 3: MODEL OPTIMIZATION (GRIDSEARCHCV + FEATURE IMPORTANCE)
    # ---------------------------------------------------------
    gb_pipeline = Pipeline([
        ("preprocessor", preprocessor),
        ("selector", SelectKBest(score_func=f_classif, k=25)),
        ("classifier", GradientBoostingClassifier(random_state=42))
    ])

    param_grid = {
        "selector__k": [20, 25, 30],
        "classifier__n_estimators": [100, 200],
        "classifier__learning_rate": [0.05, 0.1],
        "classifier__max_depth": [3, 4]
    }

    grid = GridSearchCV(gb_pipeline, param_grid, cv=cv, scoring="roc_auc", n_jobs=-1)
    grid.fit(X_train, y_train)
    best_model = grid.best_estimator_

    print("\nBest Hyperparameters:", grid.best_params_)
    print(f"Best 5-Fold CV ROC-AUC: {grid.best_score_:.4f}")

    # ---------------------------------------------------------
    # PART 4: SAVE THE BEST MODEL (JOBLIB & PICKLE)
    # ---------------------------------------------------------
    joblib.dump(best_model, "best_churn_model.joblib")
    with open("best_churn_model.pkl", "wb") as f:
        pickle.dump(best_model, f)
    print("Successfully saved best_churn_model.joblib and best_churn_model.pkl")


if __name__ == "__main__":
    main()
