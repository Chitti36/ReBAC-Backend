import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, accuracy_score,
    precision_score, recall_score, f1_score, confusion_matrix
)


def load_data(file_path):
    df = pd.read_csv(file_path)
    df = df.dropna()

    if 'Access' not in df.columns:
        raise ValueError("CSV must contain an 'Access' column (Yes/No) as the label.")

    X = df.drop('Access', axis=1)
    y = df['Access'].apply(lambda x: 1 if str(x).strip().lower() == 'yes' else 0)

    # Ensure all feature columns are numeric
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce').fillna(0).astype(int)

    return X, y, df


def _evaluate(model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]
    return {
        "roc_auc":   round(float(roc_auc_score(y_test, y_prob)), 4),
        "accuracy":  round(float(accuracy_score(y_test, y_pred)), 4),
        "precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
        "recall":    round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
        "f1":        round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
        "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
    }


def _train_decision_tree(X_train, y_train):
    param_grid = {
        'max_depth': [4, 6, 8, 10],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
    }
    grid = GridSearchCV(
        DecisionTreeClassifier(random_state=42),
        param_grid, cv=5, scoring='roc_auc', n_jobs=-1
    )
    grid.fit(X_train, y_train)
    return grid.best_estimator_, {k: int(v) if isinstance(v, (int,)) else v
                                   for k, v in grid.best_params_.items()}


def _train_random_forest(X_train, y_train):
    param_grid = {
        'n_estimators': [50, 100],
        'max_depth': [4, 6, 8],
        'min_samples_split': [2, 5],
    }
    grid = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid, cv=5, scoring='roc_auc', n_jobs=-1
    )
    grid.fit(X_train, y_train)
    return grid.best_estimator_, {k: int(v) if isinstance(v, int) else v
                                   for k, v in grid.best_params_.items()}


def train_all_models(X, y):
    """Train Decision Tree and Random Forest, return best model + full comparison."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    dt, dt_params = _train_decision_tree(X_train, y_train)
    rf, rf_params = _train_random_forest(X_train, y_train)

    dt_metrics = _evaluate(dt, X_test, y_test)
    rf_metrics = _evaluate(rf, X_test, y_test)

    best_name = "Decision Tree" if dt_metrics["roc_auc"] >= rf_metrics["roc_auc"] else "Random Forest"
    best_model = dt if best_name == "Decision Tree" else rf

    return {
        "best_model":      best_model,
        "best_model_name": best_name,
        "features":        X.columns.tolist(),
        "dataset_info": {
            "rows":        int(len(y)),
            "allow_count": int(y.sum()),
            "deny_count":  int((y == 0).sum()),
        },
        "comparison": {
            "Decision Tree":  {**dt_metrics, "best_params": dt_params},
            "Random Forest":  {**rf_metrics, "best_params": rf_params},
        },
    }


def save_model(model, features, path="model/model.joblib"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump({"model": model, "features": features}, path)
