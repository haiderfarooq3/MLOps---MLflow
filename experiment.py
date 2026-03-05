"""
Breast Cancer Wisconsin - MLflow Experiment Tracking
Graded Activity 4: Comparing Logistic Regression vs Random Forest
"""

import mlflow
import mlflow.sklearn
import pandas as pd
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler

# ── Step 2: Load Dataset ──────────────────────────────────────────────
data = load_breast_cancer()
X = pd.DataFrame(data.data, columns=data.feature_names)
y = pd.Series(data.target, name="target")

print(f"Dataset shape: {X.shape}")
print(f"Classes: 0=malignant, 1=benign")
print(f"Class distribution:\n{y.value_counts()}\n")

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Scale features (important for Logistic Regression convergence)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ── Step 3: Define MLflow Experiment ──────────────────────────────────
mlflow.set_experiment("Breast_Cancer_Experiment")


def log_metrics(y_true, y_pred):
    """Compute and log classification metrics."""
    metrics = {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred),
        "recall": recall_score(y_true, y_pred),
        "f1_score": f1_score(y_true, y_pred),
    }
    for name, value in metrics.items():
        mlflow.log_metric(name, value)
    return metrics


# ── Step 4: Train Models and Log Experiments ──────────────────────────

# === Logistic Regression Runs (3 runs, varying hyperparameters) ===

# LR Run 1: solver=lbfgs, C=1.0, max_iter=1000
with mlflow.start_run(run_name="LR_lbfgs_C1"):
    lr = LogisticRegression(solver="lbfgs", C=1.0, max_iter=1000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("solver", "lbfgs")
    mlflow.log_param("C", 1.0)
    mlflow.log_param("max_iter", 1000)

    m = log_metrics(y_test, y_pred)
    mlflow.sklearn.log_model(lr, "model")
    print(f"LR Run 1 (lbfgs, C=1.0):     accuracy={m['accuracy']:.4f}")

# LR Run 2: solver=liblinear, C=0.5, max_iter=500
with mlflow.start_run(run_name="LR_liblinear_C0.5"):
    lr = LogisticRegression(solver="liblinear", C=0.5, max_iter=500, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("solver", "liblinear")
    mlflow.log_param("C", 0.5)
    mlflow.log_param("max_iter", 500)

    m = log_metrics(y_test, y_pred)
    mlflow.sklearn.log_model(lr, "model")
    print(f"LR Run 2 (liblinear, C=0.5): accuracy={m['accuracy']:.4f}")

# LR Run 3: solver=lbfgs, C=10.0, max_iter=2000
with mlflow.start_run(run_name="LR_lbfgs_C10"):
    lr = LogisticRegression(solver="lbfgs", C=10.0, max_iter=2000, random_state=42)
    lr.fit(X_train_scaled, y_train)
    y_pred = lr.predict(X_test_scaled)

    mlflow.log_param("model", "LogisticRegression")
    mlflow.log_param("solver", "lbfgs")
    mlflow.log_param("C", 10.0)
    mlflow.log_param("max_iter", 2000)

    m = log_metrics(y_test, y_pred)
    mlflow.sklearn.log_model(lr, "model")
    print(f"LR Run 3 (lbfgs, C=10.0):    accuracy={m['accuracy']:.4f}")

# === Random Forest Runs (3 runs, varying hyperparameters) ===

# RF Run 1: n_estimators=100, max_depth=None
with mlflow.start_run(run_name="RF_n100_noDepth"):
    rf = RandomForestClassifier(n_estimators=100, max_depth=None, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 100)
    mlflow.log_param("max_depth", "None")
    mlflow.log_param("random_state", 42)

    m = log_metrics(y_test, y_pred)
    mlflow.sklearn.log_model(rf, "model")
    print(f"\nRF Run 1 (n=100, depth=None): accuracy={m['accuracy']:.4f}")

# RF Run 2: n_estimators=200, max_depth=10
with mlflow.start_run(run_name="RF_n200_depth10"):
    rf = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 200)
    mlflow.log_param("max_depth", 10)
    mlflow.log_param("random_state", 42)

    m = log_metrics(y_test, y_pred)
    mlflow.sklearn.log_model(rf, "model")
    print(f"RF Run 2 (n=200, depth=10):   accuracy={m['accuracy']:.4f}")

# RF Run 3: n_estimators=50, max_depth=5
with mlflow.start_run(run_name="RF_n50_depth5"):
    rf = RandomForestClassifier(n_estimators=50, max_depth=5, random_state=42)
    rf.fit(X_train, y_train)
    y_pred = rf.predict(X_test)

    mlflow.log_param("model", "RandomForest")
    mlflow.log_param("n_estimators", 50)
    mlflow.log_param("max_depth", 5)
    mlflow.log_param("random_state", 42)

    m = log_metrics(y_test, y_pred)
    mlflow.sklearn.log_model(rf, "model")
    print(f"RF Run 3 (n=50, depth=5):     accuracy={m['accuracy']:.4f}")

# ── Step 5: Compare Models ───────────────────────────────────────────
print("\n" + "=" * 50)
print("All 6 runs complete. Refresh MLflow UI to compare.")
print("MLflow UI: http://127.0.0.1:5000")
