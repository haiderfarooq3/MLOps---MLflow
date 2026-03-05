# Graded Activity 4 - MLflow Experiment Tracking Report
## Breast Cancer Wisconsin Dataset: Logistic Regression vs Random Forest

### 1. Objective
Compare the performance of Logistic Regression and Random Forest classifiers on the Breast Cancer Wisconsin dataset (569 samples, 30 numeric features) using MLflow for experiment tracking. Each model was trained 3 times with different hyperparameters to observe the effect of tuning.

### 2. Dataset Overview
- **Source:** `sklearn.datasets.load_breast_cancer` (UCI ML Breast Cancer Wisconsin)
- **Samples:** 569 (357 benign, 212 malignant)
- **Features:** 30 numeric features describing tumor characteristics (radius, texture, perimeter, area, smoothness, compactness, concavity, symmetry, fractal dimension — each with mean, standard error, and worst values)
- **Target:** Diagnosis (0 = malignant, 1 = benign)
- **Split:** 80% training (455 samples), 20% testing (114 samples), random_state=42

### 3. Experiment Setup
Feature scaling (StandardScaler) was applied to normalize the 30 features for Logistic Regression, as it uses gradient-based optimization. Random Forest was trained on unscaled features since tree-based models are scale-invariant. All 6 runs were logged via MLflow with their parameters, metrics, and serialized model artifacts under the experiment "Breast_Cancer_Experiment".

### 4. Results

#### Logistic Regression (3 Runs)

| Run Name         | Solver    | C    | max_iter | Accuracy | Precision | Recall | F1-Score |
|------------------|-----------|------|----------|----------|-----------|--------|----------|
| LR_lbfgs_C1      | lbfgs     | 1.0  | 1000     | 0.974    | 0.972     | 0.986  | 0.979    |
| LR_liblinear_C0.5| liblinear | 0.5  | 500      | **0.982**| **0.986** | **0.986**| **0.986**|
| LR_lbfgs_C10     | lbfgs     | 10.0 | 2000     | 0.974    | 0.986     | 0.972  | 0.979    |

#### Random Forest (3 Runs)

| Run Name          | n_estimators | max_depth | Accuracy | Precision | Recall | F1-Score |
|-------------------|-------------|-----------|----------|-----------|--------|----------|
| RF_n100_noDepth   | 100         | None      | 0.965    | 0.959     | 0.986  | 0.972    |
| RF_n200_depth10   | 200         | 10        | 0.965    | 0.959     | 0.986  | 0.972    |
| RF_n50_depth5     | 50          | 5         | 0.965    | 0.959     | 0.986  | 0.972    |

### 5. Analysis: Which Model Performed Better and Why

**Logistic Regression performed better overall.** Its best run (LR_liblinear_C0.5) achieved 98.2% accuracy, compared to 96.5% for all three Random Forest runs. Across all metrics — accuracy, precision, recall, and F1-score — Logistic Regression consistently outperformed Random Forest.

**Key observations:**
- **Logistic Regression was sensitive to hyperparameters:** Changing the solver from lbfgs to liblinear and reducing regularization strength (C=0.5) improved accuracy from 97.4% to 98.2%. The liblinear solver with moderate regularization found the best decision boundary.
- **Random Forest was stable but plateaued:** All three RF runs produced identical metrics (96.5% accuracy) despite varying n_estimators (50, 100, 200) and max_depth (5, 10, None). This suggests the dataset's structure is well-captured even by a small ensemble, and adding more trees or depth provides no additional benefit.
- **Why Logistic Regression won:** The Breast Cancer Wisconsin dataset has well-separated, linearly distinguishable classes. Logistic Regression excels in such scenarios because it directly models the linear decision boundary. With proper feature scaling, it converges effectively to the optimal hyperplane.
- **Random Forest's ensemble approach** introduces slight variance through bagging and random feature selection. On this relatively clean, linearly-separable dataset, this added complexity does not translate to better performance.

### 6. Insights from MLflow Experiment Tracking

- **Hyperparameter impact visibility:** By logging 3 runs per model with different configurations, MLflow made it easy to see that Logistic Regression benefits from tuning (C and solver matter), while Random Forest was robust but capped in performance on this dataset.
- **Reproducibility:** MLflow logged all hyperparameters (solver, C, max_iter, n_estimators, max_depth, random_state), making each of the 6 experiments fully reproducible.
- **Side-by-side comparison:** The MLflow UI's parallel coordinates plot and comparison table allowed instant visual identification of the best run (LR_liblinear_C0.5) across all 6 experiments.
- **Model versioning:** All 6 trained models were serialized and stored as MLflow artifacts, enabling easy deployment of the best model without retraining.
- **Metric tracking:** Logging multiple metrics (accuracy, precision, recall, F1) rather than just accuracy provides a holistic view — critical in medical diagnosis where false negatives (missed malignant tumors) have severe consequences.

### 7. Conclusion
Logistic Regression is the better model for this dataset, achieving a best accuracy of 98.2% (LR_liblinear_C0.5) compared to 96.5% for Random Forest. The experiment also demonstrated that hyperparameter tuning has a meaningful impact on Logistic Regression but minimal effect on Random Forest for this dataset. MLflow proved invaluable for systematically tracking, comparing, and reproducing all 6 experimental runs.
