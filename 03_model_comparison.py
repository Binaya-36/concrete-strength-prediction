
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t

from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)
from sklearn.model_selection import (
    GridSearchCV,
    KFold,
    RandomizedSearchCV,
    cross_validate,
    train_test_split
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler

from manual_gradient_descent import ManualGradientDescent


BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "Concrete_Cleaned.csv"

RANDOM_STATE = 42
N_SPLITS = 5

FEATURES = [
    "Cement",
    "Blast_Furnace_Slag",
    "Fly_Ash",
    "Water",
    "Superplasticizer",
    "Coarse_Aggregate",
    "Fine_Aggregate",
    "Age"
]

TARGET = "Concrete_Strength"


def confidence_interval(values, confidence=0.95):
    """Calculate an approximate confidence interval for CV scores."""

    values = np.asarray(values, dtype=float)
    mean = np.mean(values)

    if len(values) < 2:
        return mean, mean

    standard_error = np.std(values, ddof=1) / np.sqrt(len(values))

    margin = (
        t.ppf((1 + confidence) / 2, df=len(values) - 1)
        * standard_error
    )

    return mean - margin, mean + margin


def evaluate_predictions(y_true, y_pred):
    """Calculate regression evaluation metrics."""

    return {
        "MAE": mean_absolute_error(y_true, y_pred),
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "R2": r2_score(y_true, y_pred)
    }


def bootstrap_test_intervals(y_true, y_pred, repeats=1000):
    """Calculate approximate 95% bootstrap intervals on test predictions."""

    rng = np.random.default_rng(RANDOM_STATE)

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    n = len(y_true)

    scores = {
        "MAE": [],
        "RMSE": [],
        "R2": []
    }

    for _ in range(repeats):

        indices = rng.integers(0, n, size=n)

        actual = y_true[indices]
        predicted = y_pred[indices]

        scores["MAE"].append(
            mean_absolute_error(actual, predicted)
        )

        scores["RMSE"].append(
            np.sqrt(mean_squared_error(actual, predicted))
        )

        if np.var(actual) > 0:
            scores["R2"].append(
                r2_score(actual, predicted)
            )

    intervals = {}

    for metric, values in scores.items():
        intervals[metric] = tuple(
            np.percentile(values, [2.5, 97.5])
        )

    return intervals


def main():

    # --------------------------------------------------
    # 1. LOAD DATASET
    # --------------------------------------------------

    if not DATA_FILE.exists():
        raise FileNotFoundError(
            "Concrete_Cleaned.csv was not found. "
            "Run 01_prepare_data.py first."
        )

    df = pd.read_csv(DATA_FILE)

    if df.shape[1] != 9:
        raise ValueError(
            "The cleaned dataset must contain 8 input features "
            "and 1 target column."
        )

    df.columns = FEATURES + [TARGET]
    df = df.dropna().copy()

    X = df[FEATURES]
    y = df[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    cv = KFold(
        n_splits=N_SPLITS,
        shuffle=True,
        random_state=RANDOM_STATE
    )

    print("\nDATASET INFORMATION")
    print("-------------------")
    print("Total rows:", len(df))
    print("Training rows:", len(X_train))
    print("Testing rows:", len(X_test))
    print("Input features:", len(FEATURES))

    # --------------------------------------------------
    # 2. MODEL 1: POLYNOMIAL REGRESSION + MANUAL GD
    # --------------------------------------------------

    polynomial_pipeline = Pipeline([
        ("input_scaler", StandardScaler()),
        ("polynomial", PolynomialFeatures(include_bias=False)),
        ("polynomial_scaler", StandardScaler()),
        ("gradient_descent", ManualGradientDescent())
    ])

    polynomial_grid = {
        "polynomial__degree": [2, 3],
        "gradient_descent__learning_rate": [0.001, 0.01, 0.05],
        "gradient_descent__epochs": [5000, 10000, 15000]
    }

    polynomial_search = GridSearchCV(
        estimator=polynomial_pipeline,
        param_grid=polynomial_grid,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        n_jobs=1,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    print("\nTUNING MODEL 1")
    print("Polynomial Regression with Manual Gradient Descent")

    polynomial_search.fit(X_train, y_train)

    print("Best parameters:", polynomial_search.best_params_)
    print(
        "Best CV RMSE:",
        round(-polynomial_search.best_score_, 4)
    )

    gd_model = (
        polynomial_search.best_estimator_
        .named_steps["gradient_descent"]
    )

    epochs_used = getattr(gd_model, "n_iter_", "Not recorded")

    print("Gradient Descent epochs used:", epochs_used)

    # --------------------------------------------------
    # 3. MODEL 2: GRADIENT BOOSTING
    # --------------------------------------------------

    boosting_model = HistGradientBoostingRegressor(
        random_state=RANDOM_STATE
    )

    boosting_pipeline = Pipeline([
        ("model", boosting_model)
    ])

    boosting_parameters = {
        "model__learning_rate": [0.03, 0.05, 0.08, 0.1],
        "model__max_iter": [100, 200, 300, 400],
        "model__max_leaf_nodes": [7, 15, 25, 31],
        "model__l2_regularization": [0.0, 0.1, 1.0, 5.0],
        "model__min_samples_leaf": [10, 15, 20, 25]
    }

    boosting_search = RandomizedSearchCV(
        estimator=boosting_pipeline,
        param_distributions=boosting_parameters,
        n_iter=25,
        scoring="neg_root_mean_squared_error",
        cv=cv,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        refit=True,
        return_train_score=True,
        error_score="raise"
    )

    print("\nTUNING MODEL 2")
    print("Gradient Boosting Regression")

    boosting_search.fit(X_train, y_train)

    print("Best parameters:", boosting_search.best_params_)
    print(
        "Best CV RMSE:",
        round(-boosting_search.best_score_, 4)
    )

    # --------------------------------------------------
    # 4. BASELINE: LINEAR REGRESSION
    # --------------------------------------------------

    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LinearRegression())
    ])

    baseline_scores = cross_validate(
        baseline,
        X_train,
        y_train,
        cv=cv,
        scoring={
            "MAE": "neg_mean_absolute_error",
            "RMSE": "neg_root_mean_squared_error",
            "R2": "r2"
        },
        n_jobs=-1
    )

    baseline.fit(X_train, y_train)

    baseline_predictions = baseline.predict(X_test)

    # --------------------------------------------------
    # 5. CROSS-VALIDATION COMPARISON
    # --------------------------------------------------

    searches = {
        "Polynomial Regression + Manual GD": polynomial_search,
        "Gradient Boosting Regression": boosting_search
    }

    comparison_rows = []
    fold_rows = []

    for model_name, search in searches.items():

        results = search.cv_results_
        best_index = search.best_index_

        fold_rmse = np.array([
            -results[f"split{i}_test_score"][best_index]
            for i in range(N_SPLITS)
        ])

        lower, upper = confidence_interval(fold_rmse)

        comparison_rows.append({
            "Model": model_name,
            "Mean CV RMSE": fold_rmse.mean(),
            "CV RMSE 95% CI Lower": lower,
            "CV RMSE 95% CI Upper": upper,
            "CV RMSE Std": fold_rmse.std(ddof=1),
            "Best CV RMSE": -search.best_score_
        })

        for fold_number, score in enumerate(fold_rmse, start=1):
            fold_rows.append({
                "Model": model_name,
                "Fold": fold_number,
                "RMSE": score
            })

    baseline_rmse = -baseline_scores["test_RMSE"]

    lower, upper = confidence_interval(baseline_rmse)

    comparison_rows.append({
        "Model": "Linear Regression (Baseline)",
        "Mean CV RMSE": baseline_rmse.mean(),
        "CV RMSE 95% CI Lower": lower,
        "CV RMSE 95% CI Upper": upper,
        "CV RMSE Std": baseline_rmse.std(ddof=1),
        "Best CV RMSE": np.nan
    })

    for fold_number, score in enumerate(baseline_rmse, start=1):
        fold_rows.append({
            "Model": "Linear Regression (Baseline)",
            "Fold": fold_number,
            "RMSE": score
        })

    comparison = pd.DataFrame(comparison_rows)

    comparison = comparison.sort_values(
        "Mean CV RMSE"
    )

    comparison.to_csv(
        BASE_DIR / "Model_Comparison_CV.csv",
        index=False
    )

    pd.DataFrame(fold_rows).to_csv(
        BASE_DIR / "CV_Fold_Results.csv",
        index=False
    )

    print("\nCROSS-VALIDATION COMPARISON")
    print("(Lower RMSE is better)")
    print(comparison.round(4).to_string(index=False))

    # --------------------------------------------------
    # 6. SELECT BEST MAIN MODEL USING CV RMSE
    # --------------------------------------------------

    main_comparison = comparison[
        comparison["Model"].isin(searches.keys())
    ]

    winner_name = main_comparison.iloc[0]["Model"]
    winner_search = searches[winner_name]
    best_model = winner_search.best_estimator_

    print("\nSELECTED MODEL:", winner_name)

    # --------------------------------------------------
    # 7. FINAL TEST EVALUATION
    # --------------------------------------------------

    test_rows = []

    prediction_store = {}

    for model_name, search in searches.items():

        predictions = search.best_estimator_.predict(X_test)

        prediction_store[model_name] = predictions

        metrics = evaluate_predictions(y_test, predictions)

        test_rows.append({
            "Model": model_name,
            **metrics
        })

    test_rows.append({
        "Model": "Linear Regression (Baseline)",
        **evaluate_predictions(y_test, baseline_predictions)
    })

    test_table = pd.DataFrame(test_rows)

    test_table = test_table.sort_values("RMSE")

    test_table.to_csv(
        BASE_DIR / "Final_Test_Results.csv",
        index=False
    )

    print("\nFINAL TEST SET COMPARISON")
    print(test_table.round(4).to_string(index=False))

    # --------------------------------------------------
    # 8. WINNER TEST RESULTS AND CONFIDENCE INTERVALS
    # --------------------------------------------------

    test_predictions = best_model.predict(X_test)

    test_metrics = evaluate_predictions(
        y_test,
        test_predictions
    )

    test_intervals = bootstrap_test_intervals(
        y_test,
        test_predictions
    )

    print("\nBEST MODEL TEST RESULTS")
    print("Selected model:", winner_name)

    for metric, value in test_metrics.items():

        lower, upper = test_intervals[metric]

        print(
            f"{metric}: {value:.4f} "
            f"| 95% Bootstrap CI: [{lower:.4f}, {upper:.4f}]"
        )

    # --------------------------------------------------
    # 9. SAVE BEST MODEL
    # --------------------------------------------------

    bundle = {
        "model": best_model,
        "model_name": winner_name,
        "features": FEATURES,
        "target": TARGET,
        "random_state": RANDOM_STATE
    }

    joblib.dump(
        bundle,
        BASE_DIR / "best_concrete_model.pkl"
    )

    print("\nSaved best_concrete_model.pkl")

    # --------------------------------------------------
    # 10. SAVE TUNING RESULTS
    # --------------------------------------------------

    pd.DataFrame(
        polynomial_search.cv_results_
    ).to_csv(
        BASE_DIR / "Polynomial_GD_Tuning_Results.csv",
        index=False
    )

    pd.DataFrame(
        boosting_search.cv_results_
    ).to_csv(
        BASE_DIR / "Gradient_Boosting_Tuning_Results.csv",
        index=False
    )

    # --------------------------------------------------
    # 11. ACTUAL VS PREDICTED GRAPH
    # --------------------------------------------------

    plt.figure(figsize=(7, 5))

    plt.scatter(
        y_test,
        test_predictions,
        alpha=0.7
    )

    lower = min(
        float(y_test.min()),
        float(np.min(test_predictions))
    )

    upper = max(
        float(y_test.max()),
        float(np.max(test_predictions))
    )

    plt.plot(
        [lower, upper],
        [lower, upper],
        "--"
    )

    plt.xlabel("Actual Concrete Strength (MPa)")
    plt.ylabel("Predicted Concrete Strength (MPa)")
    plt.title(f"Actual vs Predicted: {winner_name}")

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "Actual_vs_Predicted.png",
        dpi=300
    )

    plt.show()

    # --------------------------------------------------
    # 12. RESIDUAL PLOT
    # --------------------------------------------------

    residuals = (
        np.asarray(y_test) -
        np.asarray(test_predictions)
    )

    plt.figure(figsize=(7, 5))

    plt.scatter(
        test_predictions,
        residuals,
        alpha=0.7
    )

    plt.axhline(0, linestyle="--")

    plt.xlabel("Predicted Concrete Strength (MPa)")
    plt.ylabel("Residual (MPa)")
    plt.title("Residual Plot of Selected Model")

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "Residual_Plot.png",
        dpi=300
    )

    plt.show()

    # --------------------------------------------------
    # 13. RESIDUAL DISTRIBUTION
    # --------------------------------------------------

    plt.figure(figsize=(7, 5))

    plt.hist(
        residuals,
        bins=20,
        edgecolor="black"
    )

    plt.xlabel("Residual (MPa)")
    plt.ylabel("Frequency")
    plt.title("Residual Distribution of Selected Model")

    plt.tight_layout()

    plt.savefig(
        BASE_DIR / "Residual_Distribution.png",
        dpi=300
    )

    plt.show()

    # --------------------------------------------------
    # 14. GRADIENT DESCENT LEARNING CURVE
    # --------------------------------------------------

    gd_model = (
        polynomial_search.best_estimator_
        .named_steps["gradient_descent"]
    )

    if hasattr(gd_model, "loss_history_"):

        plt.figure(figsize=(7, 5))

        plt.plot(gd_model.loss_history_)

        plt.xlabel("Epoch")
        plt.ylabel("Training Mean Squared Error")

        plt.title(
            "Polynomial Regression: Gradient Descent Learning Curve"
        )

        plt.tight_layout()

        plt.savefig(
            BASE_DIR / "Gradient_Descent_Learning_Curve.png",
            dpi=300
        )

        plt.show()

    else:
        print(
            "Gradient Descent learning curve unavailable: "
            "loss_history_ was not recorded."
        )

    print("\nPROJECT OUTPUT FILES SAVED")
    print("--------------------------")
    print("Model_Comparison_CV.csv")
    print("CV_Fold_Results.csv")
    print("Final_Test_Results.csv")
    print("Polynomial_GD_Tuning_Results.csv")
    print("Gradient_Boosting_Tuning_Results.csv")
    print("best_concrete_model.pkl")
    print("Evaluation graphs")

    print("\nModel comparison completed successfully.")


if __name__ == "__main__":
    main()
