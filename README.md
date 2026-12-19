# Concrete Compressive Strength Prediction

This project predicts the compressive strength of concrete (in MPa) from its mixture and age.
It uses the UCI Concrete Compressive Strength dataset: 1,030 original rows, 1,005 after removing
exact duplicate rows, 8 input features and 1 target.

**Inputs:** Cement, Blast Furnace Slag, Fly Ash, Water, Superplasticizer, Coarse Aggregate,
Fine Aggregate (all in kg/m3) and Age (days).
**Target:** Concrete compressive strength (MPa).

## Models

| Role | Model | How it is trained |
|---|---|---|
| Baseline | Multiple linear regression | scikit-learn `LinearRegression` (least squares) |
| Model 1 | Polynomial regression (degree 2 or 3, chosen by tuning) | Our own batch gradient descent (`manual_gradient_descent.py`) |
| Model 2 | Gradient boosting regression | scikit-learn `HistGradientBoostingRegressor` |

All inputs are standardised. For Model 1, the polynomial features are standardised again before
gradient descent starts.

## How the models are compared

1. The data is split 80% training / 20% testing (`random_state=42`).
2. Both main models are tuned on the training data only, with the same 5-fold cross-validation.
   - Model 1: grid search over polynomial degree (2, 3), learning rate (0.001, 0.01, 0.05)
     and number of epochs (5,000, 10,000, 15,000).
   - Model 2: randomized search (25 settings) over learning rate, number of iterations,
     leaf size, number of leaf nodes and L2 regularization.
3. The better main model is selected by **cross-validation RMSE**. The test set is not used for
   tuning or for choosing the model.
4. All models are then evaluated once on the untouched test set (MAE, RMSE and R2).
5. For the selected model, 95% bootstrap intervals of the test metrics are printed in the terminal.

## Files

| File | What it does |
|---|---|
| `01_prepare_data.py` | Reads `Concrete_Data.xls`, checks it, removes exact duplicates, saves `Concrete_Cleaned.csv` |
| `02_eda.py` | Creates the exploratory plots (histograms, correlation heatmap, scatter plots, box plots) |
| `manual_gradient_descent.py` | Our own batch gradient descent regressor (with optional L2 penalty) |
| `03_model_comparison.py` | Tunes, compares and evaluates the models, saves the results, plots and the best model |
| `04_batch_predict.py` | Predicts strength for many rows stored in a CSV file |
| `05_streamlit_app.py` | Small web app for single predictions |
| `requirements.txt` | Python packages needed |

## Setup and run order

Run these commands in the terminal, inside the project folder:

```
python -m pip install -r requirements.txt
python 01_prepare_data.py
python 02_eda.py
python 03_model_comparison.py
```

`03_model_comparison.py` can take several minutes. Do not stop it unless an error appears.

Optional:

```
python 04_batch_predict.py my_mixtures.csv
python -m streamlit run 05_streamlit_app.py
```

The CSV for `04_batch_predict.py` must contain these exact columns:
`Cement, Blast_Furnace_Slag, Fly_Ash, Water, Superplasticizer, Coarse_Aggregate, Fine_Aggregate, Age`

## Output files (created by `03_model_comparison.py`)

| File | Content |
|---|---|
| `Model_Comparison_CV.csv` | Cross-validation RMSE (mean, standard deviation, approximate 95% interval) for each model |
| `CV_Fold_Results.csv` | RMSE of each of the 5 validation folds |
| `Final_Test_Results.csv` | MAE, RMSE and R2 of each model on the test set |
| `Polynomial_GD_Tuning_Results.csv` | Every setting tried for Model 1, with train and validation scores |
| `Gradient_Boosting_Tuning_Results.csv` | Every setting tried for Model 2, with train and validation scores |
| `best_concrete_model.pkl` | The selected model, saved as a dictionary (`model`, `model_name`, `features`, `target`) |
| `Actual_vs_Predicted.png`, `Residual_Plot.png`, `Residual_Distribution.png` | Evaluation plots for the selected model |
| `Gradient_Descent_Learning_Curve.png` | Training error of Model 1 over the epochs |

## Checking for overfitting and underfitting

- **Overfitting:** compare training error with validation/test error. The tuning files
  (`Polynomial_GD_Tuning_Results.csv`, `Gradient_Boosting_Tuning_Results.csv`) contain
  `mean_train_score` and `mean_test_score` for each setting. These are negative RMSE values,
  so multiply them by -1. A training error that is much lower than the validation or test error
  is a sign of overfitting. It is a warning sign, not proof by itself.
- **Underfitting:** a model with high error on both training and test data is underfitting.
  The linear regression baseline is the reference for this.

## Notes for the report

- Use only the numbers printed or saved by your own final run.
- Exact duplicate rows were removed as a modelling decision. Do not describe them as data-entry errors.
- Outliers were not removed only because they appear in box plots.
- The confidence intervals are approximate. Cross-validation folds overlap, so they are not
  fully independent samples.
- Limitation: the evaluation uses one random hold-out split of one dataset. Before using the model
  for real engineering decisions, validate it on independent concrete test data and have a qualified
  engineer review the results. The predictions are estimates, not certified test results.
- Results can change slightly with different library versions or hardware.
