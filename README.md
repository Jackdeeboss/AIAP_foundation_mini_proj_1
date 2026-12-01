# AIAP Foundation Mini Project 1

Article shares regression experiments.

## Baseline workflow

Use Python 3.11 and an activated virtual environment. Install dependencies with `python -m pip install -r requirements.txt` (verify the pre-existing statsmodels pin is available in your environment), or install XGBoost into your existing environment with `python -m pip install xgboost`.

Open `notebooks/baseline_modelling.ipynb` in the project environment, run all cells, review the diagnostics, write the interpretation, and save the executed notebook. No results directory or model files are generated. The holdout is reserved for final evaluation after selection.

- `src/config.yaml`: working settings for subsequent experiments.
- `src/baseline_models.yaml`: frozen v1 experiment protocol (including data, features, folds, and six models).
- `src/data_preparation.py`, `src/model_training.py`, `src/model_evaluation.py`: reusable functions.
- Existing EDA notebooks are unchanged. The executed baseline v1 includes all three optional engineered features (12 predictors total).
- `main.py`: intentionally deferred until final model selection.

Baseline v1 results are saved in the executed modelling notebook. The notebook records the configuration, dataset and source hashes, library versions, fold results, diagnostics and data-driven summary.

## Predictive viability (run before tuning)

Open `notebooks/baseline_viability.ipynb` and run all cells before further model optimisation. It compares raw and log target training for the six fixed models and adds fold-trained mean/median dummy references (70 fits total). It reports original-scale RMSE/MAE/R², log-space diagnostics, invalid prediction rates and paired comparisons on identical folds. The provisional screen is not a statistical test or a production acceptance threshold. The original baseline notebooks/configuration are preserved; no held-out scores are computed.

Run synthetic checks from the repository root: `python -m unittest discover -s tests -p "test_viability.py"`.
