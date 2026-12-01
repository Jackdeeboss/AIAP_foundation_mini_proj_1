# AIAP Foundation Mini Project 1

Article shares regression experiments.

## Baseline workflow

Use Python 3.11 and an activated virtual environment. Install dependencies with `python -m pip install -r requirements.txt` (verify the pre-existing statsmodels pin is available in your environment), or install XGBoost into your existing environment with `python -m pip install xgboost`.

Open `notebooks/baseline_modelling.ipynb` in the project environment, run all cells, review the diagnostics, write the interpretation, and save the executed notebook. No results directory or model files are generated. The holdout is reserved for final selection.

- `src/config.yaml`: working settings for subsequent experiments.
- `src/baseline_models.yaml`: frozen v1 experiment protocol (including data, features, folds, and six models).
- `src/data_preparation.py`, `src/model_training.py`, `src/model_evaluation.py`: reusable functions.
- Existing EDA notebooks are unchanged. Optional engineered features are deliberately excluded from baseline v1 and can be tested later.
- `main.py`: intentionally deferred until final model selection.

Baseline numerical results are pending execution on the actual dataset. The notebook records the configuration, dataset and source hashes, library versions, fold results, diagnostics and data-driven summary.
