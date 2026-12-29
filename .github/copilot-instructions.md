# Copilot instructions

## Repository purpose

This repository contains a local Streamlit demo for binary machine-failure prediction using the AI4I 2020 Predictive Maintenance dataset. The application is not a safety-critical system or a separate frontend/backend deployment.

## Environment and commands

The project is Windows-oriented and has a Python virtual environment at `.venv`.

```powershell
# From the repository root
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

The app uses `http://127.0.0.1:8501/` when run locally.

There is no project test runner, pytest configuration, linter configuration, build system, or project-level test suite in the repository. A focused model validation is to retrain and inspect the emitted test metrics:

```powershell
python train_model.py
```

For the Streamlit UI, start the app and manually verify the form and prediction output. A browser check that returns HTTP success is:

```powershell
curl.exe --fail --silent --show-error http://127.0.0.1:8501/ -o NUL
```

The report package under `Project_Report/` has additional generation dependencies (`python-docx`, `openpyxl`, `matplotlib`, `seaborn`, `reportlab`) that are not listed in the root `requirements.txt`. Install them separately before rebuilding the report:

```powershell
python -m pip install python-docx openpyxl matplotlib seaborn reportlab
python Project_Report\generate_report.py
```

## Architecture

- `train_model.py` is the only model training entry point. It reads the 10,000-row dataset from `dataset/ai4i+2020+predictive+maintenance+dataset/ai4i2020.csv`, performs a stratified 80/20 split, trains a scikit-learn pipeline, prints test metrics, and writes `models/machine_failure_model.joblib`.
- `app.py` is the complete web application. Streamlit loads the CSV and model bundle directly from disk and renders the summary, input form, chart, and prediction result.
- The root `ai4i2020.csv` is a second copy of the dataset, but the application and training script explicitly use the copy inside `dataset/ai4i+2020+predictive+maintenance+dataset/`.
- `models/machine_failure_model.joblib` contains a dictionary with `model`, `feature_columns`, and `target_column`.
- `notebooks/` is currently empty of project notebooks. Do not assume notebook analysis is part of the runtime.
- There is no database, REST API, authentication, account system, or prediction-history implementation.

The runtime prediction flow is:

1. `app.py` loads the dataset and joblib bundle.
2. The user submits product type, air temperature, process temperature, rotational speed, torque, and tool wear.
3. Streamlit builds a one-row pandas `DataFrame` using the exact `feature_columns` stored in the model bundle.
4. The pipeline one-hot encodes `Type`, passes numeric columns through, and uses `RandomForestClassifier` to produce `predict_proba` and `predict` results.
5. The app locates class `1` in `model.classes_` before selecting the failure probability.

## Model and dataset conventions

- The target column is exactly `Machine failure`; normal is `0` and failure is `1`.
- The only categorical model feature is `Type`; its values are `L`, `M`, and `H`.
- The numeric features are `Air temperature [K]`, `Process temperature [K]`, `Rotational speed [rpm]`, `Torque [Nm]`, and `Tool wear [min]`.
- The pipeline feature order is categorical feature first, followed by the numeric features in that exact order. Keep the UI DataFrame column order aligned with `feature_columns`.
- Do not add the TWF, HDF, PWF, OSF, or RNF failure-reason columns as model inputs. They are excluded to prevent target leakage.
- Preserve `random_state=42`, stratified splitting, and the 300-tree balanced Random Forest configuration unless a model change is intentionally requested and re-evaluated.
- After retraining, only replace `models/machine_failure_model.joblib` through `train_model.py`; the app must continue receiving a bundle with the three documented keys.

## Streamlit conventions

- Use `@st.cache_resource` for the serialized model and `@st.cache_data` for the CSV dataset.
- Keep file paths resolved relative to `PROJECT_ROOT`; do not use working-directory-relative paths.
- The UI enforces input bounds in `st.number_input`; do not bypass those bounds by constructing values outside the same limits unless changing the UI contract.
- Prediction output is informational only and must retain the demo/safety-critical disclaimer.
- Streamlit reruns the script for interactions, so avoid mutable process state or operations that do not belong inside cached functions or the submitted form branch.

## Repository maintenance

- Update `README.md` when setup or runtime behavior changes.
- Keep `train_model.py` and `app.py` feature lists synchronized. The training script is the source of the canonical feature and target names.
- The report package is a generated evidence deliverable, not part of the runtime dependency set. Its existing report script should be used rather than hand-editing generated DOCX/PDF outputs.
