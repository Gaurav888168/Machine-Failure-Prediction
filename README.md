# Machine Failure Prediction

An interactive Streamlit demo that estimates machine failure risk from sensor
readings using the AI4I 2020 Predictive Maintenance dataset and a
scikit-learn classification pipeline.

> **Demo only:** Predictions are informational and are not validated for
> operational, maintenance, or safety-critical decisions.


## What’s in the demo

- Explore the dataset’s recorded failure counts and sample rows.
- Enter product type, air and process temperature, rotational speed, torque,
  and tool wear to get a model prediction and estimated failure probability.
- Train and evaluate the model with a reproducible, stratified train/test split.
- Keep failure-reason columns out of model inputs to avoid target leakage.

## Project layout

```text
Machine-Failure-Prediction/
├── .github/
│   └── copilot-instructions.md
├── .vscode/
│   └── mcp.json
├── dataset/
│   └── ai4i+2020+predictive+maintenance+dataset/
│       └── ai4i2020.csv
├── models/
│   └── machine_failure_model.joblib
├── Project_Report/
│   ├── Diagrams/
│   ├── Model_Evaluation/
│   ├── Screenshots/
│   ├── Evidence_Index.xlsx
│   ├── Execution_Log.txt
│   ├── README.md
│   ├── Test_Cases.xlsx
│   └── generate_report.py
├── app.py
├── train_model.py
├── requirements.txt
├── .gitignore
└── README.md
```

The app and training script load the dataset from the nested `dataset/`
directory and the model bundle from `models/`. The project report, diagrams,
evaluation charts, and screenshots are grouped under `Project_Report/`.

## Requirements

- Python
- Windows PowerShell (commands below use the project’s Windows-oriented setup)

Install the runtime dependencies from the project root:

```powershell
python -m pip install -r requirements.txt
```

## Train the model

```powershell
python train_model.py
```

Training reads the AI4I CSV, performs an 80/20 stratified split, prints test
metrics, and saves the fitted pipeline to
`models/machine_failure_model.joblib`. The model uses `Type` and five numeric
sensor features. It excludes `TWF`, `HDF`, `PWF`, `OSF`, and `RNF`.

## Run the Streamlit app

```powershell
python -m streamlit run app.py
```

Open [http://127.0.0.1:8501](http://127.0.0.1:8501) if it does not open
automatically. The app expects the dataset and trained model at the paths
shown in the project layout. If the model file is missing, run the training
step first.

## Rebuild the report

The report generator is optional and has additional dependencies not included
in the runtime requirements:

```powershell
python -m pip install python-docx openpyxl matplotlib seaborn reportlab
python Project_Report\generate_report.py
```

## Model and data notes

- Target: `Machine failure` (`0` = no failure, `1` = failure).
- Categorical input: `Type` (`L`, `M`, or `H`).
- Numeric inputs: air temperature, process temperature, rotational speed,
  torque, and tool wear.
- The training pipeline uses one-hot encoding and a balanced
  `RandomForestClassifier`.
- This repository is a local demo; it does not provide an API, database,
  authentication, or prediction history.
