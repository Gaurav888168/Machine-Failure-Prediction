# Machine Failure Prediction - Project Report Package

## Contents
- `Machine_Failure_Prediction_Project_Report.docx`
- `Machine_Failure_Prediction_Project_Report.pdf`
- `Screenshots/`
- `Diagrams/`
- `Model_Evaluation/`
- `Test_Cases.xlsx`
- `Evidence_Index.xlsx`
- `Execution_Log.txt`

## Run the application
```powershell
Set-Location "D:\Machine-Failure-Prediction"
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Open http://127.0.0.1:8501/.

## Rebuild this evidence package
```powershell
.\.venv\Scripts\python.exe Project_Report\generate_report.py
```

This package documents the implemented application and does not claim additional database,
authentication, prediction-history, or operational-safety features.
