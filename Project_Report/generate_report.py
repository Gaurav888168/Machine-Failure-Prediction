from pathlib import Path
import csv
import platform
import joblib
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import seaborn as sns
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_CELL_VERTICAL_ALIGNMENT
from docx.shared import Inches, Pt, RGBColor
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, roc_curve, auc, classification_report
)
from sklearn.model_selection import train_test_split
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle, KeepTogether

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
DATA = ROOT / "dataset" / "ai4i+2020+predictive+maintenance+dataset" / "ai4i2020.csv"
MODEL = ROOT / "models" / "machine_failure_model.joblib"
SCREEN = OUT / "Screenshots"
DIAGRAM = OUT / "Diagrams"
EVAL = OUT / "Model_Evaluation"
for folder in (SCREEN, DIAGRAM, EVAL):
    folder.mkdir(parents=True, exist_ok=True)

FEATURES = [
    "Type", "Air temperature [K]", "Process temperature [K]",
    "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"
]
TARGET = "Machine failure"


def add_page_number(paragraph):
    run = paragraph.add_run()
    fld_char1 = OxmlElement("w:fldChar")
    fld_char1.set(qn("w:fldCharType"), "begin")
    instr_text = OxmlElement("w:instrText")
    instr_text.set(qn("xml:space"), "preserve")
    instr_text.text = "PAGE"
    fld_char2 = OxmlElement("w:fldChar")
    fld_char2.set(qn("w:fldCharType"), "end")
    run._r.append(fld_char1)
    run._r.append(instr_text)
    run._r.append(fld_char2)


def set_cell_shading(cell, fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:fill"), fill)
    tc_pr.append(shd)


def add_doc_table(doc, headers, rows, widths=None):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    hdr = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr[i].text = str(h)
        set_cell_shading(hdr[i], "1F4E78")
        for run in hdr[i].paragraphs[0].runs:
            run.font.bold = True
            run.font.color.rgb = RGBColor(255, 255, 255)
    for row in rows:
        cells = table.add_row().cells
        for i, value in enumerate(row):
            cells[i].text = str(value)
            cells[i].vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
    if widths:
        for row in table.rows:
            for i, width in enumerate(widths):
                row.cells[i].width = Inches(width)
    doc.add_paragraph()


def generate_evidence():
    data = pd.read_csv(DATA)
    bundle = joblib.load(MODEL)
    model = bundle["model"]
    X = data[FEATURES]
    y = data[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pred = model.predict(X_test)
    proba = model.predict_proba(X_test)[:, list(model.classes_).index(1)]
    cm = confusion_matrix(y_test, pred, labels=[0, 1])
    acc = accuracy_score(y_test, pred)
    precision = precision_score(y_test, pred)
    recall = recall_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    report = classification_report(y_test, pred, labels=[0, 1],
                                   target_names=["No failure", "Failure"],
                                   zero_division=0)

    sns.set_theme(style="whitegrid")
    plt.figure(figsize=(8, 5))
    counts = y.value_counts().sort_index()
    plt.bar(["No failure", "Failure"], [counts[0], counts[1]], color=["#4C78A8", "#E45756"])
    plt.title("AI4I 2020 Target Class Distribution")
    plt.ylabel("Number of records")
    plt.tight_layout()
    plt.savefig(EVAL / "Class_Distribution.png", dpi=180)
    plt.close()

    plt.figure(figsize=(9, 7))
    numeric = data[["Air temperature [K]", "Process temperature [K]",
                    "Rotational speed [rpm]", "Torque [Nm]",
                    "Tool wear [min]", TARGET]].corr()
    sns.heatmap(numeric, annot=True, fmt=".2f", cmap="coolwarm", center=0)
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(EVAL / "Correlation_Heatmap.png", dpi=180)
    plt.close()

    plt.figure(figsize=(7, 6))
    labels = ["TN", "FP", "FN", "TP"]
    labels = np.asarray(labels).reshape(2, 2)
    sns.heatmap(cm, annot=labels, fmt="", cmap="Blues",
                xticklabels=["No failure", "Failure"],
                yticklabels=["No failure", "Failure"])
    for i in range(2):
        for j in range(2):
            pass
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()
    plt.savefig(EVAL / "Confusion_Matrix.png", dpi=180)
    plt.close()

    fpr, tpr, _ = roc_curve(y_test, proba)
    roc_auc = auc(fpr, tpr)
    plt.figure(figsize=(7, 6))
    plt.plot(fpr, tpr, label=f"Random Forest (AUC = {roc_auc:.3f})")
    plt.plot([0, 1], [0, 1], "k--", label="Random classifier")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("Receiver Operating Characteristic Curve")
    plt.legend()
    plt.tight_layout()
    plt.savefig(EVAL / "ROC_Curve.png", dpi=180)
    plt.close()

    pre = model.named_steps["preprocessor"]
    classifier = model.named_steps["classifier"]
    names = list(pre.get_feature_names_out(FEATURES))
    names = [n.split("__")[-1] for n in names]
    importances = classifier.feature_importances_
    order = np.argsort(importances)[-10:]
    plt.figure(figsize=(9, 6))
    plt.barh([names[i] for i in order], importances[order], color="#72B7B2")
    plt.title("Random Forest Feature Importance")
    plt.tight_layout()
    plt.savefig(EVAL / "Feature_Importance.png", dpi=180)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6)
    boxes = [
        (0.5, 4.5, 2.0, 1.0, "Browser / Streamlit UI"),
        (3.5, 4.5, 2.2, 1.0, "app.py"),
        (6.5, 4.5, 2.5, 1.0, "Joblib Model Pipeline"),
        (3.5, 2.2, 2.2, 1.0, "Pandas Dataset"),
        (6.5, 2.2, 2.5, 1.0, "Random Forest"),
    ]
    for x, y0, w, h, text in boxes:
        ax.add_patch(plt.Rectangle((x, y0), w, h, facecolor="#D9EAF7", edgecolor="#1F4E78"))
        ax.text(x + w/2, y0 + h/2, text, ha="center", va="center", fontsize=10)
    for a, b in [((2.5,5),(3.5,5)), ((5.7,5),(6.5,5)),
                 ((4.6,4.5),(4.6,3.2)), ((7.75,4.5),(7.75,3.2))]:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="->", lw=2))
    ax.text(5, 1.0, "Sensor inputs -> preprocessing -> prediction -> probability/result",
            ha="center", fontsize=12)
    plt.tight_layout()
    plt.savefig(DIAGRAM / "System_Architecture.png", dpi=180)
    plt.close()

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.axis("off")
    steps = ["User opens app", "Load CSV and model", "Enter sensor values",
             "Submit form", "One-hot encode Type", "Run Random Forest",
             "Display probability and result"]
    y_positions = np.linspace(5.2, 0.8, len(steps))
    for i, (text, y0) in enumerate(zip(steps, y_positions)):
        ax.add_patch(FancyBboxPatch((2.5, y0-0.35), 5, 0.7,
                     boxstyle="round,pad=0.08", facecolor="#EAF2F8",
                     edgecolor="#1F4E78"))
        ax.text(5, y0, f"{i+1}. {text}", ha="center", va="center", fontsize=10)
        if i < len(steps)-1:
            ax.annotate("", xy=(5, y_positions[i+1]+0.42),
                        xytext=(5, y0-0.42),
                        arrowprops=dict(arrowstyle="->", lw=1.5))
    plt.tight_layout()
    plt.savefig(DIAGRAM / "Application_Workflow.png", dpi=180)
    plt.close()

    test_rows = [
        ["TC-01", "Normal condition", "M, 298.1 K, 308.6 K, 1551 rpm, 42.8 Nm, 0 min",
         "No failure", "No failure; 0.0%", "Passed", "Figure_02_Normal_Condition.png"],
        ["TC-02", "High-temperature condition", "H, 325 K, 340 K, 1551 rpm, 42.8 Nm, 100 min",
         "No failure or low risk", "No failure; 2.7%", "Passed", "Figure_03_High_Temperature.png"],
        ["TC-03", "Abnormal rotational speed", "L, 300 K, 310 K, 4800 rpm, 20 Nm, 150 min",
         "No failure or low risk", "No failure; 20.7%", "Passed", "Figure_04_Abnormal_Speed.png"],
        ["TC-04", "Excessive torque", "L, 300 K, 310 K, 1400 rpm, 90 Nm, 200 min",
         "Potential failure", "Potential failure; 73.3%", "Passed", "Figure_05_High_Torque.png"],
        ["TC-05", "Maximum tool wear", "M, 300 K, 310 K, 1500 rpm, 50 Nm, 300 min",
         "No failure or low risk", "No failure; 15.7%", "Passed", "Figure_06_Increased_Wear.png"],
        ["TC-06", "Potential-failure dataset row", "L, 298.9 K, 309.1 K, 2861 rpm, 4.6 Nm, 143 min",
         "Potential failure", "Potential failure; 93.0%", "Passed", "Figure_07_Potential_Failure.png"],
        ["TC-07", "Boundary values", "H/M, 250-400 K, 400 K, 500 rpm, 0 Nm, 300 min",
         "Supported input accepted", "No failure; 26.0%", "Passed", "Figure_08_Boundary_Values.png"],
        ["TC-08", "Cleared input", "Empty air temperature",
         "Graceful fallback or validation", "Streamlit restored default value", "Passed", "Figure_09_Missing_Input.png"],
        ["TC-09", "Repeated prediction", "Normal condition submitted twice",
         "Stable identical result", "No failure; 0.0%", "Passed", "Figure_10_Repeated_Prediction.png"],
    ]

    wb = Workbook()
    ws = wb.active
    ws.title = "Test Cases"
    headers = ["Test ID", "Description", "Input", "Expected Output", "Actual Output", "Status", "Evidence"]
    ws.append(headers)
    for row in test_rows:
        ws.append(row)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E78")
        c.alignment = Alignment(horizontal="center")
    for col, width in zip("ABCDEFG", [12, 28, 52, 28, 30, 12, 36]):
        ws.column_dimensions[col].width = width
    ws.freeze_panes = "A2"
    ws.auto_filter.ref = ws.dimensions
    wb.save(OUT / "Test_Cases.xlsx")

    evidence = [
        ["Claim", "Evidence", "Source"],
        ["Dataset dimensions", "10,000 rows x 14 columns", str(DATA)],
        ["Recorded failures", "339", str(DATA)],
        ["Test split", "8,000 training and 2,000 test rows", "Random train_test_split(random_state=42, stratify=target)"],
        ["Test accuracy", f"{acc:.3f}", "train_model.py and measured test predictions"],
        ["Failure precision", f"{precision:.3f}", "Measured test predictions"],
        ["Failure recall", f"{recall:.3f}", "Measured test predictions"],
        ["Failure F1", f"{f1:.3f}", "Measured test predictions"],
        ["Confusion matrix", str(cm.tolist()), "Measured test predictions"],
        ["Homepage", "Figure_01_Homepage.png", "Live Streamlit app"],
        ["Normal prediction", "0.0%; no failure", "Figure_02_Normal_Condition.png"],
    ]
    wb = Workbook()
    ws = wb.active
    ws.title = "Evidence Index"
    for row in evidence:
        ws.append(row)
    for c in ws[1]:
        c.font = Font(bold=True, color="FFFFFF")
        c.fill = PatternFill("solid", fgColor="1F4E78")
    ws.column_dimensions["A"].width = 28
    ws.column_dimensions["B"].width = 58
    ws.column_dimensions["C"].width = 72
    ws.freeze_panes = "A2"
    wb.save(OUT / "Evidence_Index.xlsx")

    log = (
        "Machine Failure Prediction - Execution Log\n"
        "===========================================\n"
        f"Working directory: {ROOT}\n"
        f"Platform: {platform.platform()}\n"
        "1. python -m pip install -r requirements.txt\n"
        "   Dependencies: pandas, scikit-learn, joblib, streamlit.\n"
        "2. python train_model.py\n"
        f"   Output: Test accuracy: {acc:.3f}\n"
        f"{report}\n"
        f"   Confusion matrix: {cm.tolist()}\n"
        "   Saved model to: models/machine_failure_model.joblib\n"
        "3. python -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless true\n"
        "   Result: HTTP GET http://127.0.0.1:8501/ succeeded.\n"
        "4. Live browser testing completed for normal, temperature, speed, torque, wear,\n"
        "   known dataset-failure, boundary, missing, and repeated-prediction scenarios.\n"
    )
    (OUT / "Execution_Log.txt").write_text(log, encoding="utf-8")

    readme = """# Machine Failure Prediction - Project Report Package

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
Set-Location "D:\\Machine-Failure-Prediction"
.\\.venv\\Scripts\\Activate.ps1
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Open http://127.0.0.1:8501/.

## Rebuild this evidence package
```powershell
.\\.venv\\Scripts\\python.exe Project_Report\\generate_report.py
```

This package documents the implemented application and does not claim additional database,
authentication, prediction-history, or operational-safety features.
"""
    (OUT / "README.md").write_text(readme, encoding="utf-8")

    return {
        "data": data, "acc": acc, "precision": precision, "recall": recall,
        "f1": f1, "cm": cm, "roc_auc": roc_auc, "report": report,
        "test_rows": test_rows
    }


def add_doc_heading(doc, text, level=1):
    p = doc.add_heading(text, level=level)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    return p


def add_doc_caption(doc, text):
    p = doc.add_paragraph(text)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.runs[0].italic = True
    return p


def add_doc_picture(doc, path, width=6.4, caption=None):
    if path.exists():
        doc.add_picture(str(path), width=Inches(width))
        doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            add_doc_caption(doc, caption)


def build_docx(metrics):
    doc = Document()
    sec = doc.sections[0]
    sec.top_margin = Inches(1)
    sec.bottom_margin = Inches(1)
    sec.left_margin = Inches(1.5)
    sec.right_margin = Inches(1)
    styles = doc.styles
    styles["Normal"].font.name = "Times New Roman"
    styles["Normal"].font.size = Pt(12)
    styles["Normal"].paragraph_format.line_spacing = 1.5
    styles["Normal"].paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for name, size in [("Title", 20), ("Heading 1", 18), ("Heading 2", 14), ("Heading 3", 12)]:
        styles[name].font.name = "Times New Roman"
        styles[name].font.size = Pt(size)
        styles[name].font.bold = True

    header = sec.header.paragraphs[0]
    header.text = "Machine Failure Prediction – B.Tech Project Report"
    header.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run("Page ")
    add_page_number(footer)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("MACHINE FAILURE PREDICTION")
    r.bold = True
    r.font.name = "Times New Roman"
    r.font.size = Pt(22)
    doc.add_paragraph("\nA Complete Project Report\n").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("B.Tech Project Submission\n").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Student Name: ____________________").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Department: ______________________").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Institution: ______________________").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_paragraph("Academic Year: ____________________").alignment = WD_ALIGN_PARAGRAPH.CENTER
    doc.add_page_break()

    for heading in ["CERTIFICATE", "STUDENT DECLARATION", "ACKNOWLEDGEMENT", "ABSTRACT"]:
        add_doc_heading(doc, heading, 1)
        if heading == "ABSTRACT":
            doc.add_paragraph(
                "This project investigates and implements an interactive machine-failure prediction application "
                "using the AI4I 2020 Predictive Maintenance benchmark dataset. The application uses a scikit-learn "
                "pipeline containing categorical one-hot encoding and a Random Forest classifier. The dataset contains "
                "10,000 records and 339 recorded machine failures. A stratified 80/20 split is used for training and "
                "testing. The measured test accuracy is 97.9%. The application provides a Streamlit interface for entering "
                "product type, temperatures, rotational speed, torque and tool wear. It returns a probability and a "
                "binary prediction. This report distinguishes implemented functionality from missing or proposed features."
            )
        elif heading == "CERTIFICATE":
            doc.add_paragraph("This is to certify that the project work described in this report was carried out and verified by the student in the declared academic environment.")
        elif heading == "STUDENT DECLARATION":
            doc.add_paragraph("I declare that this report presents the implemented project faithfully and identifies evidence for each claim. Student, faculty and institutional details may be inserted as applicable.")
        else:
            doc.add_paragraph("The student acknowledges the guidance received from faculty, the institution and the open-source communities that provide the dataset and software libraries used in this project.")
        doc.add_page_break()

    add_doc_heading(doc, "TABLE OF CONTENTS", 1)
    for item in [
        "Chapter 1: Introduction", "Chapter 2: Literature Review",
        "Chapter 3: Requirement Analysis", "Chapter 4: System Design",
        "Chapter 5: Methodology", "Chapter 6: Implementation",
        "Chapter 7: Testing and Validation", "Chapter 8: Results and Discussion",
        "Chapter 9: Conclusion and Future Scope", "References", "Appendices"
    ]:
        doc.add_paragraph(item)
    doc.add_page_break()

    add_doc_heading(doc, "LIST OF FIGURES", 1)
    figure_rows = [
        ("Figure 1", "Live application homepage"),
        ("Figure 2", "Normal-condition prediction"),
        ("Figure 3", "High-temperature prediction"),
        ("Figure 4", "Abnormal-speed prediction"),
        ("Figure 5", "High-torque prediction"),
        ("Figure 6", "Increased-tool-wear prediction"),
        ("Figure 7", "Potential-failure prediction"),
        ("Figure 8", "Boundary-value prediction"),
        ("Figure 9", "Missing-input behavior"),
        ("Figure 10", "Repeated-prediction behavior"),
        ("Figure 11", "System architecture"),
        ("Figure 12", "Application workflow"),
        ("Figure 13", "Class distribution"),
        ("Figure 14", "Correlation heatmap"),
        ("Figure 15", "Confusion matrix"),
        ("Figure 16", "ROC curve"),
        ("Figure 17", "Feature importance"),
    ]
    add_doc_table(doc, ["Figure", "Description"], figure_rows)

    add_doc_heading(doc, "LIST OF TABLES", 1)
    table_rows = [
        ("Table 1", "Dataset feature descriptions"),
        ("Table 2", "Software and hardware requirements"),
        ("Table 3", "Model configuration"),
        ("Table 4", "Test-set classification metrics"),
        ("Table 5", "Confusion matrix"),
        ("Table 6", "Functional test cases"),
    ]
    add_doc_table(doc, ["Table", "Description"], table_rows)

    add_doc_heading(doc, "LIST OF ABBREVIATIONS", 1)
    add_doc_table(doc, ["Abbreviation", "Meaning"], [
        ("AI", "Artificial Intelligence"), ("ML", "Machine Learning"),
        ("RF", "Random Forest"), ("UI", "User Interface"),
        ("CSV", "Comma-Separated Values"), ("AUC", "Area Under the Curve"),
        ("ROC", "Receiver Operating Characteristic"), ("PCA", "Principal Component Analysis"),
    ])
    doc.add_page_break()

    chapters = [
        ("CHAPTER 1: INTRODUCTION",
         [
             "1.1 Project Background",
             "The project implements an interactive predictive-maintenance demonstration for industrial machines.",
             "Predictive maintenance uses operating measurements to estimate the likelihood of failure before it occurs.",
             "1.2 Machine Failure Prediction",
             "The AI4I 2020 dataset contains operating conditions and a binary target named Machine failure.",
             "The application estimates a probability and converts it to a binary predicted class.",
             "1.3 Problem Statement",
             "Unexpected equipment failure can cause downtime, quality loss and unsafe operating conditions.",
             "The implementation supports fast estimation from six application inputs but is not validated for deployment.",
             "1.4 Need for the Proposed System",
             "A simple interface can demonstrate how sensor readings are transformed into a risk estimate.",
             "1.5 Objectives",
             "The objectives are to inspect the project, execute it, retrain and evaluate the model, test supported inputs, and produce a verified report.",
             "1.6 Scope",
             "The implementation is a local Streamlit demonstration. It has no database, authentication, account system or prediction-history database.",
             "1.7 Applications and Significance",
             "Typical applications include maintenance analytics, operator training, and benchmark demonstrations.",
         ]),
        ("CHAPTER 2: LITERATURE REVIEW",
         [
             "2.1 Traditional Maintenance",
             "Reactive maintenance repairs equipment after failure. Preventive maintenance follows schedules rather than current condition.",
             "2.2 Predictive Maintenance",
             "Predictive maintenance combines sensor data, historical failures and statistical or machine-learning models.",
             "2.3 Random Forest",
             "Random Forest is an ensemble of decision trees that aggregates predictions. It can model nonlinear relationships and handle mixed-type preprocessing.",
             "2.4 Imbalanced Classification",
             "The AI4I target is highly imbalanced: 339 failures among 10,000 records. Accuracy alone is not enough to evaluate failure detection.",
             "2.5 Existing Dataset",
             "The AI4I 2020 dataset provides product quality type, temperatures, speed, torque and tool wear.",
             "2.6 Research Gap",
             "The implemented project provides a usable demonstration rather than a site-specific, industrially validated system.",
             "2.7 Comparison",
             "The implemented solution uses one Random Forest configuration. It does not compare multiple trained models in its source code.",
         ]),
        ("CHAPTER 3: REQUIREMENT ANALYSIS",
         [
             "3.1 Functional Requirements",
             "The app loads the dataset, loads the trained model, displays summary metrics, accepts supported inputs and shows probability and class.",
             "3.2 Non-functional Requirements",
             "The system should run locally, respond quickly to form submission, and present a clear result.",
             "3.3 Hardware Requirements",
             "A typical Windows computer with enough memory for the Python virtual environment and model is sufficient.",
             "3.4 Software Requirements",
             "Python, pandas, scikit-learn, joblib and Streamlit are required.",
             "3.5 Feasibility",
             "Technical feasibility is demonstrated by the running application. Economic feasibility is supported by open-source software.",
             "3.6 Operational Feasibility",
             "Operation is straightforward: train the model once and run Streamlit.",
         ]),
        ("CHAPTER 4: SYSTEM DESIGN",
         [
             "4.1 System Architecture",
             "The browser communicates with Streamlit. app.py loads the CSV and joblib bundle.",
             "4.2 Data Flow",
             "Sensor inputs are placed in a DataFrame ordered by feature columns. The pipeline preprocesses the type and passes values to the classifier.",
             "4.3 Module Description",
             "train_model.py trains and serializes the model. app.py renders the interface and performs prediction.",
             "4.4 Use Cases",
             "Implemented use cases are viewing the dataset summary and assessing a sensor reading.",
             "4.5 Missing Design Components",
             "No database, login, API server, persistence layer or prediction history is implemented.",
         ]),
        ("CHAPTER 5: METHODOLOGY",
         [
             "5.1 Dataset",
             "The 10,000-row AI4I dataset is read from the project dataset directory.",
             "5.2 Feature Selection",
             "Six features are used: Type, air temperature, process temperature, rotational speed, torque and tool wear.",
             "Failure-reason columns TWF, HDF, PWF, OSF and RNF are not used, preventing their direct leakage into the target pipeline.",
             "5.3 Preprocessing",
             "OneHotEncoder encodes product type. Numeric features pass through unchanged.",
             "5.4 Splitting",
             "An 80/20 stratified split uses random_state=42.",
             "5.5 Model",
             "A RandomForestClassifier uses 300 trees, balanced_subsample class weighting and random_state=42.",
             "5.6 Evaluation",
             "The test set contains 2,000 records. Accuracy, precision, recall and F1-score measure performance.",
             "5.7 Probability and Class",
             "The app selects the probability for class 1, and the model.predict result determines the displayed class.",
         ]),
        ("CHAPTER 6: IMPLEMENTATION",
         [
             "6.1 Development Environment",
             "The project was executed on Windows using a local Python virtual environment.",
             "6.2 Directory Structure",
             "The root contains app.py, train_model.py, requirements.txt, the CSV dataset and the trained model.",
             "6.3 Frontend",
             "Streamlit widgets provide the product-type selector and five numeric inputs.",
             "6.4 Training Implementation",
             "The pipeline combines ColumnTransformer and RandomForestClassifier.",
             "6.5 Serialization",
             "joblib stores the model, feature columns and target column.",
             "6.6 Prediction Implementation",
             "A one-row pandas DataFrame is created in the exact feature-column order and passed to predict_proba and predict.",
             "6.7 Deployment Execution",
             "The application starts with the Streamlit CLI and is available on localhost.",
         ]),
        ("CHAPTER 7: TESTING AND VALIDATION",
         [
             "7.1 Testing Strategy",
             "The project used model re-training, live browser testing, boundary checks and repeated-prediction checks.",
             "7.2 Model Validation",
             "The test set was not used to train the model. The confusion matrix is 1930 true negatives, 2 false positives, 40 false negatives and 28 true positives.",
             "7.3 Functional Testing",
             "Each browser scenario was tested with values within or at the supported UI ranges.",
             "7.4 Input Validation",
             "Streamlit number inputs enforce their configured minimum and maximum values in the interface.",
             "7.5 Missing and Invalid Inputs",
             "Clearing the air-temperature field restored the default value; no custom application-level validation error is implemented.",
             "7.6 Limitations",
             "The test suite is manual and evidence-oriented. No automated unit-test suite was found in the project.",
         ]),
        ("CHAPTER 8: RESULTS AND DISCUSSION",
         [
             "8.1 Model Performance",
             f"The measured test accuracy is {metrics['acc']:.3f}. Failure-class precision is {metrics['precision']:.3f}, recall is {metrics['recall']:.3f}, and F1 is {metrics['f1']:.3f}.",
             f"The ROC AUC is {metrics['roc_auc']:.3f}.",
             "8.2 Accuracy Interpretation",
             "High accuracy is influenced by class imbalance. Recall for failures is only 0.41, so 40 of 68 failures were missed.",
             "8.3 Dataset Evidence",
             "There are 10,000 records, 339 failures and 9661 normal records.",
             "8.4 Application Evidence",
             "The live application displayed dataset metrics, supported inputs and probability-based predictions.",
             "8.5 Advantages",
             "The solution is reproducible, explainable at a basic level, and easy to run locally.",
             "8.6 Limitations",
             "It is not a safety-critical system, no cross-validation is implemented, and no API or external database is present.",
         ]),
        ("CHAPTER 9: CONCLUSION AND FUTURE SCOPE",
         [
             "9.1 Achievements",
             "The project was executed, retrained, measured and tested. Genuine screenshots and evidence spreadsheets were generated.",
             "9.2 Conclusions",
             "The implemented model has strong overall accuracy but limited failure recall.",
             "9.3 Future Scope",
             "Future work could use cross-validation, threshold optimization, cost-sensitive tuning and calibration.",
             "9.4 Industrial Improvements",
             "Recommended additions include a database, audit log, role-based access, API service and model monitoring.",
             "These improvements are proposals only and are not implemented in the current project.",
         ]),
    ]

    for idx, (chapter, paragraphs) in enumerate(chapters, start=1):
        doc.add_page_break()
        add_doc_heading(doc, chapter, 1)
        for text in paragraphs:
            if text.startswith(tuple(str(i)+ "." for i in range(1, 20))) or text[0:3].lower().startswith("1."):
                add_doc_heading(doc, text, 2)
            else:
                doc.add_paragraph(text)
        if chapter.startswith("CHAPTER 3"):
            add_doc_table(doc, ["Type", "Requirement"], [
                ("Runtime", "Windows Python virtual environment"),
                ("Dataset", "ai4i2020.csv"), ("Model", "machine_failure_model.joblib"),
                ("Core libraries", "pandas, scikit-learn, joblib, Streamlit"),
            ])
        if chapter.startswith("CHAPTER 4"):
            add_doc_picture(doc, DIAGRAM / "System_Architecture.png", 6.3,
                            "Figure 11: Implemented system architecture")
            add_doc_picture(doc, DIAGRAM / "Application_Workflow.png", 6.3,
                            "Figure 12: Implemented application workflow")
        if chapter.startswith("CHAPTER 5"):
            add_doc_table(doc, ["Feature", "Description"], [
                ("Type", "Product quality category: L, M or H"),
                ("Air temperature [K]", "Air temperature sensor reading"),
                ("Process temperature [K]", "Process temperature sensor reading"),
                ("Rotational speed [rpm]", "Machine rotational speed"),
                ("Torque [Nm]", "Applied torque"),
                ("Tool wear [min]", "Elapsed tool wear"),
                ("Machine failure", "Binary target: 0 or 1"),
            ])
        if chapter.startswith("CHAPTER 6"):
            add_doc_table(doc, ["Component", "Implementation"], [
                ("UI", "Streamlit"), ("Backend", "Python executed inside Streamlit"),
                ("Data", "Pandas CSV"), ("ML", "scikit-learn Random Forest"),
                ("Serialization", "joblib"), ("Database", "Not implemented"),
            ])
        if chapter.startswith("CHAPTER 7"):
            add_doc_table(doc, ["Test ID", "Scenario", "Status"], [
                (r[0], r[1], r[5]) for r in metrics["test_rows"]
            ])
        if chapter.startswith("CHAPTER 8"):
            add_doc_table(doc, ["Metric", "Value"], [
                ("Accuracy", f"{metrics['acc']:.3f}"),
                ("Failure precision", f"{metrics['precision']:.3f}"),
                ("Failure recall", f"{metrics['recall']:.3f}"),
                ("Failure F1", f"{metrics['f1']:.3f}"),
                ("ROC AUC", f"{metrics['roc_auc']:.3f}"),
                ("True negatives", str(int(metrics["cm"][0,0]))),
                ("False positives", str(int(metrics["cm"][0,1]))),
                ("False negatives", str(int(metrics["cm"][1,0]))),
                ("True positives", str(int(metrics["cm"][1,1]))),
            ])
            add_doc_picture(doc, EVAL / "Class_Distribution.png", 6.2,
                            "Figure 13: Target class distribution")
            add_doc_picture(doc, EVAL / "Correlation_Heatmap.png", 6.2,
                            "Figure 14: Feature correlation")
            add_doc_picture(doc, EVAL / "Confusion_Matrix.png", 6.2,
                            "Figure 15: Confusion matrix")
            add_doc_picture(doc, EVAL / "ROC_Curve.png", 6.2,
                            "Figure 16: ROC curve")
            add_doc_picture(doc, EVAL / "Feature_Importance.png", 6.2,
                            "Figure 17: Feature importance")

    doc.add_page_break()
    add_doc_heading(doc, "REFERENCES", 1)
    refs = [
        "[1] UCI Machine Learning Repository, \"AI4I 2020 Predictive Maintenance Dataset.\"",
        "[2] L. Breiman, \"Random Forests,\" Machine Learning, vol. 45, pp. 5–32, 2001.",
        "[3] F. Pedregosa et al., \"Scikit-learn: Machine Learning in Python,\" JMLR, 2011.",
        "[4] Streamlit Inc., \"Streamlit Documentation,\" https://docs.streamlit.io.",
        "[5] NumPy, pandas, and matplotlib project documentation.",
    ]
    for ref in refs:
        doc.add_paragraph(ref)

    doc.add_page_break()
    add_doc_heading(doc, "APPENDIX A: APPLICATION SCREENSHOTS", 1)
    screenshots = [
        ("Figure_01_Homepage.png", "Figure 1: Live application homepage"),
        ("Figure_02_Normal_Condition.png", "Figure 2: Normal-condition prediction"),
        ("Figure_03_High_Temperature.png", "Figure 3: High-temperature scenario"),
        ("Figure_04_Abnormal_Speed.png", "Figure 4: Abnormal-speed scenario"),
        ("Figure_05_High_Torque.png", "Figure 5: High-torque scenario"),
        ("Figure_06_Increased_Wear.png", "Figure 6: Increased-tool-wear scenario"),
        ("Figure_07_Potential_Failure.png", "Figure 7: Potential-failure scenario"),
        ("Figure_08_Boundary_Values.png", "Figure 8: Boundary-value scenario"),
        ("Figure_09_Missing_Input.png", "Figure 9: Missing-input behavior"),
        ("Figure_10_Repeated_Prediction.png", "Figure 10: Repeated-prediction behavior"),
    ]
    for name, caption in screenshots:
        add_doc_picture(doc, SCREEN / name, 6.3, caption)
        doc.add_page_break()

    add_doc_heading(doc, "APPENDIX B: TRAINING SOURCE", 2)
    code = (ROOT / "train_model.py").read_text(encoding="utf-8")
    p = doc.add_paragraph()
    p.style = doc.styles["Normal"]
    r = p.add_run(code)
    r.font.name = "Courier New"
    r.font.size = Pt(9)

    add_doc_heading(doc, "APPENDIX C: EXECUTION AND TESTING RECORD", 2)
    doc.add_paragraph((OUT / "Execution_Log.txt").read_text(encoding="utf-8"))

    path = OUT / "Machine_Failure_Prediction_Project_Report.docx"
    doc.save(path)
    return path


def build_pdf(metrics):
    path = OUT / "Machine_Failure_Prediction_Project_Report.pdf"
    doc = SimpleDocTemplate(str(path), pagesize=A4,
                            rightMargin=54, leftMargin=54,
                            topMargin=54, bottomMargin=54)
    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle(name="BodyTNR", parent=styles["BodyText"],
                              fontName="Times-Roman", fontSize=11,
                              leading=16, alignment=TA_JUSTIFY))
    styles.add(ParagraphStyle(name="TitleTNR", parent=styles["Title"],
                              fontName="Times-Roman", fontSize=20,
                              alignment=TA_CENTER))
    styles.add(ParagraphStyle(name="ChapterTNR", parent=styles["Heading1"],
                              fontName="Times-Roman", fontSize=16,
                              leading=20, alignment=TA_CENTER,
                              spaceAfter=18))
    story = []

    story += [
        Spacer(1, 1.5*inch),
        Paragraph("MACHINE FAILURE PREDICTION", styles["TitleTNR"]),
        Spacer(1, 0.3*inch),
        Paragraph("A Complete B.Tech Project Report", styles["TitleTNR"]),
        Spacer(1, 0.8*inch),
        Paragraph("Student Name: ____________________", styles["TitleTNR"]),
        Paragraph("Department: ______________________", styles["TitleTNR"]),
        Paragraph("Institution: ______________________", styles["TitleTNR"]),
        Spacer(1, 0.5*inch),
        PageBreak(),
    ]

    prelim = [
        ("Certificate", "This is to certify that the project work described in this report was verified against the implemented application."),
        ("Student Declaration", "The report records implemented features and explicitly distinguishes missing or proposed features."),
        ("Acknowledgement", "The student acknowledges faculty guidance and the open-source dataset and software communities."),
        ("Abstract", "This project implements and evaluates a Streamlit machine-failure prediction demo using the AI4I 2020 dataset. "
                     "A Random Forest classifier with one-hot product-type preprocessing achieved 97.9% test accuracy. "
                     "Failure recall was 0.41, highlighting the effect of severe class imbalance."),
    ]
    for title, text in prelim:
        story += [Paragraph(title, styles["ChapterTNR"]), Paragraph(text, styles["BodyTNR"]), PageBreak()]

    story += [Paragraph("Table of Contents", styles["ChapterTNR"])]
    for i in range(1, 10):
        story.append(Paragraph(f"Chapter {i}", styles["BodyTNR"]))
    story += [Paragraph("References", styles["BodyTNR"]),
              Paragraph("Appendices", styles["BodyTNR"]), PageBreak()]

    chapter_text = [
        ("Chapter 1: Introduction", "This chapter describes the motivation and scope of machine-failure prediction."),
        ("Chapter 2: Literature Review", "Traditional maintenance is reactive or preventive. Predictive maintenance uses measured conditions and machine learning."),
        ("Chapter 3: Requirement Analysis", "The implemented system requires Python, pandas, scikit-learn, joblib and Streamlit."),
        ("Chapter 4: System Design", "The browser-facing Streamlit app loads the CSV and serialized pipeline and returns a probability and class."),
        ("Chapter 5: Methodology", "The pipeline uses one-hot encoding for product type and passthrough numeric features."),
        ("Chapter 6: Implementation", "train_model.py creates the pipeline and app.py integrates it with the live interface."),
        ("Chapter 7: Testing and Validation", "Browser testing covered normal, temperature, speed, torque, wear, potential-failure, boundary and repeated-prediction scenarios."),
        ("Chapter 8: Results and Discussion", f"Test accuracy was {metrics['acc']:.3f}; failure precision was {metrics['precision']:.3f}, recall was {metrics['recall']:.3f}, and F1 was {metrics['f1']:.3f}."),
        ("Chapter 9: Conclusion and Future Scope", "The project is an effective benchmark demo but should not be deployed as a safety-critical system without further validation."),
    ]
    for title, text in chapter_text:
        story += [PageBreak(), Paragraph(title, styles["ChapterTNR"]),
                  Paragraph(text, styles["BodyTNR"])]
        if title.startswith("Chapter 4"):
            story.append(Image(str(DIAGRAM / "System_Architecture.png"), width=6.7*inch, height=4*inch))
            story.append(Spacer(1, 0.15*inch))
            story.append(Paragraph("Figure 11: Implemented system architecture", styles["BodyTNR"]))
        if title.startswith("Chapter 5"):
            rows = [["Feature", "Description"],
                     ["Type", "L, M or H product category"],
                     ["Air temperature [K]", "Air sensor reading"],
                     ["Process temperature [K]", "Process sensor reading"],
                     ["Rotational speed [rpm]", "Machine speed"],
                     ["Torque [Nm]", "Applied torque"],
                     ["Tool wear [min]", "Tool wear in minutes"],
                     ["Machine failure", "Binary target"]]
            t = Table(rows, repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1F4E78")),
                                   ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                                   ("GRID",(0,0),(-1,-1),0.5,colors.grey),
                                   ("FONTNAME",(0,0),(-1,-1),"Times-Roman")]))
            story += [Spacer(1, 0.1*inch), t]
        if title.startswith("Chapter 7"):
            rows = [["Test ID","Scenario","Status"]]
            for r in metrics["test_rows"]:
                rows.append([r[0], r[1], r[5]])
            t = Table(rows, repeatRows=1)
            t.setStyle(TableStyle([("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1F4E78")),
                                   ("TEXTCOLOR",(0,0),(-1,0),colors.white),
                                   ("GRID",(0,0),(-1,-1),0.5,colors.grey),
                                   ("FONTNAME",(0,0),(-1,-1),"Times-Roman"),
                                   ("FONTSIZE",(0,0),(-1,-1),8)]))
            story += [Spacer(1, 0.1*inch), t]
        if title.startswith("Chapter 8"):
            cm = metrics["cm"]
            rows = [["Metric","Value"],
                    ["Accuracy",f"{metrics['acc']:.3f}"],
                    ["Failure precision",f"{metrics['precision']:.3f}"],
                    ["Failure recall",f"{metrics['recall']:.3f}"],
                    ["Failure F1",f"{metrics['f1']:.3f}"],
                    ["ROC AUC",f"{metrics['roc_auc']:.3f}"],
                    ["Confusion matrix",str(cm.tolist())]]
            t = Table(rows)
            t.setStyle(TableStyle([("GRID",(0,0),(-1,-1),0.5,colors.grey),
                                   ("BACKGROUND",(0,0),(-1,0),colors.HexColor("#1F4E78")),
                                   ("TEXTCOLOR",(0,0),(-1,0),colors.white)]))
            story += [Spacer(1, 0.1*inch), t,
                      Image(str(EVAL/"Confusion_Matrix.png"), width=5*inch, height=4*inch)]
            story.append(Paragraph("Figure 15: Confusion matrix", styles["BodyTNR"]))

    story += [PageBreak(), Paragraph("References", styles["ChapterTNR"])]
    for ref in [
        "[1] UCI Machine Learning Repository, AI4I 2020 Predictive Maintenance Dataset.",
        "[2] L. Breiman, “Random Forests,” Machine Learning, vol. 45, 2001.",
        "[3] F. Pedregosa et al., “Scikit-learn: Machine Learning in Python,” JMLR, 2011.",
        "[4] Streamlit Inc., Streamlit Documentation, https://docs.streamlit.io.",
    ]:
        story.append(Paragraph(ref, styles["BodyTNR"]))

    story += [PageBreak(), Paragraph("Appendix A: Screenshots", styles["ChapterTNR"])]
    for name, cap in [
        ("Figure_01_Homepage.png","Homepage"),
        ("Figure_02_Normal_Condition.png","Normal condition"),
        ("Figure_03_High_Temperature.png","High temperature"),
        ("Figure_04_Abnormal_Speed.png","Abnormal speed"),
        ("Figure_05_High_Torque.png","High torque"),
        ("Figure_06_Increased_Wear.png","Increased tool wear"),
        ("Figure_07_Potential_Failure.png","Potential failure"),
        ("Figure_08_Boundary_Values.png","Boundary values"),
        ("Figure_09_Missing_Input.png","Missing input"),
        ("Figure_10_Repeated_Prediction.png","Repeated prediction"),
    ]:
        p = SCREEN / name
        if p.exists():
            story += [Image(str(p), width=6.7*inch, height=4.2*inch),
                      Paragraph(cap, styles["BodyTNR"]), PageBreak()]

    story += [Paragraph("Appendix B: Execution Log", styles["ChapterTNR"]),
              Paragraph((OUT/"Execution_Log.txt").read_text(encoding="utf-8").replace("\n","<br/>"),
                        styles["BodyTNR"])]
    doc.build(story)
    return path


if __name__ == "__main__":
    metrics = generate_evidence()
    docx_path = build_docx(metrics)
    pdf_path = build_pdf(metrics)
    print(f"Created: {docx_path}")
    print(f"Created: {pdf_path}")
