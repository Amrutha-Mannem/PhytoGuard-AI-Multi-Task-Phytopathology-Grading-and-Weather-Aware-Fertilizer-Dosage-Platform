"""
Generates PhytoGuard_AI_Thesis_Report.docx following the DermaSense AI B.Tech thesis structure.
"""

from pathlib import Path
from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt, RGBColor

BASE_DIR = Path(__file__).resolve().parent.parent
OUT_PATH = BASE_DIR / "PhytoGuard_AI_Thesis_Report.docx"


def add_heading_centered(doc: Document, text: str, size: int = 16, bold: bool = True, color=None):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run(text)
    run.font.size = Pt(size)
    run.bold = bold
    if color:
        run.font.color.rgb = color
    return p


def add_table(doc: Document, headers: list[str], rows: list[list[str]]):
    table = doc.add_table(rows=1, cols=len(headers))
    table.style = "Table Grid"
    hdr_cells = table.rows[0].cells
    for i, h in enumerate(headers):
        hdr_cells[i].text = h
        for p in hdr_cells[i].paragraphs:
            for r in p.runs:
                r.bold = True
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = str(val)
    doc.add_paragraph()


def build_thesis() -> Path:
    doc = Document()

    # Base Normal style
    style = doc.styles["Normal"]
    style.font.name = "Times New Roman"
    style.font.size = Pt(12)

    green = RGBColor(21, 128, 61)

    # ---------------- TITLE PAGE ----------------
    add_heading_centered(
        doc,
        "PHYTOGUARD AI: MULTI-TASK PHYTOPATHOLOGY GRADING AND WEATHER-AWARE FERTILIZER DOSAGE PLATFORM",
        size=18,
        color=green,
    )
    add_heading_centered(doc, "A Thesis", size=13, bold=False)
    add_heading_centered(doc, "Submitted in Partial fulfilment of the", size=12, bold=False)
    add_heading_centered(doc, "Requirements for the award of the Degree of", size=12, bold=False)
    add_heading_centered(doc, "BACHELOR OF TECHNOLOGY", size=14)
    add_heading_centered(doc, "IN", size=12, bold=False)
    add_heading_centered(doc, "CSE – ARTIFICIAL INTELLIGENCE & MACHINE LEARNING", size=13)
    add_heading_centered(doc, "By", size=12, bold=False)
    add_heading_centered(doc, "[Student Name(s) & Roll Number(s)]", size=12)
    add_heading_centered(doc, "Under The Esteemed Guidance Of", size=12, bold=False)
    add_heading_centered(doc, "[Guide Name, Designation]", size=12)
    add_heading_centered(
        doc,
        "DEPARTMENT OF CSE – ARTIFICIAL INTELLIGENCE & MACHINE LEARNING\n"
        "ST. ANN'S COLLEGE OF ENGINEERING & TECHNOLOGY\nCHIRALA\n2023-2027",
        size=12,
    )
    doc.add_page_break()

    # ---------------- CERTIFICATE ----------------
    add_heading_centered(doc, "ST. ANN'S COLLEGE OF ENGINEERING & TECHNOLOGY\nCHIRALA", size=14, color=green)
    add_heading_centered(doc, "DEPARTMENT OF CSE – ARTIFICIAL INTELLIGENCE & MACHINE LEARNING", size=12)
    add_heading_centered(doc, "CERTIFICATE", size=15)
    doc.add_paragraph(
        'This is to certify that the Thesis entitled, "PHYTOGUARD AI: MULTI-TASK PHYTOPATHOLOGY '
        'GRADING AND WEATHER-AWARE FERTILIZER DOSAGE PLATFORM" is a bonafide work carried out under '
        "our guidance and supervision in partial fulfilment of the requirements for the award of the Degree of "
        "Bachelor of Technology in CSE – Artificial Intelligence & Machine Learning at St. Ann's College of "
        "Engineering & Technology (Autonomous), Chirala."
    )
    add_table(
        doc,
        ["Guide", "Head of the Department", "External Examiner"],
        [["[Guide Name]\nAssistant Professor", "Dr. C. Hari Kishan\nHOD, CSE – AI & ML", "Signature"]],
    )
    doc.add_page_break()

    # ---------------- ACKNOWLEDGEMENTS ----------------
    add_heading_centered(doc, "ACKNOWLEDGEMENTS", size=15)
    doc.add_paragraph(
        'The successful completion of any task depends on guidance, constructive feedback, and a supportive '
        'research environment. We express our sincere gratitude to our project guide, the Head of the Department '
        'Dr. C. Hari Kishan, Principal Dr. K. Jagadeesh Babu, and the Management and staff of St. Ann\'s College '
        'of Engineering & Technology, Chirala, for their encouragement and laboratory support throughout the '
        'development of "PhytoGuard AI".'
    )
    doc.add_page_break()

    # ---------------- STUDENT DECLARATION ----------------
    add_heading_centered(doc, "STUDENT DECLARATION", size=15)
    doc.add_paragraph(
        'We hereby declare that the project work entitled "PhytoGuard AI: Multi-Task Phytopathology Grading '
        'and Weather-Aware Fertilizer Dosage Platform" submitted to the Department of CSE – AI & ML, '
        "St. Ann's College of Engineering & Technology (Autonomous), Chirala, is our original work and has not "
        "been submitted to any other university or institution for the award of any degree or diploma."
    )
    add_table(doc, ["Student Name (Roll No.)", "Student's Signature"], [["[Student Name & Roll No.]", ""]])
    doc.add_page_break()

    # ---------------- ABSTRACT ----------------
    add_heading_centered(doc, "ABSTRACT", size=15)
    doc.add_paragraph(
        "Crop leaf diseases cause severe agricultural yield losses, yet farmers and field scouts often rely on "
        "visual guesswork or delayed specialist visits. Existing plant-disease classifiers commonly operate as "
        "black boxes: they return a disease label without visual justification, ignore image capture quality "
        "(such as motion blur, harsh glare, or low contrast), omit disease severity grading, and provide no "
        "actionable linkage to weather-aware treatment dosages or regional plant health specialists."
    )
    doc.add_paragraph(
        "PhytoGuard AI addresses these gaps as a full-stack Django 6.0.6 web application written in Python 3.13.7 "
        "with SQLite3 persistence (PostgreSQL-ready via environment configuration). Its core vision model is a "
        "PyTorch multi-task convolutional neural network (MultiTaskPhytoNet) trained on a 39-class, 55,448-image "
        "plant leaf dataset (Plant_leave_diseases_dataset_without_augmentation) across 3 epochs (reducing training "
        "loss from 1.7901 to 0.7835), saved as ml/artifacts/phyto_multitask.pt (464,548 bytes). Around the CNN, "
        "OpenCV quality checks assess Laplacian blur variance, glare percentage, and contrast; HSV leaf segmentation "
        "extracts the leaf region of interest; and Grad-CAM generates a 3-panel explanation (original leaf, heatmap, "
        "and combined overlay)."
    )
    doc.add_paragraph(
        "The platform integrates live weather and spray-window advisories via Open-Meteo and OpenWeatherMap, "
        "rule-based fertilizer and fungicide dosage calculations (ml/artifacts/dosage_model.json) with direct "
        "Amazon and Flipkart product links, urgent specialist escalation for severe infections (>=85% configurable "
        "threshold) with pre-seeded Chirala and Andhra Pradesh contacts, an interactive Leaflet specialist map, "
        "before/after scan comparison, PDF/CSV/JSON report export, a 6-language voice-enabled assistant (powered "
        "by Gemini when configured via .env), and a role-gated Admin Training Center (/ml-admin/)."
    )
    doc.add_page_break()

    # ---------------- LIST OF FIGURES / TABLES / ACRONYMS ----------------
    add_heading_centered(doc, "LIST OF FIGURES & TABLES", size=14)
    add_table(
        doc,
        ["Figure / Table", "Title"],
        [
            ["Fig 1.1", "Traditional Approach vs PhytoGuard AI Comparison"],
            ["Fig 1.2", "Proposed System Architecture Overview"],
            ["Fig 5.1", "System Class Diagram (Vision, Agronomy, Escalation, Records)"],
            ["Fig 5.2", "Use Case Diagram (User & Admin Roles)"],
            ["Fig 5.3", "Sequence Diagram (Leaf Upload -> OpenCV -> CNN -> Grad-CAM -> Dosage)"],
            ["Table 2.1", "Literature Review Summary"],
            ["Table 4.1", "Hardware Requirements"],
            ["Table 4.2", "Software Requirements"],
            ["Table 7.1", "Automated & Functional Test Cases"],
            ["Table 8.1", "Training Loss Progression & System Artifacts"],
        ],
    )

    add_heading_centered(doc, "LIST OF ACRONYMS", size=14)
    doc.add_paragraph(
        "AI – Artificial Intelligence | CNN – Convolutional Neural Network | XAI – Explainable AI | "
        "Grad-CAM – Gradient-weighted Class Activation Mapping | HSV – Hue Saturation Value | "
        "ROI – Region of Interest | ORM – Object-Relational Mapping | API – Application Programming Interface | "
        "PDF – Portable Document Format | GPS – Global Positioning System | PHI – Pre-Harvest Interval | "
        "KVK – Krishi Vigyan Kendra | ADA – Assistant Director of Agriculture"
    )
    doc.add_page_break()

    # ---------------- CHAPTER 1 ----------------
    doc.add_heading("CHAPTER 1: INTRODUCTION", level=1)
    doc.add_paragraph(
        "Early and accurate identification of foliar diseases is essential to protect crop yield and reduce "
        "unnecessary pesticide usage. In coastal and semi-urban agricultural belts such as Chirala and Bapatla "
        "in Andhra Pradesh, timely access to plant pathologists is constrained, while weather factors such as "
        "high humidity and rainfall strongly influence fungal and bacterial spread as well as safe spraying windows."
    )
    doc.add_heading("1.1 Problem Statement", level=2)
    doc.add_paragraph(
        "Farmers need an accessible mobile-friendly web system that accepts phone camera or gallery leaf photos, "
        "checks image quality before inference, predicts disease class and lesion severity with visual Grad-CAM "
        "explanations, adjusts fertilizer and fungicide recommendations using live weather context, and escalates "
        "severe cases to regional agricultural specialists—while restricting dataset ingestion and model training "
        "strictly to authenticated administrators."
    )
    doc.add_heading("1.2 Existing System", level=2)
    doc.add_paragraph(
        "Traditional field diagnosis depends on manual inspection or generic mobile classifiers that lack blur/glare "
        "validation, offer no Grad-CAM lesion localization, omit severity grading, ignore local weather spray safety, "
        "and provide no direct procurement links or regional escalation directories."
    )
    doc.add_heading("1.3 Proposed System", level=2)
    doc.add_paragraph(
        "PhytoGuard AI combines a Django web application with a PyTorch MultiTaskPhytoNet model, OpenCV quality "
        "guardrails and HSV segmentation, 3-panel Grad-CAM explainability, Open-Meteo/OpenWeatherMap spray-window "
        "advisories, rule-based dosage calculation with Amazon/Flipkart links, Chirala/AP specialist escalation, "
        "multilingual voice assistance, and a role-gated Admin Dashboard (/ml-admin/)."
    )
    doc.add_heading("1.4 Objectives", level=2)
    for obj in [
        "Build a modular Django architecture (vision, agronomy, escalation, telemetry, records).",
        "Validate phone/webcam leaf captures via OpenCV blur, glare, and contrast checks plus HSV leaf ROI cropping.",
        "Train and serve MultiTaskPhytoNet for 39-class plant disease classification and severity estimation.",
        "Provide 3-panel Grad-CAM explainability and a before/after scan comparison slider.",
        "Integrate live weather context (Open-Meteo / OpenWeatherMap) for spray safety and fungal risk alerts.",
        "Compute dosages with Amazon/Flipkart buy links and trigger severe-disease specialist escalation.",
        "Provide role-separated User and Admin portals so only Admins can register datasets and train models.",
    ]:
        doc.add_paragraph(f"• {obj}")

    # ---------------- CHAPTER 2 ----------------
    doc.add_heading("CHAPTER 2: LITERATURE SURVEY", level=1)
    doc.add_paragraph(
        "Deep convolutional neural networks have shown strong performance on standardized plant pathology datasets "
        "such as PlantVillage (Hughes & Salathé). Gradient-weighted Class Activation Mapping (Grad-CAM, Selvaraju "
        "et al., 2017) enables visual verification by highlighting the spatial regions driving CNN logits. "
        "Combining visual severity estimation with meteorological context (humidity, temperature, rainfall, wind) "
        "supports practical Integrated Pest Management (IPM) decisions."
    )
    add_table(
        doc,
        ["Author(s)", "Year", "Method / Dataset", "Relevance to PhytoGuard AI"],
        [
            ["Hughes & Salathé", "2015", "PlantVillage 38-class leaf dataset", "Core multi-crop disease classification basis"],
            ["Selvaraju et al.", "2017", "Grad-CAM visual explanations", "3-panel lesion heatmap localization"],
            ["Bradski (OpenCV)", "2000", "Laplacian variance & HSV morphology", "Pre-upload quality gate & ROI segmentation"],
        ],
    )

    # ---------------- CHAPTER 3 ----------------
    doc.add_heading("CHAPTER 3: FEASIBILITY STUDY", level=1)
    doc.add_paragraph(
        "Technical Feasibility: Built on Python 3.13.7, Django 6.0.6, PyTorch CPU, OpenCV, Pillow, and SQLite3, "
        "requiring no specialized GPU for inference. Operational Feasibility: Mobile rear-camera capture, EXIF "
        "rotation correction, and multilingual voice assistance simplify field usage. Economic Feasibility: Uses "
        "open-source software and free weather/map APIs (Open-Meteo / Esri Leaflet tiles). Social Feasibility: "
        "Connects growers directly to regional KVK and ADA agricultural officers."
    )

    # ---------------- CHAPTER 4 ----------------
    doc.add_heading("CHAPTER 4: SOFTWARE REQUIREMENT SPECIFICATIONS", level=1)
    add_table(
        doc,
        ["Component", "Specification"],
        [
            ["Operating System", "Windows 10 / 11"],
            ["Python Version", "Python 3.13.7"],
            ["Web Framework", "Django 6.0.6"],
            ["Deep Learning", "PyTorch 2.13.0+cpu"],
            ["Computer Vision", "OpenCV 4.13.0, Pillow 12.3.0"],
            ["PDF Generation", "ReportLab 5.0.0"],
            ["Database", "SQLite3 (db.sqlite3), PostgreSQL-ready via .env"],
            ["Weather & Maps", "OpenWeatherMap / Open-Meteo API, Leaflet.js (Esri tiles)"],
        ],
    )

    # ---------------- CHAPTER 5 ----------------
    doc.add_heading("CHAPTER 5: SYSTEM MODELING & ARCHITECTURE", level=1)
    doc.add_paragraph(
        "The application follows Django's Model-Template-View (MTV) architecture organized into five domain apps: "
        "vision (LeafCapture, PathologyPrediction, DatasetSource, ModelVersion, TrainingSession), agronomy "
        "(DosageRecommendation), escalation (ExpertContact, EscalationLog), telemetry (live weather helper "
        "telemetry/weather.py), and records (AnalysisReport, MonitoringReminder, FarmerProfile, AlertNotification)."
    )

    # ---------------- CHAPTER 6 ----------------
    doc.add_heading("CHAPTER 6: SYSTEM IMPLEMENTATION", level=1)
    doc.add_paragraph(
        "Key source modules:\n"
        "• ml/model.py: Defines MultiTaskPhytoNet (3 Conv2d+BatchNorm+ReLU blocks, class_head, severity_head), "
        "preprocess_image(), estimate_lesion_ratio(), and generate_gradcam_pair().\n"
        "• ml/train_vision.py: Trains MultiTaskPhytoNet using CrossEntropyLoss + 0.05 * SmoothL1Loss.\n"
        "• ml/train_dosage.py: Generates ml/artifacts/dosage_model.json.\n"
        "• vision/quality.py: assess_leaf_quality() (Laplacian blur, glare %, contrast) and segment_leaf_roi() (HSV).\n"
        "• vision/services.py: Loads the active ModelVersion checkpoint and runs inference + Grad-CAM.\n"
        "• vision/ml_admin.py & vision/views.py: Role-gated Admin Login (/ml-admin/login/), dataset upload/path "
        "registration, background training worker, model activation, and user management.\n"
        "• telemetry/weather.py: Live weather and spray-window status with caching and offline fallback.\n"
        "• agronomy/services.py & escalation/services.py: Quantitative risk, dosage calculation, buy links, and AP contacts."
    )

    # ---------------- CHAPTER 7 ----------------
    doc.add_heading("CHAPTER 7: TESTING", level=1)
    add_table(
        doc,
        ["Test Case", "Module / Route", "Verified Behavior", "Result"],
        [
            ["TC01", "home, scan_direct, farm_map, diagnosis_latest, history_list", "All core pages render HTTP 200 & seed AP contacts", "Pass"],
            ["TC02", "api_assistant", "Returns specialist contacts and weather/scan guidance", "Pass"],
            ["TC03", "api_analyze, export_reports_csv, export_reports_json", "Sample prediction, dosage links, CSV & JSON exports", "Pass"],
            ["TC04", "telemetry.weather.fetch_live_weather", "Mocked Open-Meteo response & offline fallback", "Pass"],
            ["TC05", "ml_admin_dashboard", "Blocks anonymous & regular users (302); allows admin & user deletion", "Pass"],
        ],
    )

    # ---------------- CHAPTER 8 ----------------
    doc.add_heading("CHAPTER 8: RESULTS", level=1)
    doc.add_paragraph(
        "The vision model was trained locally on CPU using the extracted 39-class, 55,448-image dataset "
        "(dataset_local_raw/Plant_leave_diseases_dataset_without_augmentation) for 3 epochs (batch size 64, lr=0.001)."
    )
    add_table(
        doc,
        ["Epoch / Artifact", "Observed Value"],
        [
            ["Epoch 1/3 Training Loss", "1.7901"],
            ["Epoch 2/3 Training Loss", "1.0101"],
            ["Epoch 3/3 Training Loss", "0.7835"],
            ["Saved Checkpoint", "ml/artifacts/phyto_multitask.pt (464,548 bytes)"],
            ["Active Model Version", "phyto-trained-v1 (ACTIVE in DB)"],
            ["Dosage Rules Artifact", "ml/artifacts/dosage_model.json (2,915 bytes)"],
            ["Automated Django Tests", "5 / 5 Passed (python manage.py test)"],
        ],
    )

    # ---------------- CHAPTER 9 & 10 ----------------
    doc.add_heading("CHAPTER 9: LIMITATIONS", level=1)
    doc.add_paragraph(
        "• Training on CPU limited the initial run to 3 epochs; held-out test accuracy/precision/recall/F1 metrics "
        "should be evaluated separately before field deployment.\n"
        "• Live GPS on mobile browsers requires HTTPS (browsers restrict geolocation on plain HTTP LAN URLs).\n"
        "• Dosage recommendations rely on rule-based agronomic protocols rather than soil lab spectroscopy."
    )

    doc.add_heading("CHAPTER 10: CONCLUSION AND FUTURE ENHANCEMENTS", level=1)
    doc.add_paragraph(
        "PhytoGuard AI unifies multi-task leaf disease grading, Grad-CAM explainability, OpenCV quality checks, "
        "live weather spray advisories, procurement links, regional specialist escalation, and admin-only model "
        "training into a single Django platform. Future work includes evaluating full test-set confusion matrices, "
        "HTTPS deployment for mobile GPS, and integrating multi-crop field validation datasets."
    )

    # ---------------- CHAPTER 11 ----------------
    doc.add_heading("CHAPTER 11: REFERENCES", level=1)
    refs = [
        "[1] D. P. Hughes and M. Salathé, 'An open access repository of images on plant health to enable the development of mobile disease diagnostics,' arXiv:1511.08060, 2015.",
        "[2] R. R. Selvaraju et al., 'Grad-CAM: Visual explanations from deep networks via gradient-based localization,' ICCV, 2017.",
        "[3] A. Paszke et al., 'PyTorch: An imperative style, high-performance deep learning library,' NeurIPS, 2019.",
        "[4] Django Software Foundation, 'Django Documentation (v6.0),' https://docs.djangoproject.com/.",
        "[5] OpenCV Team, 'OpenCV Library Documentation,' https://docs.opencv.org/.",
        "[6] Open-Meteo & OpenWeatherMap Weather APIs; Leaflet.js & Esri World Street Map.",
    ]
    for r in refs:
        doc.add_paragraph(r)

    doc.save(OUT_PATH)
    print(f"Generated {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")
    return OUT_PATH


if __name__ == "__main__":
    build_thesis()
