# Project Progress Documentation — RootWise PhytoAI

## 1. Architecture & Django Apps
- **Project Config**: `config/settings.py`, `config/urls.py`, `.env.example`, `requirements.txt` (SQLite default, PostgreSQL-ready).
- **`vision` app**: `LeafCapture` and `PathologyPrediction` models + `vision/services.py` for multi-task inference and Grad-CAM generation.
- **`telemetry` app**: `ThingSpeakConfig` and `TelemetryReading` models + `telemetry/services.py` (ThingSpeak live API client & simulator) + `simulate_thingspeak` management command.
- **`agronomy` app**: `DosageRecommendation` model + `agronomy/services.py` (telemetry-adjusted fertilizer dosage, safety/timing alerts, and Amazon/Flipkart product links).
- **`escalation` app**: `ExpertContact` and `EscalationLog` models + `escalation/services.py` (auto-triggers at `>= 50%` severity; pre-seeded with ADA Chirala `8886612939` / `9440816767`, KVK & Agricultural College Bapatla, and AP Agriculture Directory `0863-221 6461`).
- **`records` app**: `AnalysisReport` model + `records/views.py` (multi-page views, AI Agronomist `/api/assistant/`, CSV/JSON exports, printable report).

## 2. Multi-Task Vision & ML Scripts
- `ml/model.py`: PyTorch `MultiTaskPhytoNet` (disease classification + 0–100% severity regression) + `generate_gradcam_overlay`.
- `ml/train_vision.py`: Trains on folder-structured leaf datasets (default `--data-dir "C:\Users\manne\OneDrive\Desktop\major_project"`).
- `ml/train_dosage.py`: Generates `ml/artifacts/dosage_model.json`.

## 3. Multi-Page Interactive UI (`http://127.0.0.1:8001/`)
- `/` — **Overview & Live Camera**: Webcam leaf scanner, interactive 4-step Model Processing indicator, live telemetry strip, and Outbreak Risk Index.
- `/scan/direct/` — **Leaf Upload**: Separated manual leaf upload & sample leaf lab.
- `/scan/iot/` — **IoT Camera**: IoT camera URL + simulator with manual fetch and auto-poll interval.
- `/telemetry/` — **ThingSpeak & Risk**: ThingSpeak Channel/API configuration, live simulator, and auto-poll.
- `/diagnosis/` — **Diagnosis & Dosage**: Grad-CAM comparison, Amazon & Flipkart product cards, and Chirala/AP expert escalation directory.
- `/history/` — **History & Exports**: CSV, JSON, and printable report views.
- `/admin/` — **Django Admin**: Manage `ExpertContact`, `ThingSpeakConfig`, `AnalysisReport`, etc.
