# Multi-Task Phytopathology Grading and Live Telemetry-Driven Fertilizer Dosage Platform

A full-stack Django (Python 3.12+) web application combining:
- **3-Mode Input Ingestion**: Direct Photo/Webcam/Sample, IoT Sensor Camera Feed (manual + auto-poll), and ThingSpeak Live Telemetry & Simulator (manual + auto-poll).
- **Multi-Task Vision & Grad-CAM**: PyTorch CNN (`ml/model.py`) predicting crop/disease class, top-K candidates, 0–100% lesion severity, Mild/Moderate/Severe grading, and Grad-CAM heatmap overlays.
- **Telemetry-Driven Agronomy & Buy Links**: Computes per-acre and total fertilizer dosages, safety/timing alerts, and direct **Amazon** & **Flipkart** product links.
- **Severe Disease Escalation**: Automatically triggers an urgent Plant Expert Escalation panel when severity reaches the configured threshold (default `>= 50%`), pre-seeded with Chirala & Andhra Pradesh contacts (ADA Chirala `8886612939` / `9440816767`, KVK & Agricultural College Bapatla, AP Agriculture Directory `0863-221 6461`) and admin-editable via `/admin/`.
- **History & Exports**: CSV, JSON, and printable report views.

## Quickstart

1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```
2. **Configure environment**
   Copy `.env.example` to `.env` and update values if needed (SQLite is used by default; set `DB_ENGINE=postgresql` for PostgreSQL).
3. **Run migrations & start server**
   ```bash
   python manage.py migrate
   python manage.py createsuperuser  # optional, for /admin/
   python manage.py runserver
   ```
   Open `http://127.0.0.1:8000/`.

## Training ML Models

- **Vision Model (`ml/train_vision.py`)**:
  ```bash
  python ml/train_vision.py --data-dir "C:\Users\manne\OneDrive\Desktop\major_project" --epochs 10 --batch-size 16
  ```
  Saves checkpoint to `ml/artifacts/phyto_multitask.pt`. (If not trained yet, the app runs out of the box with a seed model + lesion-ratio estimator.)

- **Dosage Model (`ml/train_dosage.py`)**:
  ```bash
  python ml/train_dosage.py
  ```
  Generates `ml/artifacts/dosage_model.json`.

## ThingSpeak Setup & Live Simulator

- Enter your `Channel ID`, `Read API Key`, and optional `Write API Key` in **Tab 1 → Mode 3**.
- Or run the CLI simulator:
  ```bash
  python manage.py simulate_thingspeak --interval 5 --count 10
  ```

## Running Tests

```bash
python manage.py test
```
