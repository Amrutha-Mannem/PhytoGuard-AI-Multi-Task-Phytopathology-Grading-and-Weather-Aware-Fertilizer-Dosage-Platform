"""
Main views for PhytoGuard AI: Phone/Direct leaf upload, Weather-driven agronomy,
3-panel Grad-CAM, Farm Map, PDF/CSV/JSON exports, and Bilingual Assistant.
"""

from __future__ import annotations

import base64
import csv
import json
from io import BytesIO
from pathlib import Path

from django.conf import settings
from django.contrib.auth.decorators import login_required
from django.core.files.base import ContentFile
from django.http import HttpResponse, JsonResponse
from django.shortcuts import get_object_or_404, render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST
from PIL import Image, ImageDraw, ImageOps

from agronomy.services import compute_dosage_recommendation, compute_quantitative_risk
from escalation.models import ExpertContact
from escalation.services import evaluate_escalation, seed_default_contacts
from records.models import (
    AlertNotification,
    AnalysisReport,
    FarmerProfile,
    MonitoringReminder,
)
from telemetry.weather import fetch_live_weather
from vision.models import LeafCapture
from vision.services import run_vision_pipeline

MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MB


def _ensure_sample_images() -> dict:
    samples_dir = Path(settings.MEDIA_ROOT) / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)
    healthy_path = samples_dir / "sample_healthy_rice.png"
    blight_path = samples_dir / "sample_severe_blight.png"

    if not healthy_path.exists():
        img = Image.new("RGB", (256, 256), (34, 120, 48))
        ImageDraw.Draw(img).ellipse([48, 24, 208, 232], fill=(46, 155, 62))
        img.save(healthy_path)

    if not blight_path.exists():
        img = Image.new("RGB", (256, 256), (40, 110, 45))
        d = ImageDraw.Draw(img)
        d.ellipse([48, 24, 208, 232], fill=(155, 115, 42))
        d.ellipse([80, 60, 175, 190], fill=(110, 58, 24))
        img.save(blight_path)

    return {
        "healthy_path": healthy_path,
        "severe_blight_path": blight_path,
    }


def _compute_outbreak_risk(weather: dict, latest_report) -> tuple[float, str]:
    score = 20.0
    if weather:
        hum = float(weather.get("humidity_pct", 72.0))
        rain = float(weather.get("rain_mm", 0.0))
        temp = float(weather.get("temp_c", 28.5))
        if hum >= 80:
            score += 30
        elif hum >= 70:
            score += 15
        if rain >= 2:
            score += 20
        if 24 <= temp <= 32:
            score += 10
    if latest_report:
        score = max(score, min(100.0, 0.5 * score + 0.5 * latest_report.prediction.severity_score))
    score = round(min(100.0, score), 1)
    level = "High" if score >= 60 else ("Moderate" if score >= 35 else "Low")
    return score, level


@login_required(login_url="/login/")
def home(request):
    seed_default_contacts()
    _ensure_sample_images()
    weather = fetch_live_weather(hub=request.GET.get("hub"))
    latest_report = AnalysisReport.objects.select_related("prediction", "dosage", "escalation_log").first()
    risk_score, risk_level = _compute_outbreak_risk(weather, latest_report)

    all_reports = AnalysisReport.objects.select_related("prediction")
    kpi_total_scans = all_reports.count()
    kpi_diseased = all_reports.exclude(prediction__predicted_class__icontains="healthy").count()
    kpi_reminders = MonitoringReminder.objects.filter(completed=False).count()
    confs = [r.prediction.confidence for r in all_reports]
    kpi_avg_conf = round(sum(confs) / len(confs), 1) if confs else 0.0
    reminders = MonitoringReminder.objects.filter(completed=False)[:5]

    return render(
        request,
        "home.html",
        {
            "active_page": "home",
            "weather": weather,
            "latest_report": latest_report,
            "risk_score": risk_score,
            "risk_level": risk_level,
            "kpi_total_scans": kpi_total_scans,
            "kpi_diseased": kpi_diseased,
            "kpi_reminders": kpi_reminders,
            "kpi_avg_conf": kpi_avg_conf,
            "reminders": reminders,
            "ip_webcam_url": settings.IP_WEBCAM_URL,
        },
    )


@login_required(login_url="/login/")
def scan_direct(request):
    _ensure_sample_images()
    return render(request, "scan_direct.html", {"active_page": "scan_direct"})


@login_required(login_url="/login/")
def farm_map(request):
    return render(request, "farm_map.html", {"active_page": "map"})


@login_required(login_url="/login/")
def diagnosis_latest(request):
    seed_default_contacts()
    report = AnalysisReport.objects.select_related(
        "capture", "prediction", "dosage", "escalation_log"
    ).first()
    contacts = ExpertContact.objects.filter(is_active=True)
    weather = fetch_live_weather()
    risk = compute_quantitative_risk(report.prediction, weather) if report else None
    is_non_leaf = bool(report and "background_without_leaves" in report.prediction.predicted_class.lower())
    return render(
        request,
        "diagnosis_detail.html",
        {
            "active_page": "diagnosis",
            "report": report,
            "risk": risk,
            "is_non_leaf": is_non_leaf,
            "contacts": contacts,
            "severity_threshold": settings.SEVERITY_ESCALATION_THRESHOLD,
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        },
    )


@login_required(login_url="/login/")
def diagnosis_detail(request, pk: int):
    seed_default_contacts()
    report = get_object_or_404(
        AnalysisReport.objects.select_related("capture", "prediction", "dosage", "escalation_log"),
        pk=pk,
    )
    contacts = ExpertContact.objects.filter(is_active=True)
    weather = fetch_live_weather()
    risk = compute_quantitative_risk(report.prediction, weather)
    is_non_leaf = "background_without_leaves" in report.prediction.predicted_class.lower()
    return render(
        request,
        "diagnosis_detail.html",
        {
            "active_page": "diagnosis",
            "report": report,
            "risk": risk,
            "is_non_leaf": is_non_leaf,
            "contacts": contacts,
            "severity_threshold": settings.SEVERITY_ESCALATION_THRESHOLD,
            "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
        },
    )


@login_required(login_url="/login/")
def compare_scans(request):
    reports = AnalysisReport.objects.select_related("capture", "prediction")[:20]
    return render(request, "compare_scans.html", {"active_page": "compare", "reports": reports})


@login_required(login_url="/login/")
def history_list(request):
    reports = AnalysisReport.objects.select_related(
        "capture", "prediction", "dosage", "escalation_log"
    )[:30]
    return render(request, "history.html", {"active_page": "history", "reports": reports})


@login_required(login_url="/login/")
def alerts_list(request):
    alerts = AlertNotification.objects.all()[:50]
    return render(request, "alerts.html", {"active_page": "alerts", "alerts": alerts})


@login_required(login_url="/login/")
def profile_view(request):
    profile = FarmerProfile.objects.first() or FarmerProfile.objects.create()
    saved = False
    if request.method == "POST":
        profile.name = request.POST.get("name", profile.name).strip()
        profile.location = request.POST.get("location", profile.location).strip()
        profile.preferred_language = request.POST.get("preferred_language", profile.preferred_language)
        profile.crop_preferences = request.POST.get("crop_preferences", profile.crop_preferences).strip()
        profile.save()
        saved = True
    return render(request, "profile.html", {"active_page": "profile", "profile": profile, "saved": saved})


@login_required(login_url="/login/")
@require_POST
def api_analyze(request):
    """Unified endpoint for Phone/Direct Photo, Webcam, and Sample leaf analysis."""
    input_mode = request.POST.get("input_mode", "direct_photo")
    crop_type = request.POST.get("crop_type", "Rice")
    crop_stage = request.POST.get("crop_stage", "Vegetative")
    field_area = float(request.POST.get("field_area_acres", "1.0") or 1.0)
    soil_moisture = request.POST.get("soil_moisture")
    soil_ph = request.POST.get("soil_ph")

    image_file = request.FILES.get("image")
    webcam_data = request.POST.get("webcam_image", "")
    sample_key = request.POST.get("sample_key", "")

    capture = LeafCapture(
        input_mode=input_mode,
        crop_type=crop_type,
        crop_stage=crop_stage,
        plot_note=request.POST.get("plot_note", "").strip(),
        field_area_acres=field_area,
    )

    if image_file:
        if image_file.size > MAX_UPLOAD_BYTES:
            return JsonResponse({"error": "Image exceeds 10 MB limit."}, status=400)
        ext = Path(image_file.name).suffix.lower()
        if ext not in (".jpg", ".jpeg", ".png"):
            return JsonResponse({"error": "Only JPG and PNG images are supported."}, status=400)
        # Correct EXIF orientation for phone camera photos
        pil_img = ImageOps.exif_transpose(Image.open(image_file)).convert("RGB")
        buf = BytesIO()
        pil_img.save(buf, format="JPEG", quality=92)
        capture.image.save(f"leaf_{Path(image_file.name).stem}.jpg", ContentFile(buf.getvalue()), save=False)
    elif webcam_data and "," in webcam_data:
        _, b64 = webcam_data.split(",", 1)
        capture.image.save("webcam_leaf.png", ContentFile(base64.b64decode(b64)), save=False)
    elif sample_key:
        samples = _ensure_sample_images()
        sample_path = samples["severe_blight_path"] if sample_key == "severe_blight" else samples["healthy_path"]
        capture.input_mode = "sample"
        capture.image.save(sample_path.name, ContentFile(sample_path.read_bytes()), save=False)
    else:
        return JsonResponse({"error": "No leaf image provided."}, status=400)

    capture.save()

    prediction = run_vision_pipeline(capture)
    weather = fetch_live_weather()
    dosage = compute_dosage_recommendation(
        prediction=prediction,
        weather=weather,
        crop_stage=crop_stage,
        field_area_acres=field_area,
        soil_moisture=float(soil_moisture) if soil_moisture else None,
        soil_ph=float(soil_ph) if soil_ph else None,
    )
    escalation = evaluate_escalation(prediction)
    if escalation:
        AlertNotification.objects.create(
            title=f"URGENT: Severe {prediction.predicted_class}",
            message=f"Severity {prediction.severity_score}% (>= {settings.SEVERITY_ESCALATION_THRESHOLD}%). Escalate to a plant health specialist.",
            level="urgent",
        )
    if weather.get("fungal_risk") == "High":
        AlertNotification.objects.create(
            title="High Fungal Risk Weather",
            message=f"Humidity {weather['humidity_pct']}% & Temp {weather['temp_c']}°C — {weather['spray_status']}.",
            level="warning",
        )

    summary = {
        "crop_type": crop_type,
        "crop_stage": crop_stage,
        "field_area_acres": field_area,
        "predicted_class": prediction.predicted_class,
        "confidence": prediction.confidence,
        "severity_score": prediction.severity_score,
        "severity_grade": prediction.severity_grade,
        "recommended_products": dosage.recommended_products,
        "safety_alerts": dosage.safety_alerts,
        "escalated": escalation is not None,
    }
    report = AnalysisReport.objects.create(
        title=f"{crop_type} — {prediction.predicted_class} ({prediction.severity_grade})",
        capture=capture,
        prediction=prediction,
        dosage=dosage,
        escalation_log=escalation,
        summary_json=summary,
    )

    return JsonResponse(
        {
            "report_id": report.id,
            "predicted_class": prediction.predicted_class,
            "confidence": prediction.confidence,
            "top_k": prediction.top_k_candidates,
            "severity_score": prediction.severity_score,
            "severity_grade": prediction.severity_grade,
            "image_url": capture.image.url,
            "gradcam_url": capture.gradcam_image.url if capture.gradcam_image else "",
            "quality_report": capture.quality_report,
            "recommended_products": dosage.recommended_products,
            "safety_alerts": dosage.safety_alerts,
            "application_timing": dosage.application_timing,
            "escalated": escalation is not None,
        }
    )


@require_POST
def api_add_reminder(request):
    rem = MonitoringReminder.objects.create(
        title=request.POST.get("title", "Follow-up Leaf Check").strip(),
        remind_at=request.POST.get("remind_at"),
    )
    AlertNotification.objects.create(
        title="Reminder Scheduled",
        message=f"Follow-up check '{rem.title}' scheduled for {rem.remind_at}.",
        level="info",
    )
    return JsonResponse({"id": rem.id, "title": rem.title})


@require_POST
def api_add_contact(request):
    contact = ExpertContact.objects.create(
        name=request.POST.get("name", "").strip(),
        role=request.POST.get("role", "Plant Pathologist").strip(),
        clinic_or_office=request.POST.get("clinic_or_office", "").strip(),
        district=request.POST.get("district", "Andhra Pradesh").strip(),
        phone_primary=request.POST.get("phone_primary", "").strip(),
        phone_secondary=request.POST.get("phone_secondary", "").strip(),
        specialization=request.POST.get("specialization", "Crop Protection").strip(),
    )
    return JsonResponse({"id": contact.id, "name": contact.name, "phone_primary": contact.phone_primary})


@csrf_exempt
@require_POST
def api_assistant(request):
    import os
    import requests as req

    q = (request.POST.get("query") or "").strip()
    lang = request.POST.get("lang", "en")
    api_key = (request.POST.get("api_key") or os.environ.get("GEMINI_API_KEY", "")).strip()
    latest = AnalysisReport.objects.select_related("prediction", "dosage").first()
    weather = fetch_live_weather()

    lang_names = {"en": "English", "te": "Telugu", "hi": "Hindi", "ta": "Tamil", "kn": "Kannada", "ml": "Malayalam"}
    if api_key and q:
        ctx = (
            f"Latest scan: {latest.prediction.predicted_class} ({latest.prediction.severity_score}% {latest.prediction.severity_grade}). "
            if latest
            else "No scan yet. "
        )
        prompt = (
            f"You are PhytoGuard AI Agronomist. Reply concisely in {lang_names.get(lang, 'English')}. "
            f"Context: {ctx} Weather: {weather['temp_c']}C, Humidity {weather['humidity_pct']}%, {weather['spray_status']}. "
            f"User question: {q}"
        )
        try:
            r = req.post(
                f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent?key={api_key}",
                json={"contents": [{"parts": [{"text": prompt}]}]},
                timeout=10,
            )
            if r.ok:
                text = r.json()["candidates"][0]["content"]["parts"][0]["text"]
                return JsonResponse({"reply": text})
        except Exception:
            pass

    q_low = q.lower()
    if lang == "te":
        reply = f"తాజా పరీక్ష: {latest.prediction.predicted_class} ({latest.prediction.severity_score}%). తేమ: {weather['humidity_pct']}%." if latest else "ఇంకా ఆకు పరీక్ష జరగలేదు."
        return JsonResponse({"reply": reply})
    if lang == "hi":
        reply = f"नवीनतम जांच: {latest.prediction.predicted_class} ({latest.prediction.severity_score}%). नमी: {weather['humidity_pct']}%." if latest else "अभी तक कोई पत्ती स्कैन नहीं हुई है।"
        return JsonResponse({"reply": reply})
    if lang == "ta":
        reply = f"சமீபத்திய சோதனை: {latest.prediction.predicted_class} ({latest.prediction.severity_score}%). ஈரப்பதம்: {weather['humidity_pct']}%." if latest else "இன்னும் இலை சோதனை செய்யப்படவில்லை."
        return JsonResponse({"reply": reply})
    if lang == "kn":
        reply = f"ಇತ್ತೀಚಿನ ಪರೀಕ್ಷೆ: {latest.prediction.predicted_class} ({latest.prediction.severity_score}%). ತೇವಾಂಶ: {weather['humidity_pct']}%." if latest else "ಇನ್ನೂ ಎಲೆ ಪರೀಕ್ಷೆ ನಡೆದಿಲ್ಲ."
        return JsonResponse({"reply": reply})
    if lang == "ml":
        reply = f"ഏറ്റവും പുതിയ പരിശോധന: {latest.prediction.predicted_class} ({latest.prediction.severity_score}%). ഈർപ്പം: {weather['humidity_pct']}%." if latest else "ഇതുവരെ ഇല പരിശോധന നടത്തിയിട്ടില്ല."
        return JsonResponse({"reply": reply})

    if "contact" in q_low or "chirala" in q_low or "doctor" in q_low or "expert" in q_low:
        reply = (
            "Urgent contacts: ADA Chirala Office (8886612939 / 9440816767), "
            "KVK & Agricultural College Bapatla (08643-224023), and AP Agriculture Directory (0863-221 6461)."
        )
    elif "humidity" in q_low or "weather" in q_low:
        reply = f"Current humidity is {weather['humidity_pct']}% ({weather['spray_status']}). Humidity >= 80% increases fungal spread."
    elif ("dosage" in q_low or "fertilizer" in q_low or "next" in q_low) and latest and latest.dosage:
        prods = ", ".join(f"{p['product']} ({p['total_dosage']} {p['unit']})" for p in latest.dosage.recommended_products)
        reply = f"For {latest.prediction.predicted_class}: {prods}. Timing: {latest.dosage.application_timing}."
    elif latest:
        reply = f"Latest scan: {latest.prediction.predicted_class} at {latest.prediction.severity_score}% ({latest.prediction.severity_grade})."
    else:
        reply = "No leaf scan recorded yet. Use Take Photo or Choose from Gallery to analyze a leaf first."

    return JsonResponse({"reply": reply})


@require_GET
def export_reports_csv(request):
    response = HttpResponse(content_type="text/csv")
    response["Content-Disposition"] = 'attachment; filename="phytopathology_reports.csv"'
    writer = csv.writer(response)
    writer.writerow(
        ["Report ID", "Created At", "Crop", "Disease Class", "Confidence (%)", "Severity (%)", "Severity Grade", "Escalated", "Recommended Products"]
    )
    for r in AnalysisReport.objects.select_related("capture", "prediction", "dosage", "escalation_log"):
        products_str = "; ".join(
            f"{p['product']} ({p['total_dosage']} {p['unit']}) | Amazon: {p['amazon_url']} | Flipkart: {p['flipkart_url']}"
            for p in (r.dosage.recommended_products if r.dosage else [])
        )
        writer.writerow(
            [r.id, r.created_at.strftime("%Y-%m-%d %H:%M:%S"), r.capture.crop_type, r.prediction.predicted_class, r.prediction.confidence, r.prediction.severity_score, r.prediction.severity_grade, "YES" if r.escalation_log else "NO", products_str]
        )
    return response


@require_GET
def export_reports_json(request):
    data = [
        {"id": r.id, "title": r.title, "created_at": r.created_at.isoformat(), "summary": r.summary_json}
        for r in AnalysisReport.objects.all()
    ]
    response = HttpResponse(json.dumps(data, indent=2), content_type="application/json")
    response["Content-Disposition"] = 'attachment; filename="phytopathology_reports.json"'
    return response


@require_GET
def export_report_pdf(request, pk: int):
    from reportlab.lib.pagesizes import letter
    from reportlab.pdfgen import canvas

    report = get_object_or_404(
        AnalysisReport.objects.select_related("capture", "prediction", "dosage", "escalation_log"),
        pk=pk,
    )
    weather = fetch_live_weather()

    buf = BytesIO()
    p = canvas.Canvas(buf, pagesize=letter)
    y = 750
    p.setFont("Helvetica-Bold", 15)
    p.drawString(50, y, f"PhytoGuard AI - Leaf Diagnosis Report #{report.id}")
    y -= 24
    p.setFont("Helvetica", 10)
    p.drawString(50, y, f"Date: {report.created_at:%Y-%m-%d %H:%M} | Crop: {report.capture.crop_type} ({report.capture.crop_stage})")
    y -= 18
    p.drawString(50, y, f"Diagnosis: {report.prediction.predicted_class} ({report.prediction.confidence}% confidence)")
    y -= 18
    p.drawString(50, y, f"Severity: {report.prediction.severity_grade} ({report.prediction.severity_score}%)")
    y -= 22
    p.drawString(50, y, f"Weather Context: Temp {weather['temp_c']}C | Humidity {weather['humidity_pct']}% | Spray: {weather['spray_status']}")
    y -= 22

    if report.dosage:
        p.setFont("Helvetica-Bold", 11)
        p.drawString(50, y, "Recommended Products:")
        y -= 16
        p.setFont("Helvetica", 10)
        for prod in report.dosage.recommended_products:
            p.drawString(60, y, f"- {prod['product']}: {prod['total_dosage']} {prod['unit']} ({prod['reason']})")
            y -= 15

    p.showPage()
    p.save()
    resp = HttpResponse(buf.getvalue(), content_type="application/pdf")
    resp["Content-Disposition"] = f'attachment; filename="phyto_report_{report.id}.pdf"'
    return resp


@require_GET
def print_report(request, pk: int):
    report = get_object_or_404(
        AnalysisReport.objects.select_related("capture", "prediction", "dosage", "escalation_log"),
        pk=pk,
    )
    contacts = ExpertContact.objects.filter(is_active=True)
    return render(request, "print_report.html", {"report": report, "contacts": contacts})


@require_GET
def download_thesis_doc(request):
    from django.http import FileResponse, Http404

    doc_path = Path(settings.BASE_DIR) / "PhytoGuard_AI_Thesis_Report.docx"
    if not doc_path.exists():
        raise Http404("Thesis document not found.")
    return FileResponse(
        open(doc_path, "rb"),
        as_attachment=True,
        filename="PhytoGuard_AI_Thesis_Report.docx",
    )
