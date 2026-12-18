"""
Agronomy dosage calculation, safety alerts, and Amazon/Flipkart link generation.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional
from urllib.parse import quote_plus

from django.conf import settings

from agronomy.models import DosageRecommendation
from vision.models import PathologyPrediction


def build_marketplace_links(product_name: str) -> Dict[str, str]:
    q = quote_plus(f"{product_name} agriculture fertilizer")
    return {
        "amazon_url": f"https://www.amazon.in/s?k={q}",
        "flipkart_url": f"https://www.flipkart.com/search?q={q}",
    }


def _load_dosage_rules() -> dict:
    path = Path(settings.DOSAGE_MODEL_PATH)
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from ml.train_dosage import DOSAGE_RULES
    return DOSAGE_RULES


def resolve_disease_protocols(predicted_class: str, rules: dict) -> list:
    """Resolve treatment protocols for both legacy 7 classes and 39 PlantVillage Crop___Disease classes."""
    protocols = rules["disease_protocols"]
    if predicted_class in protocols:
        return protocols[predicted_class]

    cls = predicted_class.lower()
    if "healthy" in cls:
        return protocols["Healthy_Leaf"]
    if "late_blight" in cls:
        return protocols["Tomato_Late_Blight"]
    if any(k in cls for k in ("early_blight", "target_spot", "leaf_spot", "leaf_mold", "septoria", "scab")):
        return protocols["Tomato_Early_Blight"]
    if "bacterial" in cls:
        return protocols["Rice_Bacterial_Leaf_Blight"]
    if any(k in cls for k in ("brown_spot", "esca", "black_rot", "leaf_blight", "haunglongbing")):
        return protocols["Rice_Brown_Spot"]
    if any(k in cls for k in ("rust", "powdery_mildew", "leaf_scorch", "smut")):
        return protocols["Rice_Leaf_Smut"]
    if "blast" in cls:
        return protocols["Rice_Blast"]
    if any(k in cls for k in ("virus", "curl", "mosaic", "spider_mites")):
        return [
            {"product": "Neem Oil 1500 ppm + Imidacloprid Shield", "base_per_acre": 250.0, "unit": "ml", "reason": "Controls sap-sucking vectors & mites"},
            {"product": "NPK 19:19:19 Water Soluble + Micronutrients", "base_per_acre": 2.0, "unit": "kg", "reason": "Supports foliage recovery"},
        ]
    return protocols["Tomato_Early_Blight"]


def compute_dosage_recommendation(
    prediction: PathologyPrediction,
    weather: Optional[dict] = None,
    crop_stage: str = "Vegetative",
    field_area_acres: float = 1.0,
    soil_moisture: Optional[float] = None,
    soil_ph: Optional[float] = None,
) -> DosageRecommendation:
    """Compute weather- and severity-adjusted fertilizer/treatment dosages."""
    rules = _load_dosage_rules()
    sev_mult = rules["severity_multipliers"].get(prediction.severity_grade, 1.0)
    stage_mult = rules["stage_multipliers"].get(crop_stage, 1.0)

    # Weather from Open-Meteo / OpenWeatherMap + optional manual soil inputs
    temp = float(weather.get("temp_c", 28.5)) if weather else 28.5
    humidity = float(weather.get("humidity_pct", 72.0)) if weather else 72.0
    rainfall = float(weather.get("rain_mm", 0.0)) if weather else 0.0
    sm = float(soil_moisture) if soil_moisture is not None else 48.0
    ph = float(soil_ph) if soil_ph is not None else 6.5

    # Telemetry adjustment factor
    telemetry_factor = 1.0
    if humidity >= 82.0:
        telemetry_factor += 0.1
    if sm < 35.0:
        telemetry_factor -= 0.1

    protocols = resolve_disease_protocols(prediction.predicted_class, rules)

    recommended_products: List[Dict[str, object]] = []
    for item in protocols:
        per_acre = round(item["base_per_acre"] * sev_mult * stage_mult * telemetry_factor, 2)
        total = round(per_acre * max(0.1, field_area_acres), 2)
        links = build_marketplace_links(item["product"])
        recommended_products.append(
            {
                "product": item["product"],
                "dosage_per_acre": per_acre,
                "total_dosage": total,
                "unit": item["unit"],
                "reason": item["reason"],
                "amazon_url": links["amazon_url"],
                "flipkart_url": links["flipkart_url"],
            }
        )

    safety_alerts: List[str] = []
    if rainfall >= 5.0:
        safety_alerts.append(
            f"Rainfall detected ({rainfall} mm): Delay foliar spraying by 12-24 hours to prevent washout."
        )
    if temp >= 34.0:
        safety_alerts.append(
            f"High temperature ({temp}°C): Spray only before 8:30 AM or after 4:30 PM to avoid leaf scorch."
        )
    if humidity >= 80.0:
        safety_alerts.append(
            f"High humidity ({humidity}%): Elevated fungal/bacterial spread risk; ensure good field drainage."
        )
    if ph < 5.8 or ph > 7.8:
        safety_alerts.append(
            f"Sub-optimal Soil pH ({ph}): Consider soil pH amendment for optimal nutrient uptake."
        )
    if not safety_alerts:
        safety_alerts.append("Weather conditions are within safe spraying & fertilization window.")

    timing = "Early morning (6:00 - 8:30 AM) or late afternoon (4:30 - 6:00 PM)"
    if rainfall >= 5.0:
        timing = "Postpone until foliage is dry and rain subsides"

    return DosageRecommendation.objects.create(
        prediction=prediction,
        crop_stage=crop_stage,
        field_area_acres=field_area_acres,
        recommended_products=recommended_products,
        safety_alerts=safety_alerts,
        application_timing=timing,
    )


def compute_quantitative_risk(
    prediction: PathologyPrediction, weather: Optional[dict] = None
) -> Dict[str, object]:
    """Compute 0-10 quantitative risk score, spread probability, yield impact, and urgency."""
    sev = prediction.severity_score
    hum = float(weather.get("humidity_pct", 72.0)) if weather else 72.0
    temp = float(weather.get("temp_c", 28.5)) if weather else 28.5

    base = (sev / 100.0) * 6.5
    if hum >= 80.0:
        base += 2.0
    elif hum >= 70.0:
        base += 1.0
    if 24.0 <= temp <= 32.0:
        base += 1.0

    risk_score = round(min(10.0, max(0.5, base)), 1)
    if risk_score >= 7.0:
        risk_level = "HIGH"
        urgency = "Immediate (within 24 hours)"
        yield_impact = "25% - 45% potential yield loss if untreated"
    elif risk_score >= 4.0:
        risk_level = "MEDIUM"
        urgency = "Prompt (within 48-72 hours)"
        yield_impact = "10% - 25% moderate yield impact"
    else:
        risk_level = "LOW"
        urgency = "Routine monitoring"
        yield_impact = "< 10% minimal impact"

    spread_prob = min(98, int(risk_score * 9.2))
    return {
        "risk_score": risk_score,
        "risk_level": risk_level,
        "spread_probability": f"{spread_prob}%",
        "yield_impact": yield_impact,
        "treatment_urgency": urgency,
        "category_tag": "Disease / Pathogen" if "healthy" not in prediction.predicted_class.lower() else "Preventive / Healthy",
    }
