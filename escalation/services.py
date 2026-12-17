"""
Severe disease escalation & Chirala / Andhra Pradesh agricultural expert directory.
"""

from __future__ import annotations

from typing import Optional

from django.conf import settings

from escalation.models import EscalationLog, ExpertContact
from vision.models import PathologyPrediction

DEFAULT_AP_CONTACTS = [
    {
        "name": "ADA Chirala Office (Assistant Director of Agriculture)",
        "role": "Mandal / Division Agricultural Officer",
        "clinic_or_office": "Office of the Assistant Director of Agriculture, Chirala",
        "district": "Bapatla / Prakasam (AP)",
        "phone_primary": "8886612939",
        "phone_secondary": "9440816767",
        "specialization": "Field Crop Disease & Pest Escalation (Chirala Division)",
        "display_order": 1,
    },
    {
        "name": "KVK & Agricultural College, Bapatla",
        "role": "Krishi Vigyan Kendra & Plant Pathology Clinic",
        "clinic_or_office": "ANGRAU Agricultural College & KVK, Bapatla",
        "district": "Bapatla (AP)",
        "phone_primary": "08643-224023",
        "phone_secondary": "9440816767",
        "specialization": "Rice & Coastal AP Phytopathology Diagnostics",
        "display_order": 2,
    },
    {
        "name": "AP Agriculture Directory Support",
        "role": "Statewide Farmer Helpline & Crop Protection Desk",
        "clinic_or_office": "Department of Agriculture, Andhra Pradesh",
        "district": "Andhra Pradesh (Statewide)",
        "phone_primary": "0863-221 6461",
        "phone_secondary": "",
        "specialization": "Emergency Crop Advisory & Regional Escalation",
        "display_order": 3,
    },
]


def seed_default_contacts() -> None:
    """Ensure Chirala & regional AP agricultural contacts exist in the database."""
    if ExpertContact.objects.exists():
        return
    for item in DEFAULT_AP_CONTACTS:
        ExpertContact.objects.create(**item)


def evaluate_escalation(prediction: PathologyPrediction) -> Optional[EscalationLog]:
    """Trigger and log an urgent escalation if severity meets/exceeds threshold."""
    seed_default_contacts()
    threshold = settings.SEVERITY_ESCALATION_THRESHOLD
    if prediction.severity_grade != "Severe" and prediction.severity_score < threshold:
        return None

    contacts = list(
        ExpertContact.objects.filter(is_active=True).values(
            "name", "clinic_or_office", "phone_primary", "phone_secondary", "district"
        )
    )
    return EscalationLog.objects.create(
        prediction=prediction,
        severity_score=prediction.severity_score,
        threshold_used=threshold,
        contacts_notified=contacts,
        notes=f"Auto-escalated: {prediction.predicted_class} at {prediction.severity_score:.1f}% severity.",
    )
