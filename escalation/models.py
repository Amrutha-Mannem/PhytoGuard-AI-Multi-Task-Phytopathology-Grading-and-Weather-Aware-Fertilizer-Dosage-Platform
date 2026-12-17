from django.db import models


class ExpertContact(models.Model):
    """Admin-editable agricultural expert & clinic directory for severe disease escalation."""

    name = models.CharField(max_length=128)
    role = models.CharField(max_length=128, default="Agricultural Officer / Plant Pathologist")
    clinic_or_office = models.CharField(max_length=200)
    district = models.CharField(max_length=100, default="Bapatla / Prakasam (AP)")
    phone_primary = models.CharField(max_length=32)
    phone_secondary = models.CharField(max_length=32, blank=True, default="")
    email = models.EmailField(blank=True, default="")
    specialization = models.CharField(max_length=200, blank=True, default="Crop Protection & Phytopathology")
    is_active = models.BooleanField(default=True)
    display_order = models.PositiveIntegerField(default=10)

    class Meta:
        ordering = ["display_order", "name"]

    def __str__(self) -> str:
        return f"{self.name} — {self.clinic_or_office} ({self.phone_primary})"


class EscalationLog(models.Model):
    """Logs severe disease escalations when severity >= configured threshold."""

    prediction = models.ForeignKey(
        "vision.PathologyPrediction", on_delete=models.CASCADE, related_name="escalations"
    )
    severity_score = models.FloatField()
    threshold_used = models.FloatField(default=50.0)
    contacts_notified = models.JSONField(default=list)
    notes = models.TextField(blank=True, default="")
    resolved = models.BooleanField(default=False)
    triggered_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-triggered_at"]

    def __str__(self) -> str:
        return f"Escalation: {self.prediction.predicted_class} ({self.severity_score:.1f}%)"
