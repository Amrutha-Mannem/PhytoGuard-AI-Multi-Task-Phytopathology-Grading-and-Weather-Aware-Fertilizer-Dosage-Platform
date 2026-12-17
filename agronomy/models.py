from django.db import models


class DosageRecommendation(models.Model):
    """Telemetry- and pathology-driven fertilizer/treatment dosage with buy links."""

    prediction = models.OneToOneField(
        "vision.PathologyPrediction", on_delete=models.CASCADE, related_name="dosage"
    )
    crop_stage = models.CharField(max_length=64, default="Vegetative")
    field_area_acres = models.FloatField(default=1.0)
    recommended_products = models.JSONField(default=list)
    safety_alerts = models.JSONField(default=list)
    application_timing = models.CharField(max_length=255, default="Early morning or late afternoon")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"Dosage for {self.prediction.predicted_class} ({self.field_area_acres} ac)"
