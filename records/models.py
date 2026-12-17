from django.db import models


class AnalysisReport(models.Model):
    """Unified history record linking capture, prediction, dosage, and escalation."""

    title = models.CharField(max_length=200)
    capture = models.ForeignKey("vision.LeafCapture", on_delete=models.CASCADE, related_name="reports")
    prediction = models.ForeignKey(
        "vision.PathologyPrediction", on_delete=models.CASCADE, related_name="reports"
    )
    dosage = models.ForeignKey(
        "agronomy.DosageRecommendation", on_delete=models.SET_NULL, null=True, blank=True
    )
    escalation_log = models.ForeignKey(
        "escalation.EscalationLog", on_delete=models.SET_NULL, null=True, blank=True
    )
    summary_json = models.JSONField(default=dict)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.title} ({self.created_at:%Y-%m-%d %H:%M})"


class MonitoringReminder(models.Model):
    """Scheduled follow-up leaf check reminder."""

    title = models.CharField(max_length=160)
    crop_type = models.CharField(max_length=64, default="Rice")
    remind_at = models.DateTimeField()
    notes = models.TextField(blank=True, default="")
    completed = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["remind_at"]

    def __str__(self) -> str:
        return f"{self.title} @ {self.remind_at:%Y-%m-%d %H:%M}"


class FarmerProfile(models.Model):
    """Stores farmer profile, location, language (EN/TE), and crop preferences."""

    LANG_CHOICES = [("en", "English"), ("te", "Telugu (తెలుగు)")]

    name = models.CharField(max_length=120, default="Farmer")
    location = models.CharField(max_length=120, default="Chirala, Andhra Pradesh")
    preferred_language = models.CharField(max_length=8, choices=LANG_CHOICES, default="en")
    crop_preferences = models.CharField(max_length=200, default="Rice, Chilli, Tomato")
    updated_at = models.DateTimeField(auto_now=True)

    def __str__(self) -> str:
        return f"{self.name} ({self.location})"


class AlertNotification(models.Model):
    """In-app alert and notification history."""

    LEVEL_CHOICES = [("info", "Info"), ("warning", "Warning"), ("urgent", "Urgent")]

    title = models.CharField(max_length=160)
    message = models.TextField()
    level = models.CharField(max_length=16, choices=LEVEL_CHOICES, default="info")
    is_read = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"[{self.level}] {self.title}"
