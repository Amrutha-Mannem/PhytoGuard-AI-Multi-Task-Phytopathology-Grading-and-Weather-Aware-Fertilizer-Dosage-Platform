from django.db import models


class LeafCapture(models.Model):
    """Stores leaf images from Direct Photo, IoT Sensor URL, or Sample library."""

    INPUT_MODE_CHOICES = [
        ("direct_photo", "Direct Photo / Camera"),
        ("sample", "Sample Leaf Image"),
    ]

    input_mode = models.CharField(max_length=20, choices=INPUT_MODE_CHOICES, default="direct_photo")
    source_url = models.URLField(blank=True, default="")
    image = models.ImageField(upload_to="leaf_captures/%Y/%m/%d/")
    heatmap_image = models.ImageField(upload_to="gradcam_heatmaps/%Y/%m/%d/", blank=True, null=True)
    gradcam_image = models.ImageField(upload_to="gradcam/%Y/%m/%d/", blank=True, null=True)
    crop_type = models.CharField(max_length=64, default="Rice")
    crop_stage = models.CharField(max_length=64, default="Vegetative")
    plot_note = models.CharField(max_length=200, blank=True, default="")
    field_area_acres = models.FloatField(default=1.0)
    latitude = models.FloatField(null=True, blank=True)
    longitude = models.FloatField(null=True, blank=True)
    location_name = models.CharField(max_length=120, blank=True, default="")
    quality_report = models.JSONField(default=dict, blank=True)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.crop_type} ({self.get_input_mode_display()}) @ {self.created_at:%Y-%m-%d %H:%M}"


class PathologyPrediction(models.Model):
    """Multi-task vision output: disease class, confidence, severity score & grade."""

    SEVERITY_CHOICES = [
        ("Mild", "Mild"),
        ("Moderate", "Moderate"),
        ("Severe", "Severe"),
    ]

    capture = models.OneToOneField(LeafCapture, on_delete=models.CASCADE, related_name="prediction")
    predicted_class = models.CharField(max_length=128)
    confidence = models.FloatField(default=0.0)
    top_k_candidates = models.JSONField(default=list)
    severity_score = models.FloatField(default=0.0, help_text="0-100% lesion severity")
    severity_grade = models.CharField(max_length=16, choices=SEVERITY_CHOICES, default="Mild")
    lesion_ratio = models.FloatField(default=0.0)
    model_version = models.CharField(max_length=64, default="phyto-multitask-v1")
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.predicted_class} ({self.severity_grade}: {self.severity_score:.1f}%)"
