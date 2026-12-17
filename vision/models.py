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


class DatasetSource(models.Model):
    """Registered leaf disease dataset for training and evaluation."""

    name = models.CharField(max_length=160)
    crop_scope = models.CharField(max_length=80, blank=True, default="Multi-Class")
    root_path = models.CharField(max_length=400)
    val_path = models.CharField(max_length=400, blank=True, default="")
    test_path = models.CharField(max_length=400, blank=True, default="")
    total_images = models.PositiveIntegerField(default=0)
    num_classes = models.PositiveIntegerField(default=0)
    class_distribution = models.JSONField(default=dict, blank=True)
    corrupt_count = models.PositiveIntegerField(default=0)
    duplicate_count = models.PositiveIntegerField(default=0)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.name} ({self.total_images} imgs, {self.num_classes} classes)"


class ModelVersion(models.Model):
    """Versioned multi-task vision model checkpoint with evaluation metrics."""

    version_tag = models.CharField(max_length=80)
    artifact_path = models.CharField(max_length=400)
    dataset = models.ForeignKey(DatasetSource, on_delete=models.SET_NULL, null=True, blank=True)
    epochs = models.PositiveIntegerField(default=5)
    batch_size = models.PositiveIntegerField(default=16)
    learning_rate = models.FloatField(default=1e-3)
    optimizer_name = models.CharField(max_length=32, default="Adam")
    metrics = models.JSONField(default=dict, blank=True)
    is_active = models.BooleanField(default=False)
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self) -> str:
        return f"{self.version_tag} ({'ACTIVE' if self.is_active else 'inactive'})"


class TrainingSession(models.Model):
    """Tracks background vision training runs, losses, metrics, and errors."""

    STATUS_CHOICES = [
        ("pending", "Pending"),
        ("running", "Running"),
        ("completed", "Completed"),
        ("failed", "Failed"),
    ]

    dataset = models.ForeignKey(DatasetSource, on_delete=models.SET_NULL, null=True, blank=True)
    status = models.CharField(max_length=16, choices=STATUS_CHOICES, default="pending")
    epochs = models.PositiveIntegerField(default=5)
    batch_size = models.PositiveIntegerField(default=16)
    learning_rate = models.FloatField(default=1e-3)
    optimizer_name = models.CharField(max_length=32, default="Adam")
    history = models.JSONField(default=dict, blank=True)
    metrics = models.JSONField(default=dict, blank=True)
    error_message = models.TextField(blank=True, default="")
    model_version = models.ForeignKey(ModelVersion, on_delete=models.SET_NULL, null=True, blank=True)
    started_at = models.DateTimeField(auto_now_add=True)
    completed_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-started_at"]

    def __str__(self) -> str:
        return f"Session #{self.id} ({self.status})"
