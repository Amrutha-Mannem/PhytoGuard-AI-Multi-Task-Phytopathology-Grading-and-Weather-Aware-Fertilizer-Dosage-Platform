from django.contrib import admin
from .models import (
    DatasetSource,
    LeafCapture,
    ModelVersion,
    PathologyPrediction,
    TrainingSession,
)

admin.site.register(LeafCapture)
admin.site.register(PathologyPrediction)
admin.site.register(DatasetSource)
admin.site.register(ModelVersion)
admin.site.register(TrainingSession)
