from django.contrib import admin
from .models import ExpertContact, EscalationLog


@admin.register(ExpertContact)
class ExpertContactAdmin(admin.ModelAdmin):
    list_display = ("name", "clinic_or_office", "district", "phone_primary", "is_active", "display_order")
    list_editable = ("is_active", "display_order")
    search_fields = ("name", "clinic_or_office", "district", "phone_primary")


admin.site.register(EscalationLog)
