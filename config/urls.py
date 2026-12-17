from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import path

from records import views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("", views.home, name="home"),
    path("scan/direct/", views.scan_direct, name="scan_direct"),
    path("map/", views.farm_map, name="farm_map"),
    path("diagnosis/", views.diagnosis_latest, name="diagnosis_latest"),
    path("diagnosis/<int:pk>/", views.diagnosis_detail, name="diagnosis_detail"),
    path("compare/", views.compare_scans, name="compare_scans"),
    path("history/", views.history_list, name="history_list"),
    path("alerts/", views.alerts_list, name="alerts_list"),
    path("profile/", views.profile_view, name="profile_view"),
    path("api/analyze/", views.api_analyze, name="api_analyze"),
    path("api/assistant/", views.api_assistant, name="api_assistant"),
    path("api/reminders/add/", views.api_add_reminder, name="api_add_reminder"),
    path("api/contacts/add/", views.api_add_contact, name="api_add_contact"),
    path("reports/export/csv/", views.export_reports_csv, name="export_reports_csv"),
    path("reports/export/json/", views.export_reports_json, name="export_reports_json"),
    path("reports/<int:pk>/pdf/", views.export_report_pdf, name="export_report_pdf"),
    path("reports/<int:pk>/print/", views.print_report, name="print_report"),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
