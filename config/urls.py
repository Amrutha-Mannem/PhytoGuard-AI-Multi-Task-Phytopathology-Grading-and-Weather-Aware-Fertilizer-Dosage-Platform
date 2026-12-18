from django.conf import settings
from django.conf.urls.static import static
from django.contrib import admin
from django.urls import path

from records import views
from vision.views import (
    admin_login_view,
    ip_webcam_check,
    ip_webcam_snapshot,
    ip_webcam_stream,
    ip_webcam_switch,
    logout_view,
    ml_admin_dashboard,
    mobile_camera_view,
    user_login_view,
    user_register_view,
)

urlpatterns = [
    path("admin/", admin.site.urls),
    path("ml-admin/", ml_admin_dashboard, name="ml_admin_dashboard"),
    path("ml-admin/login/", admin_login_view, name="admin_login"),
    path("login/", user_login_view, name="user_login"),
    path("register/", user_register_view, name="user_register"),
    path("logout/", logout_view, name="logout"),
    path("", views.home, name="home"),
    path("scan/direct/", views.scan_direct, name="scan_direct"),
    path("mobile-camera/", mobile_camera_view, name="mobile_camera"),
    path("map/", views.farm_map, name="farm_map"),
    path("diagnosis/", views.diagnosis_latest, name="diagnosis_latest"),
    path("diagnosis/<int:pk>/", views.diagnosis_detail, name="diagnosis_detail"),
    path("compare/", views.compare_scans, name="compare_scans"),
    path("history/", views.history_list, name="history_list"),
    path("alerts/", views.alerts_list, name="alerts_list"),
    path("profile/", views.profile_view, name="profile_view"),
    path("api/analyze/", views.api_analyze, name="api_analyze"),
    path("api/ip-webcam/check/", ip_webcam_check, name="ip_webcam_check"),
    path("api/ip-webcam/stream/", ip_webcam_stream, name="ip_webcam_stream"),
    path("api/ip-webcam/snapshot/", ip_webcam_snapshot, name="ip_webcam_snapshot"),
    path("api/ip-webcam/switch/", ip_webcam_switch, name="ip_webcam_switch"),
    path("api/assistant/", views.api_assistant, name="api_assistant"),
    path("api/reminders/add/", views.api_add_reminder, name="api_add_reminder"),
    path("api/contacts/add/", views.api_add_contact, name="api_add_contact"),
    path("reports/export/csv/", views.export_reports_csv, name="export_reports_csv"),
    path("reports/export/json/", views.export_reports_json, name="export_reports_json"),
    path("reports/<int:pk>/pdf/", views.export_report_pdf, name="export_report_pdf"),
    path("reports/<int:pk>/print/", views.print_report, name="print_report"),
    path("docs/thesis/", views.download_thesis_doc, name="download_thesis_doc"),
]

if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
