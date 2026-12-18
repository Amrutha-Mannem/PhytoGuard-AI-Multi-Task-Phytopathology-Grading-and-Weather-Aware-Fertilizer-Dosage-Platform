import json
from pathlib import Path

from django.conf import settings
from django.contrib import messages
from django.contrib.auth import authenticate, get_user_model, login, logout
from django.contrib.auth.decorators import login_required, user_passes_test
from django.http import JsonResponse, StreamingHttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.utils import timezone
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from records.models import AnalysisReport
from vision.ip_webcam import (
    capture_ip_webcam_snapshot,
    check_ip_webcam_connection,
    mjpeg_stream_generator,
    switch_ip_webcam_camera,
)
from vision.ml_admin import (
    activate_model_version,
    run_dosage_generation,
    safe_extract_zip,
    scan_and_register_dataset,
    start_background_training,
)
from vision.models import DatasetSource, ModelVersion, TrainingSession


def _is_admin_user(user) -> bool:
    return bool(user and user.is_authenticated and user.is_staff)


def admin_login_view(request):
    if _is_admin_user(request.user):
        return redirect("ml_admin_dashboard")
    error = ""
    next_url = request.GET.get("next") or request.POST.get("next") or "/ml-admin/"
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")
        user = authenticate(request, username=username, password=password)
        if user is None:
            error = "Invalid username or password."
        elif not user.is_staff:
            error = "Admin privileges required. Regular users cannot access training or dataset management."
        else:
            login(request, user)
            messages.success(request, "Admin access granted.")
            return redirect(next_url)
    return render(request, "admin_login.html", {"error": error, "next": next_url})


def user_login_view(request):
    if request.user.is_authenticated:
        return redirect("ml_admin_dashboard" if request.user.is_staff else "home")
    error = ""
    next_url = request.GET.get("next") or request.POST.get("next") or ""
    if request.method == "POST":
        username = request.POST.get("username", "").strip()
        password = request.POST.get("password", "")
        user = authenticate(request, username=username, password=password)
        if user is None:
            error = "Invalid username or password."
        else:
            login(request, user)
            if next_url:
                return redirect(next_url)
            return redirect("ml_admin_dashboard" if user.is_staff else "home")
    return render(request, "user_login.html", {"error": error, "next": next_url})


def user_register_view(request):
    User = get_user_model()
    error = ""
    if request.method == "POST":
        full_name = request.POST.get("full_name", "").strip()
        username = request.POST.get("username", "").strip()
        email = request.POST.get("email", "").strip()
        password = request.POST.get("password", "")
        confirm = request.POST.get("confirm_password", "")
        if not username or not password:
            error = "Username and password are required."
        elif password != confirm:
            error = "Passwords do not match."
        elif User.objects.filter(username=username).exists():
            error = "Username already exists."
        else:
            parts = full_name.split(None, 1)
            user = User.objects.create_user(
                username=username,
                email=email,
                password=password,
                first_name=parts[0] if parts else "",
                last_name=parts[1] if len(parts) > 1 else "",
            )
            login(request, user)
            return redirect("home")
    return render(request, "register.html", {"error": error})


def logout_view(request):
    logout(request)
    return redirect("user_login")


@user_passes_test(_is_admin_user, login_url="/ml-admin/login/")
def ml_admin_dashboard(request):
    User = get_user_model()
    datasets = DatasetSource.objects.all()
    models = ModelVersion.objects.all()
    sessions = TrainingSession.objects.select_related("dataset", "model_version")[:20]
    users = User.objects.all().order_by("-date_joined")
    active_model = models.filter(is_active=True).first()
    total_images = sum(d.total_images for d in datasets)
    total_predictions = AnalysisReport.objects.count()
    has_running = TrainingSession.objects.filter(status__in=["pending", "running"]).exists()

    if request.method == "POST":
        action = request.POST.get("action")
        try:
            if action == "upload_zip" and request.FILES.get("dataset_zip"):
                name = request.POST.get("dataset_name", "uploaded_dataset").strip()
                ds = safe_extract_zip(request.FILES["dataset_zip"], name)
                messages.success(request, f"Dataset '{ds.name}' extracted ({ds.total_images} images, {ds.num_classes} classes).")
            elif action == "register_path":
                name = request.POST.get("dataset_name", "Local Dataset").strip()
                crop_scope = request.POST.get("crop_scope", "Multi-Class").strip()
                path = request.POST.get("root_path", "").strip()
                val_path = request.POST.get("val_path", "").strip()
                test_path = request.POST.get("test_path", "").strip()
                ds = scan_and_register_dataset(name, path, crop_scope=crop_scope, val_path=val_path, test_path=test_path)
                messages.success(request, f"Stored dataset '{ds.name}' ({ds.total_images} images, {ds.num_classes} classes).")
            elif action == "start_training":
                ds = get_object_or_404(DatasetSource, pk=request.POST.get("dataset_id"))
                session = TrainingSession.objects.create(
                    dataset=ds,
                    epochs=int(request.POST.get("epochs", 5)),
                    batch_size=int(request.POST.get("batch_size", 32)),
                    learning_rate=float(request.POST.get("learning_rate", 0.001)),
                    optimizer_name=request.POST.get("optimizer_name", "Adam"),
                )
                start_background_training(session)
                messages.success(request, f"Training Session #{session.id} started in background.")
            elif action == "generate_dosage":
                data = run_dosage_generation()
                messages.success(request, f"Dosage artifact generated (version: {data.get('version')}).")
            elif action == "activate_model":
                mv = activate_model_version(int(request.POST.get("version_id")))
                messages.success(request, f"Activated model version {mv.version_tag}.")
            elif action == "clear_stale":
                stale = TrainingSession.objects.filter(status__in=["pending", "running"])
                cnt = stale.update(
                    status="failed",
                    error_message="Interrupted / stopped manually.",
                    completed_at=timezone.now(),
                )
                messages.success(request, f"Marked {cnt} stale training run(s) as stopped.")
            elif action == "toggle_user":
                u = get_object_or_404(User, pk=request.POST.get("user_id"))
                if not u.is_superuser and u.id != request.user.id:
                    u.is_active = not u.is_active
                    u.save(update_fields=["is_active"])
                    messages.success(request, f"Updated user {u.username} active={u.is_active}.")
            elif action == "delete_user":
                u = get_object_or_404(User, pk=request.POST.get("user_id"))
                if not u.is_superuser and u.id != request.user.id:
                    uname = u.username
                    u.delete()
                    messages.success(request, f"Removed user '{uname}'.")
        except Exception as exc:
            messages.error(request, f"Error: {exc}")
        return redirect("ml_admin_dashboard")

    # Load visual metrics from active model or its metrics.json sidecar
    eval_metrics = {}
    if active_model:
        eval_metrics = dict(active_model.metrics or {})
        m_file = Path(active_model.artifact_path).with_suffix(".metrics.json")
        if m_file.exists():
            try:
                eval_metrics.update(json.loads(m_file.read_text(encoding="utf-8")))
            except Exception:
                pass

    primary_ds = datasets.first()
    class_dist = (primary_ds.class_distribution or {}) if primary_ds else {}
    chart_payload = {
        "history": eval_metrics.get("history", {}),
        "classes": list(class_dist.keys()),
        "counts": list(class_dist.values()),
        "cm_classes": eval_metrics.get("classes", []),
        "confusion_matrix": eval_metrics.get("confusion_matrix", []),
    }

    return render(
        request,
        "ml_admin.html",
        {
            "active_page": "ml_admin",
            "total_users": users.count(),
            "total_predictions": total_predictions,
            "total_datasets": datasets.count(),
            "total_models": models.count(),
            "total_images": total_images,
            "total_sessions": TrainingSession.objects.count(),
            "active_model": active_model,
            "eval_metrics": eval_metrics,
            "chart_payload_json": json.dumps(chart_payload),
            "has_running": has_running,
            "datasets": datasets,
            "models": models,
            "sessions": sessions,
            "users": users,
        },
    )


def _req_param(request, key: str, default: str = "") -> str:
    if request.content_type and "application/json" in request.content_type:
        try:
            body = json.loads(request.body.decode("utf-8") or "{}")
            return str(body.get(key, default) or default)
        except Exception:
            return default
    return str(request.POST.get(key, default) or default)


@login_required(login_url="/login/")
def mobile_camera_view(request):
    return render(
        request,
        "mobile_camera.html",
        {
            "active_page": "mobile_camera",
            "saved_ip_webcam_url": settings.IP_WEBCAM_URL,
        },
    )


@csrf_exempt
@require_POST
def ip_webcam_check(request):
    url = _req_param(request, "url", "")
    result = check_ip_webcam_connection(url)
    return JsonResponse(result, status=200 if result.get("ok") else 400)


@require_GET
def ip_webcam_stream(request):
    url = request.GET.get("url", "")
    try:
        gen = mjpeg_stream_generator(url)
        return StreamingHttpResponse(
            gen, content_type="multipart/x-mixed-replace; boundary=frame"
        )
    except ValueError as exc:
        return JsonResponse({"ok": False, "error": str(exc)}, status=400)


@csrf_exempt
@require_POST
def ip_webcam_snapshot(request):
    url = _req_param(request, "url", "")
    data, status_code = capture_ip_webcam_snapshot(url)
    return JsonResponse(data, status=status_code)


@csrf_exempt
@require_POST
def ip_webcam_switch(request):
    url = _req_param(request, "url", "")
    facing = _req_param(request, "facing", "front")
    data, status_code = switch_ip_webcam_camera(url, facing=facing)
    return JsonResponse(data, status=status_code)
