import json

from django.test import TestCase, override_settings
from django.urls import reverse

from escalation.models import ExpertContact
from records.models import AnalysisReport


class PlatformIntegrationTests(TestCase):
    def _login_user(self):
        from django.contrib.auth import get_user_model
        User = get_user_model()
        u, _ = User.objects.get_or_create(username="tester")
        u.set_password("pass123")
        u.save()
        self.client.force_login(u)
        return u

    def test_login_first_and_dashboard_loads(self):
        anon = self.client.get(reverse("home"))
        self.assertEqual(anon.status_code, 302)
        self.assertIn("/login/", anon["Location"])

        self._login_user()
        for route in ("home", "scan_direct", "mobile_camera", "farm_map", "diagnosis_latest", "history_list"):
            resp = self.client.get(reverse(route))
            self.assertEqual(resp.status_code, 200)
        self.assertTrue(ExpertContact.objects.filter(phone_primary="8886612939").exists())
        self.assertTrue(ExpertContact.objects.filter(phone_primary="0863-221 6461").exists())

    def test_assistant_endpoint(self):
        self._login_user()
        resp = self.client.post(reverse("api_assistant"), {"query": "Chirala expert contacts"})
        self.assertEqual(resp.status_code, 200)
        self.assertIn("8886612939", resp.json()["reply"])

    def test_analyze_sample_and_exports(self):
        self._login_user()
        resp = self.client.post(
            reverse("api_analyze"),
            {
                "input_mode": "sample",
                "sample_key": "severe_blight",
                "crop_type": "Rice",
                "crop_stage": "Vegetative",
                "field_area_acres": "2.0",
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertIn("predicted_class", data)
        self.assertIn("severity_score", data)
        self.assertTrue(len(data["recommended_products"]) > 0)
        self.assertIn("amazon.in", data["recommended_products"][0]["amazon_url"])
        self.assertIn("flipkart.com", data["recommended_products"][0]["flipkart_url"])
        self.assertEqual(AnalysisReport.objects.count(), 1)

        csv_resp = self.client.get(reverse("export_reports_csv"))
        self.assertEqual(csv_resp.status_code, 200)
        self.assertIn("text/csv", csv_resp["Content-Type"])

        json_resp = self.client.get(reverse("export_reports_json"))
        self.assertEqual(json_resp.status_code, 200)
        parsed = json.loads(json_resp.content)
        self.assertEqual(len(parsed), 1)


    @override_settings(WEATHER_PROVIDER="open_meteo", OPENWEATHER_API_KEY="")
    def test_weather_service_open_meteo_and_fallback(self):
        from unittest.mock import MagicMock, patch
        from django.core.cache import cache
        from telemetry.weather import fetch_live_weather

        cache.clear()
        mock_resp = MagicMock()
        mock_resp.json.return_value = {
            "current": {
                "temperature_2m": 30.2,
                "relative_humidity_2m": 84.0,
                "rain": 2.5,
                "wind_speed_10m": 12.0,
            }
        }
        with patch("telemetry.weather.requests.get", return_value=mock_resp):
            w = fetch_live_weather(hub="Chirala")
            self.assertEqual(w["temp_c"], 30.2)
            self.assertEqual(w["fungal_risk"], "High")
            self.assertEqual(w["spray_status"], "Caution / Avoid Spray")
            self.assertEqual(w["source_badge"], "Live (Open-Meteo)")

        cache.clear()
        with patch("telemetry.weather.requests.get", side_effect=ConnectionError("offline")):
            w_off = fetch_live_weather(hub="Guntur")
            self.assertEqual(w_off["source_badge"], "Offline / Simulated")


    def test_ml_admin_requires_staff_and_loads(self):
        from django.contrib.auth import get_user_model
        resp = self.client.get(reverse("ml_admin_dashboard"))
        self.assertEqual(resp.status_code, 302)  # redirects to admin login
        self.assertIn("/ml-admin/login/", resp["Location"])

        User = get_user_model()
        regular = User.objects.create_user("farmer1", "f@b.com", "pass123")
        self.client.force_login(regular)
        resp_user = self.client.get(reverse("ml_admin_dashboard"))
        self.assertEqual(resp_user.status_code, 302)  # non-admin blocked from training/datasets

        admin_user = User.objects.create_superuser("testadmin", "a@b.com", "pass123")
        self.client.force_login(admin_user)
        resp2 = self.client.get(reverse("ml_admin_dashboard"))
        self.assertEqual(resp2.status_code, 200)

        # Admin can delete regular user
        self.client.post(reverse("ml_admin_dashboard"), {"action": "delete_user", "user_id": regular.id})
        self.assertFalse(User.objects.filter(username="farmer1").exists())


    def test_ip_webcam_helpers_and_endpoints(self):
        from unittest.mock import MagicMock, patch
        import cv2
        import numpy as np
        from vision.ip_webcam import normalize_base_url

        self.assertEqual(normalize_base_url("10.184.51.238:8080/"), "http://10.184.51.238:8080")
        with self.assertRaises(ValueError):
            normalize_base_url("ftp://10.184.51.238")

        # Encode a tiny test JPEG frame
        img = np.zeros((32, 32, 3), dtype=np.uint8)
        _, buf = cv2.imencode(".jpg", img)
        jpg_bytes = buf.tobytes()

        mock_cm = MagicMock()
        mock_cm.__enter__.return_value.status = 200
        mock_cm.__enter__.return_value.read.return_value = jpg_bytes

        with patch("vision.ip_webcam.urllib.request.urlopen", return_value=mock_cm):
            chk = self.client.post(
                reverse("ip_webcam_check"),
                data=json.dumps({"url": "http://10.184.51.238:8080"}),
                content_type="application/json",
            )
            self.assertEqual(chk.status_code, 200)
            self.assertTrue(chk.json()["ok"])

            snap = self.client.post(reverse("ip_webcam_snapshot"), {"url": "http://10.184.51.238:8080"})
            self.assertEqual(snap.status_code, 200)
            self.assertTrue(snap.json()["data_url"].startswith("data:image/jpeg;base64,"))

            sw = self.client.post(reverse("ip_webcam_switch"), {"url": "http://10.184.51.238:8080", "facing": "front"})
            self.assertEqual(sw.status_code, 200)
            self.assertEqual(sw.json()["facing"], "front")

    def test_39_class_dosage_mapping(self):
        from agronomy.services import resolve_disease_protocols
        from ml.train_dosage import DOSAGE_RULES

        late = resolve_disease_protocols("Tomato___Late_blight", DOSAGE_RULES)
        self.assertEqual(late[0]["product"], "Metalaxyl + Mancozeb")

        esca = resolve_disease_protocols("Grape___Esca_(Black_Measles)", DOSAGE_RULES)
        self.assertEqual(esca[0]["product"], "Mancozeb 75% WP")

        healthy = resolve_disease_protocols("Apple___healthy", DOSAGE_RULES)
        self.assertIn("Neem Oil", healthy[0]["product"])
