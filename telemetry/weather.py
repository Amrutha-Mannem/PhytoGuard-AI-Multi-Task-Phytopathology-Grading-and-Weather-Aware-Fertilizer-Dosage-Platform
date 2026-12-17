"""
Live Weather & Spray-Window Service (Open-Meteo default, optional OpenWeatherMap).
"""

from __future__ import annotations

from typing import Dict, Optional

import requests
from django.conf import settings
from django.core.cache import cache

AP_HUBS: Dict[str, tuple[float, float]] = {
    "Chirala": (15.8238, 80.3522),
    "Bapatla": (15.9044, 80.4675),
    "Guntur": (16.3067, 80.4365),
    "Vijayawada": (16.5062, 80.6480),
    "Ongole": (15.5057, 80.0499),
    "Kurnool": (15.8281, 78.0373),
    "Tirupati": (13.6288, 79.4192),
}


def _compute_agronomy_flags(temp_c: float, humidity_pct: float, rain_mm: float, wind_kmh: float) -> Dict[str, str]:
    spray_status = "Caution / Avoid Spray" if (rain_mm >= 1.0 or wind_kmh >= 18.0) else "Safe to Spray"
    if humidity_pct >= 80.0 and 20.0 <= temp_c <= 33.0:
        fungal_risk = "High"
    elif humidity_pct >= 68.0:
        fungal_risk = "Medium"
    else:
        fungal_risk = "Low"
    return {"spray_status": spray_status, "fungal_risk": fungal_risk}


def fetch_live_weather(
    lat: Optional[float] = None,
    lon: Optional[float] = None,
    hub: Optional[str] = None,
) -> Dict[str, object]:
    """Fetch current weather from Open-Meteo (or OpenWeatherMap) with caching & offline fallback."""
    if hub and hub in AP_HUBS:
        lat, lon = AP_HUBS[hub]
    lat = float(lat if lat is not None else settings.DEFAULT_LAT)
    lon = float(lon if lon is not None else settings.DEFAULT_LON)

    cache_key = f"weather_{lat:.2f}_{lon:.2f}_{settings.WEATHER_PROVIDER}"
    cached = cache.get(cache_key)
    if cached:
        return {**cached, "source_badge": "Cached"}

    try:
        if settings.WEATHER_PROVIDER == "openweather" and settings.OPENWEATHER_API_KEY:
            url = "https://api.openweathermap.org/data/2.5/weather"
            resp = requests.get(
                url,
                params={"lat": lat, "lon": lon, "appid": settings.OPENWEATHER_API_KEY, "units": "metric"},
                timeout=6,
            )
            resp.raise_for_status()
            d = resp.json()
            temp_c = float(d["main"]["temp"])
            humidity_pct = float(d["main"]["humidity"])
            rain_mm = float(d.get("rain", {}).get("1h", 0.0))
            wind_kmh = round(float(d["wind"]["speed"]) * 3.6, 1)
            badge = "Live (OpenWeatherMap)"
        else:
            url = "https://api.open-meteo.com/v1/forecast"
            resp = requests.get(
                url,
                params={
                    "latitude": lat,
                    "longitude": lon,
                    "current": "temperature_2m,relative_humidity_2m,rain,wind_speed_10m",
                },
                timeout=6,
            )
            resp.raise_for_status()
            cur = resp.json()["current"]
            temp_c = float(cur["temperature_2m"])
            humidity_pct = float(cur["relative_humidity_2m"])
            rain_mm = float(cur.get("rain", 0.0))
            wind_kmh = float(cur.get("wind_speed_10m", 8.0))
            badge = "Live (Open-Meteo)"

        flags = _compute_agronomy_flags(temp_c, humidity_pct, rain_mm, wind_kmh)
        result = {
            "temp_c": round(temp_c, 1),
            "humidity_pct": round(humidity_pct, 1),
            "rain_mm": round(rain_mm, 1),
            "wind_kmh": round(wind_kmh, 1),
            "spray_status": flags["spray_status"],
            "fungal_risk": flags["fungal_risk"],
            "source_badge": badge,
            "lat": lat,
            "lon": lon,
        }
        cache.set(cache_key, result, timeout=600)
        return result
    except Exception:
        flags = _compute_agronomy_flags(29.0, 74.0, 0.0, 9.5)
        return {
            "temp_c": 29.0,
            "humidity_pct": 74.0,
            "rain_mm": 0.0,
            "wind_kmh": 9.5,
            "spray_status": flags["spray_status"],
            "fungal_risk": flags["fungal_risk"],
            "source_badge": "Offline / Simulated",
            "lat": lat,
            "lon": lon,
        }
