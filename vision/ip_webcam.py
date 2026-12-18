"""
Android IP Webcam live MJPEG streaming, snapshot capture, and camera-facing switch
for PhytoGuard AI.
"""

from __future__ import annotations

import base64
import socket
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Generator, Tuple

import cv2
import numpy as np

DEFAULT_TIMEOUT = 8
STREAM_TIMEOUT = 15
STREAM_MAX_RETRIES = 3
MAX_FRAME_BYTES = 10 * 1024 * 1024  # 10 MB safety cap


def normalize_base_url(raw_url: str) -> str:
    """Validate and normalize an Android IP Webcam URL to http(s)://host[:port]."""
    url = (raw_url or "").strip()
    if not url:
        raise ValueError("Please enter your phone's IP Webcam URL (e.g. http://192.168.1.5:8080).")

    if "://" not in url:
        url = "http://" + url

    parsed = urllib.parse.urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.hostname:
        raise ValueError("Invalid URL format. Example: http://192.168.1.5:8080")

    host = parsed.hostname
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port else ""
    return f"{parsed.scheme}://{host}{port}"


def check_ip_webcam_connection(raw_url: str, timeout: int = DEFAULT_TIMEOUT) -> dict:
    """Test live connectivity to the phone's IP Webcam server using /shot.jpg."""
    try:
        base_url = normalize_base_url(raw_url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}

    shot_url = f"{base_url}/shot.jpg"
    req = urllib.request.Request(shot_url, headers={"User-Agent": "PhytoGuardAI/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return {"ok": False, "error": f"Phone camera returned HTTP {resp.status}."}
            data = resp.read(MAX_FRAME_BYTES)
    except urllib.error.HTTPError as exc:
        return {"ok": False, "error": f"HTTP error from phone camera: {exc.code}."}
    except urllib.error.URLError as exc:
        return {
            "ok": False,
            "error": (
                f"Cannot reach {base_url}. Make sure IP Webcam is started on your phone "
                f"and both devices are on the same Wi-Fi network. ({exc.reason})"
            ),
        }
    except Exception as exc:
        return {"ok": False, "error": f"Connection failed: {exc}"}

    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {
            "ok": False,
            "error": "Connected, but received an invalid video frame. Verify this is an IP Webcam URL.",
        }

    h, w = frame.shape[:2]
    return {
        "ok": True,
        "base_url": base_url,
        "video_url": f"{base_url}/video",
        "shot_url": shot_url,
        "width": int(w),
        "height": int(h),
    }


def mjpeg_stream_generator(raw_url: str) -> Generator[bytes, None, None]:
    """
    Yield real MJPEG frames from Android IP Webcam's /video stream.
    Handles brief Wi-Fi drops, camera-switch pauses, and timeouts gracefully
    without crashing the Django console with unhandled tracebacks.
    """
    base_url = normalize_base_url(raw_url)
    video_url = f"{base_url}/video"
    retries = 0

    while retries <= STREAM_MAX_RETRIES:
        req = urllib.request.Request(video_url, headers={"User-Agent": "PhytoGuardAI/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=STREAM_TIMEOUT) as stream:
                buf = bytearray()
                while True:
                    chunk = stream.read(4096)
                    if not chunk:
                        break
                    buf.extend(chunk)
                    retries = 0

                    if len(buf) > 5 * 1024 * 1024:
                        buf = buf[-1024 * 1024 :]

                    start = buf.find(b"\xff\xd8")
                    if start == -1:
                        continue
                    if start > 0:
                        del buf[:start]
                        start = 0

                    end = buf.find(b"\xff\xd9", 2)
                    if end == -1:
                        continue

                    jpg_bytes = bytes(buf[start : end + 2])
                    del buf[: end + 2]

                    arr = np.frombuffer(jpg_bytes, dtype=np.uint8)
                    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if frame is None:
                        continue

                    ok, encoded = cv2.imencode(
                        ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 88]
                    )
                    if not ok:
                        continue

                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + encoded.tobytes() + b"\r\n"
                    )
        except (GeneratorExit, BrokenPipeError, ConnectionResetError):
            return
        except (TimeoutError, socket.timeout, urllib.error.URLError, urllib.error.HTTPError, OSError):
            retries += 1
            if retries > STREAM_MAX_RETRIES:
                return
            time.sleep(0.6)
        except Exception:
            return


def capture_ip_webcam_snapshot(raw_url: str, timeout: int = DEFAULT_TIMEOUT) -> Tuple[dict, int]:
    """
    Capture a full-resolution JPEG frame from IP Webcam's /shot.jpg endpoint.
    Returns (json_dict, http_status_code).
    """
    try:
        base_url = normalize_base_url(raw_url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}, 400

    shot_url = f"{base_url}/shot.jpg"
    req = urllib.request.Request(shot_url, headers={"User-Agent": "PhytoGuardAI/1.0"})

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return {"ok": False, "error": f"Phone returned HTTP {resp.status}."}, 502
            raw_bytes = resp.read(MAX_FRAME_BYTES)
    except urllib.error.URLError as exc:
        return {
            "ok": False,
            "error": (
                f"Phone camera disconnected or unreachable at {base_url}. "
                f"Check Wi-Fi and IP Webcam app. ({exc.reason})"
            ),
        }, 502
    except Exception as exc:
        return {"ok": False, "error": f"Snapshot capture failed: {exc}"}, 502

    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        return {"ok": False, "error": "Could not decode image frame from mobile camera."}, 422

    h, w = frame.shape[:2]
    ok, encoded = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    if not ok:
        return {"ok": False, "error": "Failed to encode captured image."}, 500

    jpg_bytes = encoded.tobytes()
    b64_data = base64.b64encode(jpg_bytes).decode("ascii")
    return (
        {
            "ok": True,
            "data_url": f"data:image/jpeg;base64,{b64_data}",
            "width": int(w),
            "height": int(h),
            "size_kb": round(len(jpg_bytes) / 1024, 1),
        },
        200,
    )


def switch_ip_webcam_camera(
    raw_url: str, facing: str = "front", timeout: int = 5
) -> Tuple[dict, int]:
    """Toggle Android IP Webcam between front and back camera."""
    try:
        base_url = normalize_base_url(raw_url)
    except ValueError as exc:
        return {"ok": False, "error": str(exc)}, 400

    ffc_value = "on" if facing == "front" else "off"
    toggle_url = f"{base_url}/settings/ffc?set={ffc_value}"
    req = urllib.request.Request(toggle_url, headers={"User-Agent": "PhytoGuardAI/1.0"})

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return {"ok": False, "error": f"Phone returned HTTP {resp.status}."}, 502
    except urllib.error.URLError as exc:
        return {"ok": False, "error": f"Could not switch camera: {exc.reason}"}, 502
    except Exception as exc:
        return {"ok": False, "error": f"Could not switch camera: {exc}"}, 502

    return {"ok": True, "facing": "front" if ffc_value == "on" else "back"}, 200
