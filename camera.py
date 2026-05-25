"""
Camera helpers for DroidCam (iPhone/Android) and regular webcams.

On Windows, OpenCV index 0 is often the laptop camera — not DroidCam.
Use device name matching (see list_video_devices) or run:

    python camera.py --list
    python camera.py --virtual

Recommended: connect DroidCam Client first, then CAMERA_DEVICE_NAME = "DroidCam"
"""

from __future__ import annotations

import contextlib
import os
import re
import sys
import time
from typing import Union

import cv2
import numpy as np

# Reduce OpenCV / FFmpeg console noise when probing dead URLs
os.environ.setdefault("OPENCV_LOG_LEVEL", "SILENT")
os.environ.setdefault("OPENCV_FFMPEG_LOGLEVEL", "quiet")

CAP_STREAM = cv2.CAP_FFMPEG
WARMUP_ATTEMPTS = 60
WARMUP_DELAY_SEC = 0.05
# Drop stale buffered frames (reduces Wi-Fi / DroidCam lag)
GRAB_FLUSH_COUNT = 5

CameraSource = Union[int, str]


def configure_low_latency(cap: cv2.VideoCapture, *, quality: bool = False) -> None:
    """
    Configure capture device.

    quality=True: request higher resolution (better picture, slightly more lag).
    quality=False: minimal buffer for lower latency.
    """
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if quality:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        cap.set(cv2.CAP_PROP_FPS, 24)
    else:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
        cap.set(cv2.CAP_PROP_FPS, 20)
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
    except Exception:
        pass


def configure_quality(cap: cv2.VideoCapture) -> None:
    """Prefer sharper video from the webcam / DroidCam driver."""
    configure_low_latency(cap, quality=True)


def negotiate_camera_resolution(
    cap: cv2.VideoCapture,
    sizes: tuple[tuple[int, int], ...] = ((1920, 1080), (1280, 720), (960, 540), (640, 480)),
) -> tuple[int, int]:
    """
    Ask the virtual camera for the highest resolution it accepts.

    Camo preview can look wide while the default 640x480 device mode is a tight crop.
    """
    best = (0, 0)

    for width, height in sizes:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        for _ in range(8):
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            actual_h, actual_w = frame.shape[:2]
            if actual_w * actual_h > best[0] * best[1]:
                best = (actual_w, actual_h)
            if actual_w >= int(width * 0.9) and actual_h >= int(height * 0.9):
                return actual_w, actual_h

    if best[0] > 0:
        return best

    ok, frame = cap.read()
    if ok and frame is not None:
        h, w = frame.shape[:2]
        return w, h
    return 640, 480


def fit_frame_letterbox(frame: np.ndarray, target_w: int, target_h: int) -> np.ndarray:
    """
    Scale frame to fit inside target size without cropping (shows full Camo view).

    Adds black bars if aspect ratio differs — same field of view as Camo, not zoomed in.
    """
    h, w = frame.shape[:2]
    if w == 0 or h == 0:
        return frame

    scale = min(target_w / w, target_h / h)
    new_w = max(1, int(w * scale))
    new_h = max(1, int(h * scale))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(frame, (new_w, new_h), interpolation=interp)

    if new_w == target_w and new_h == target_h:
        return resized

    canvas = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    y0 = (target_h - new_h) // 2
    x0 = (target_w - new_w) // 2
    canvas[y0 : y0 + new_h, x0 : x0 + new_w] = resized
    return canvas


def apply_camo_low_latency(cap: cv2.VideoCapture) -> None:
    """
    Camo: only shrink the driver buffer.

    Do NOT force 1280x720 here — that often turns the stream blank on Windows.
    """
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)


def has_video_content(frame: np.ndarray | None) -> bool:
    """True if the frame looks like real camera video (not empty/black)."""
    if frame is None or frame.size == 0:
        return False

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if float(gray.mean()) < 12.0:
        return False
    if float(gray.std()) < 10.0:
        return False
    return True


def find_camo_devices() -> list[tuple[int, str]]:
    """Find Camo Studio virtual camera (name usually contains 'Camo')."""
    for needle in ("Camo", "Reincubate", "iPhone"):
        matches = find_device_indices(needle)
        if matches:
            return matches
    return []


def open_camo_webcam(
    device_name_contains: str = "Camo",
    force_index: int | None = None,
) -> tuple[cv2.VideoCapture, str]:
    """
    Open Camo Studio virtual camera by name or index.

    In Camo Studio: enable virtual camera, connect iPhone, show live preview.
    Run: python camera.py --list   to see the exact device name.
    """
    errors: list[str] = []
    targets: list[tuple[int, str]] = []

    if force_index is not None:
        devices = dict(list_video_devices())
        targets.append((force_index, devices.get(force_index, f"index {force_index}")))
    else:
        targets = find_device_indices(device_name_contains)
        if not targets:
            targets = find_camo_devices()

    for index, device_name in targets:
        opened = _try_open_camo_at_index(index, device_name)
        if opened is not None:
            return opened
        errors.append(
            f"  - {device_name} (index {index}) opens but video is blank — "
            "check Camo virtual camera is ON"
        )

    # Last resort: try every camera index and pick one that shows video
    if force_index is None:
        for index, name in list_video_devices():
            if any(index == t[0] for t in targets):
                continue
            opened = _try_open_camo_at_index(index, name)
            if opened is not None:
                cap, label = opened
                print(
                    f"Note: using [{index}] {name} (set CAMO_FORCE_INDEX = {index} in main.py)",
                    file=sys.stderr,
                )
                return cap, label

    if not targets:
        errors.append(
            f'  - No camera name contains "{device_name_contains}". '
            "Run: python camera.py --list"
        )
        for index, name in list_video_devices():
            errors.append(f"      [{index}] {name}")

    raise RuntimeError(
        "Could not open Camo Studio camera.\n"
        + "\n".join(errors)
        + "\n\nFix:\n"
        "  1. Open Camo Studio on PC — connect your iPhone.\n"
        "  2. Turn ON the virtual camera in Camo (Settings / output).\n"
        "  3. You should see live video in Camo, not a black screen.\n"
        "  4. Run: python camera.py --list\n"
        "  5. Set CAMO_FORCE_INDEX to the Camo line index in main.py.\n"
        "  6. Close Zoom, Teams, OBS if they lock the camera.\n"
    )


def grab_latest_frame(
    cap: cv2.VideoCapture,
    flush_count: int = GRAB_FLUSH_COUNT,
) -> tuple[bool, np.ndarray | None]:
    """
    Read and discard buffered frames; return only the newest image.

    DroidCam over Wi-Fi often queues old frames — this keeps the view closer to live.
    """
    frame: np.ndarray | None = None
    ok = False

    for _ in range(max(1, flush_count)):
        ok_read, candidate = cap.read()
        if not ok_read or candidate is None:
            break
        ok = True
        frame = candidate

    return ok, frame

_IP_WITH_PORT = re.compile(r"^(\d{1,3}(?:\.\d{1,3}){3}):4747$")


def list_video_devices() -> list[tuple[int, str]]:
    """
    List video input devices with DirectShow index and name (Windows).

    Returns empty list if pygrabber is not installed or not on Windows.
    """
    try:
        from pygrabber.dshow_graph import FilterGraph

        names = FilterGraph().get_input_devices()
        return list(enumerate(names))
    except ImportError:
        return []
    except Exception as exc:
        print(f"Warning: could not list cameras ({exc})", file=sys.stderr)
        return []


def print_video_devices() -> None:
    """Print all cameras — use this to find DroidCam vs laptop webcam."""
    devices = list_video_devices()
    if not devices:
        print(
            "Could not list camera names. Install pygrabber:\n"
            "  pip install pygrabber\n"
            "Then run again."
        )
        return

    print("Video devices on this PC:\n")
    for index, name in devices:
        tag = ""
        name_l = name.lower()
        if "camo" in name_l:
            tag = "  <-- Camo Studio (iPhone)"
        elif "droidcam" in name_l:
            tag = "  <-- DroidCam (iPhone)"
        print(f"  [{index}]  {name}{tag}")
    print("\nCamo:  CAMERA_MODE = 'camo'   in main.py")
    print("DroidCam:  CAMERA_MODE = 'virtual'")


def _device_rank(name: str, prefer_substring: str) -> int:
    """Lower rank = try first. Prefer exact DroidCam Source over other devices."""
    name_l = name.lower()
    prefer_l = prefer_substring.lower()
    if "droidcam source" in name_l:
        return 0
    if prefer_l in name_l:
        return 1
    if "droidcam" in name_l:
        return 2
    return 99


def find_device_indices(name_contains: str) -> list[tuple[int, str]]:
    """Return (index, device_name) for devices whose name contains the substring."""
    needle = name_contains.lower().strip()
    matches = [
        (index, name)
        for index, name in list_video_devices()
        if needle in name.lower()
    ]
    matches.sort(key=lambda item: _device_rank(item[1], name_contains))
    return matches


def normalize_droidcam_host(value: str) -> str:
    value = value.strip()
    if value.lower().startswith("http://") or value.lower().startswith("https://"):
        return value

    match = _IP_WITH_PORT.match(value)
    if match:
        return match.group(1)

    return value


def droidcam_urls(wifi_ip: str | None = None, try_localhost: bool = False) -> list[str]:
    if wifi_ip:
        host = normalize_droidcam_host(wifi_ip)
        if host.startswith("http"):
            return [host]

        return [
            f"http://{host}:4747/video",
            f"http://{host}:4747/mjpegfeed",
            f"http://{host}:4747/",
        ]

    if not try_localhost:
        return []

    return [
        "http://127.0.0.1:4747/video",
        "http://127.0.0.1:4747/mjpegfeed",
        "http://localhost:4747/video",
        "http://localhost:4747/mjpegfeed",
    ]


@contextlib.contextmanager
def _quiet_ffmpeg():
    try:
        cv2.utils.logging.setLogLevel(cv2.utils.logging.LOG_LEVEL_SILENT)
    except AttributeError:
        pass
    with open(os.devnull, "w", encoding="utf-8") as devnull:
        old_stderr = sys.stderr
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stderr = old_stderr


def is_droidcam_placeholder(frame: np.ndarray) -> bool:
    """
    Detect DroidCam idle screen (black + "Start DroidCam" text, no real video).
    """
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean_brightness = float(gray.mean())
    dark_ratio = float((gray < 45).mean())

    # Mostly black frame — typical when phone camera is not started
    if mean_brightness < 55 or dark_ratio > 0.68:
        return True

    return False


def is_valid_frame(frame: np.ndarray | None, *, camo: bool = False) -> bool:
    """
    Reject blank, placeholder, green-screen, and solid-color frames.

    camo=True: relaxed rules (do not use DroidCam placeholder detection).
    """
    if frame is None or frame.size == 0:
        return False

    if not has_video_content(frame):
        return False

    if camo:
        return True

    if float(frame.std()) < 12.0:
        return False

    if is_droidcam_placeholder(frame):
        return False

    b, g, r = cv2.split(frame)
    g_mean = float(g.mean())
    r_mean = float(r.mean())
    b_mean = float(b.mean())

    # Bright green screen (common DroidCam + MSMF bug)
    if g_mean > 100 and g_mean > r_mean * 1.35 and g_mean > b_mean * 1.35:
        green_pixels = (g > r + 25) & (g > b + 25)
        if float(green_pixels.mean()) > 0.55:
            return False

    return True


def wait_for_live_video(
    cap: cv2.VideoCapture,
    *,
    max_wait_sec: float = 45.0,
    poll_interval_sec: float = 2.0,
    camo: bool = False,
) -> bool:
    """
    Block until the camera sends real frames (not placeholder / green).

    Returns True if live video appeared in time.
    """
    deadline = time.time() + max_wait_sec
    warned = False

    while time.time() < deadline:
        ok, frame = cap.read()
        if ok and is_valid_frame(frame, camo=camo):
            return True

        if not warned:
            if camo:
                print(
                    "\n>>> Waiting for Camo video...\n"
                    "    Camo Studio: iPhone connected + virtual camera ON.\n"
                    "    Preview in Camo must show live video (not black).\n",
                    flush=True,
                )
            else:
                print(
                    "\n>>> Waiting for camera video...\n"
                    "    DroidCam: tap Start on iPhone + Client shows video.\n",
                    flush=True,
                )
            warned = True

        time.sleep(poll_interval_sec)

    return False


def _warmup_read_camo(cap: cv2.VideoCapture, attempts: int = 45) -> np.ndarray | None:
    """Read until Camo returns a non-blank frame."""
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and has_video_content(frame):
            return frame
        time.sleep(0.05)
    return None


def _camo_backends() -> list[tuple[str, int]]:
    """Backend order for Camo virtual camera on Windows."""
    backends: list[tuple[str, int]] = []
    if sys.platform == "win32":
        if hasattr(cv2, "CAP_MSMF"):
            backends.append(("MSMF", cv2.CAP_MSMF))
        if hasattr(cv2, "CAP_DSHOW"):
            backends.append(("DSHOW", cv2.CAP_DSHOW))
    backends.append(("ANY", cv2.CAP_ANY))
    return backends


def _try_open_camo_at_index(index: int, device_name: str) -> tuple[cv2.VideoCapture, str] | None:
    """Try MSMF and DSHOW; keep the capture that yields real video."""
    for backend_name, backend_id in _camo_backends():
        try:
            cap = cv2.VideoCapture(index, backend_id)
        except Exception:
            continue

        if not cap.isOpened():
            cap.release()
            continue

        apply_camo_low_latency(cap)
        frame = _warmup_read_camo(cap)
        if frame is not None:
            return cap, f"Camo — {device_name} (index {index}, {backend_name})"

        cap.release()

    return None


def _index_backends(*, droidcam: bool = False) -> list[tuple[str, int]]:
    """
    Backend order for Windows.

    DroidCam: DSHOW often crashes ("can't capture by index") — try MSMF/ANY first.
    Green MSMF frames are rejected in _warmup_read.
    """
    backends: list[tuple[str, int]] = []
    if sys.platform == "win32":
        if droidcam:
            if hasattr(cv2, "CAP_MSMF"):
                backends.append(("MSMF", cv2.CAP_MSMF))
            backends.append(("ANY", cv2.CAP_ANY))
            if hasattr(cv2, "CAP_DSHOW"):
                backends.append(("DSHOW", cv2.CAP_DSHOW))
        else:
            if hasattr(cv2, "CAP_DSHOW"):
                backends.append(("DSHOW", cv2.CAP_DSHOW))
            if hasattr(cv2, "CAP_MSMF"):
                backends.append(("MSMF", cv2.CAP_MSMF))
            backends.append(("ANY", cv2.CAP_ANY))
    else:
        backends.append(("ANY", cv2.CAP_ANY))
    return backends


def _warmup_read(cap: cv2.VideoCapture, attempts: int = WARMUP_ATTEMPTS) -> bool:
    """Read until we get a real (non-green) frame."""
    for _ in range(attempts):
        ok, frame = cap.read()
        if ok and is_valid_frame(frame):
            return True
        time.sleep(WARMUP_DELAY_SEC)
    return False


def _try_open_index(
    index: int, *, droidcam: bool = False, require_live: bool = True
) -> tuple[cv2.VideoCapture, str] | None:
    """Open a camera by index; tries several Windows backends safely."""
    for backend_name, backend_id in _index_backends(droidcam=droidcam):
        try:
            cap = cv2.VideoCapture(index, backend_id)
        except Exception:
            continue

        if not cap.isOpened():
            cap.release()
            continue

        configure_low_latency(cap)

        if require_live:
            if _warmup_read(cap):
                return cap, backend_name
            cap.release()
        else:
            for _ in range(8):
                cap.read()
            return cap, backend_name

    return None


def _try_open_url(url: str, *, require_live: bool = True) -> tuple[cv2.VideoCapture, str] | None:
    """Open DroidCam HTTP stream (works while PC client is connected)."""
    with _quiet_ffmpeg():
        cap = cv2.VideoCapture(url, CAP_STREAM)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if require_live:
            if _warmup_read(cap, attempts=90):
                return cap, "FFmpeg"
            cap.release()
        else:
            for _ in range(8):
                cap.read()
            return cap, "FFmpeg"
    return None


def _try_open(source: CameraSource) -> cv2.VideoCapture | None:
    """Legacy helper — returns capture only."""
    if isinstance(source, int):
        result = _try_open_index(source)
    else:
        result = _try_open_url(str(source))
    return result[0] if result else None


def _collect_http_urls(
    wifi_ip: str | None,
    try_localhost: bool,
    direct_url: str | None = None,
) -> list[str]:
    """
    Build HTTP URLs to try.

    Wi-Fi setup: use phone IP only. localhost (127.0.0.1) only works with
    USB + DroidCam Client forwarding — it will fail on Wi-Fi-only setups.
    """
    urls: list[str] = []
    if direct_url:
        urls.append(direct_url.strip())
    if wifi_ip:
        urls.extend(droidcam_urls(wifi_ip, try_localhost=False))
    if try_localhost:
        urls.extend(droidcam_urls(None, try_localhost=True))

    seen: set[str] = set()
    unique: list[str] = []
    for url in urls:
        if url not in seen:
            seen.add(url)
            unique.append(url)
    return unique


def _try_http_fallbacks(
    errors: list[str],
    wifi_ip: str | None,
    try_localhost: bool,
    direct_url: str | None = None,
    *,
    require_live: bool = True,
) -> tuple[cv2.VideoCapture, str] | None:
    """Try DroidCam HTTP streams (phone IP first; localhost only if enabled)."""
    for url in _collect_http_urls(wifi_ip, try_localhost, direct_url):
        with _quiet_ffmpeg():
            result = _try_open_url(url, require_live=require_live)
        if result is not None:
            cap, backend = result
            return cap, f"DroidCam HTTP {url} ({backend})"
        errors.append(f"  - HTTP failed: {url}")

    return None


def open_virtual_webcam(
    device_name_contains: str = "DroidCam",
    indices: tuple[int, ...] = (1, 0, 2, 3, 4),
    allow_index_fallback: bool = False,
    try_localhost: bool = False,
    wifi_ip: str | None = None,
    force_index: int | None = None,
    prefer_http: bool = False,
    direct_url: str | None = None,
) -> tuple[cv2.VideoCapture, str]:
    """
    Open DroidCam virtual webcam, then wait for live video in main.py.

    Opens even if the first frame is black / "Start DroidCam" — you must
    start the camera on the phone while the app waits for a real picture.
    """
    errors: list[str] = []

    # 1) Virtual camera (best with DroidCam Client on Wi-Fi)
    targets: list[tuple[int, str]] = []
    if force_index is not None:
        devices = dict(list_video_devices())
        targets.append((force_index, devices.get(force_index, f"index {force_index}")))
    else:
        targets = find_device_indices(device_name_contains)

    for index, device_name in targets:
        result = _try_open_index(index, droidcam=True, require_live=False)
        if result is not None:
            cap, backend = result
            return cap, f"{device_name} (index {index}, {backend})"
        errors.append(f"  - Could not open {device_name} (index {index})")

    if not targets:
        errors.append(f'  - No device matches "{device_name_contains}". Run: python camera.py --list')

    # 2) Optional HTTP (often blocked while Client holds the stream)
    if prefer_http:
        http_result = _try_http_fallbacks(
            errors, wifi_ip, try_localhost, direct_url, require_live=False
        )
        if http_result is not None:
            return http_result

    if allow_index_fallback:
        for index in indices:
            result = _try_open_index(index, droidcam=False, require_live=False)
            if result is not None:
                cap, backend = result
                return cap, f"Webcam index {index} ({backend})"
            errors.append(f"  - index {index}")

    raise RuntimeError(
        f'Could not open camera matching "{device_name_contains}".\n'
        + "\n".join(errors)
        + "\n\nFix:\n"
        "  1. Install DroidCam Client on PC + DroidCam on iPhone.\n"
        "  2. PC Client: Wi-Fi/LAN → IP 192.168.0.107 → Start (see live video).\n"
        "  3. iPhone: tap Start until camera preview shows.\n"
        "  4. Close Zoom / Teams / OBS.\n"
        "  5. Run: python main.py  (app will wait for live video).\n"
    )


def reopen_if_green(
    cap: cv2.VideoCapture,
    current_label: str,
    wifi_ip: str | None = None,
    try_localhost: bool = False,
    direct_url: str | None = None,
) -> tuple[cv2.VideoCapture, str]:
    """If the open stream is green, release and try HTTP / DSHOW-only."""
    print("Green/invalid camera frame detected — switching source...", file=sys.stderr)
    cap.release()

    errors: list[str] = []
    http_result = _try_http_fallbacks(
        errors, wifi_ip, try_localhost, direct_url=direct_url
    )
    if http_result is not None:
        return http_result

    for index, name in find_device_indices("DroidCam"):
        result = _try_open_index(index, droidcam=True)
        if result is not None:
            c, backend = result
            return c, f"{name} (index {index}, {backend})"

    raise RuntimeError(
        f"Camera returned green screen ({current_label}) and no fallback worked.\n"
        "Ensure DroidCam Client shows live video, then set DROIDCAM_DIRECT_URL in main.py."
    )


def open_droidcam(
    wifi_ip: str | None = None,
    direct_url: str | None = None,
    try_localhost: bool = False,
    device_name_contains: str = "DroidCam",
    fallback_indices: tuple[int, ...] = (1, 0, 2),
) -> tuple[cv2.VideoCapture, str]:
    errors: list[str] = []

    if direct_url:
        urls = [direct_url.strip()]
    else:
        urls = droidcam_urls(wifi_ip, try_localhost=try_localhost)

    for url in urls:
        result = _try_open_url(url)
        if result is not None:
            cap, backend = result
            return cap, f"DroidCam ({url}, {backend})"
        errors.append(f"  - URL failed: {url}")

    try:
        return open_virtual_webcam(device_name_contains=device_name_contains)
    except RuntimeError as exc:
        errors.append(str(exc))

    for index in fallback_indices:
        result = _try_open_index(index)
        if result is not None:
            cap, backend = result
            return cap, f"Webcam index {index} ({backend})"
        errors.append(f"  - Index failed: {index}")

    raise RuntimeError("Could not open DroidCam.\n" + "\n".join(errors))


def open_camera_index(index: int) -> cv2.VideoCapture:
    cap = _try_open(index)
    if cap is None:
        raise RuntimeError(f"Could not open camera index {index}.")
    return cap


def probe_sources(
    wifi_ip: str | None = None,
    try_localhost: bool = False,
) -> None:
    print_video_devices()
    print()

    found = False
    for url in droidcam_urls(wifi_ip, try_localhost=try_localhost):
        cap = _try_open(url)
        if cap is not None:
            ok, frame = cap.read()
            w, h = (frame.shape[1], frame.shape[0]) if ok and frame is not None else (0, 0)
            print(f"  OK  {url}  ({w}x{h})")
            cap.release()
            found = True
        else:
            print(f"  --  {url}")

    for index, name in list_video_devices():
        result = _try_open_index(index)
        if result is not None:
            cap, backend = result
            ok, frame = cap.read()
            w, h = (frame.shape[1], frame.shape[0]) if ok and frame is not None else (0, 0)
            mark = " <-- DroidCam?" if "droidcam" in name.lower() else ""
            print(f"  OK  [{index}] {name}  ({w}x{h}) [{backend}]{mark}")
            cap.release()
            found = True
        else:
            print(f"  --  [{index}] {name}")

    if try_localhost or wifi_ip:
        print("\nHTTP streams:")
        http = _try_http_fallbacks([], wifi_ip, try_localhost or bool(wifi_ip))
        if http is not None:
            cap, label = http
            ok, frame = cap.read()
            w, h = (frame.shape[1], frame.shape[0]) if ok and frame is not None else (0, 0)
            print(f"  OK  {label}  ({w}x{h})")
            cap.release()
            found = True

    if not found:
        print("\nNo working source found.")
    else:
        print('\nSet CAMERA_DEVICE_NAME = "DroidCam" in main.py (not blind index 0).')


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("-")]
    flags = [a for a in sys.argv[1:] if a.startswith("-")]

    if "--list" in flags:
        print_video_devices()
        sys.exit(0)

    if "--camo" in flags:
        print("Probing Camo Studio virtual camera...\n")
        print_video_devices()
        print()
        try:
            cap, label = open_camo_webcam()
            ok, frame = cap.read()
            w, h = (frame.shape[1], frame.shape[0]) if ok and frame is not None else (0, 0)
            print(f"  OK  {label}  ({w}x{h})")
            cap.release()
            print("\nSet CAMERA_MODE = 'camo' in main.py and run: python main.py")
        except RuntimeError as exc:
            print(exc)
        sys.exit(0)

    if "--virtual" in flags:
        print("Opening DroidCam (device + HTTP fallback) — connect Client first...\n")
        print_video_devices()
        print()
        wifi = args[0] if args else None
        try:
            cap, label = open_virtual_webcam(
                try_localhost=False,
                wifi_ip=wifi,
                prefer_http=False,
                force_index=1,
            )
            if not wait_for_live_video(cap, max_wait_sec=30):
                print("  (opened but still waiting — start camera on phone, then run main.py)")
            else:
                print(f"  OK  {label}")
            ok, frame = cap.read()
            w, h = (frame.shape[1], frame.shape[0]) if ok and frame is not None else (0, 0)
            print(f"  OK  {label}  ({w}x{h})")
            cap.release()
            print("\nRun: python main.py")
        except RuntimeError as exc:
            print(exc)
        sys.exit(0)

    ip = args[0] if args else None
    localhost = "--usb" in flags
    if ip == "--usb":
        ip = None
    probe_sources(ip, try_localhost=localhost)
