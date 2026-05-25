"""
Phase 1: Bus passenger counting prototype.

Opens a webcam (iPhone via Camo Studio or DroidCam), detects and tracks people,
counts IN/OUT crossings on a virtual horizontal line, and shows live stats.

Press 'q' to quit.
"""

from __future__ import annotations

import sys
import time

import cv2

from backend_client import send_event_to_backend
from camera import (
    apply_camo_low_latency,
    configure_quality,
    fit_frame_letterbox,
    negotiate_camera_resolution,
    grab_latest_frame,
    is_valid_frame,
    open_camera_index,
    open_camo_webcam,
    open_droidcam,
    open_virtual_webcam,
    reopen_if_green,
    wait_for_live_video,
)
from counter import (
    CountingLine,
    CrossingEvent,
    PassengerCounter,
    counting_line_from_angle,
)
from tracker import PersonTracker, TrackedPerson

# --- Camera source ---
# "camo"     = Camo Studio (iPhone) — recommended, less lag than DroidCam Wi-Fi
# "virtual"  = DroidCam virtual webcam (save for later)
# "droidcam" = DroidCam HTTP to phone IP
# "index"    = built-in laptop webcam
CAMERA_MODE = "camo"

# --- Camo Studio (active) ---
CAMO_DEVICE_NAME = "Camo"
CAMO_FORCE_INDEX: int | None = None  # set after: python camera.py --list
CAMERA_FLIP_VERTICAL = False

# --- DroidCam (keep for later — set CAMERA_MODE = "virtual") ---
DROIDCAM_WIFI_IP: str | None = "192.168.0.107"
DROIDCAM_DIRECT_URL: str | None = "http://192.168.0.107:4747/video"
DROIDCAM_TRY_LOCALHOST = False
CAMERA_DEVICE_NAME = "DroidCam"
CAMERA_FORCE_INDEX: int | None = 1
CAMERA_PREFER_HTTP = False
DROIDCAM_FLIP_VERTICAL = True

CAMERA_WAIT_FOR_VIDEO_SEC = 30
CAMERA_ALLOW_INDEX_FALLBACK = False
CAMERA_INDEX = 0

# --- Video / display size (processing canvas; Camo fills this without cropping) ---
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
# True = show full Camo frame (letterbox). False = stretch to FRAME_WIDTH x HEIGHT (can look zoomed).
FIT_FULL_FRAME = True
USE_NATIVE_RESOLUTION = False

# Rotated entry line (degrees: 0=horizontal, 90=vertical)
LINE_ANGLE_DEG = 0
LINE_CENTER_X: int | None = None
LINE_CENTER_Y: int | None = None
LINE_LENGTH: int | None = None

YOLO_MODEL = "yolov8n.pt"
CONF_THRESHOLD = 0.3
YOLO_IMGSZ = 416

# Must be 1 for reliable counting
PROCESS_EVERY_N_FRAMES = 1
# Camo: 0–1 (less lag). DroidCam Wi-Fi: 2–3
FRAME_FLUSH_COUNT = 1
SHOW_FPS = True
SHOW_DEBUG = True
COUNTING_POINT_MODE = "bottom"  # "bottom" is best for door/floor crossing lines.

# On-screen zoom (1.0 = match frame size). Use - / + only if you want a smaller/larger window.
VIEW_SCALE = 1.0

# Set at startup (shown on screen)
_camera_label = "unknown"


def _flip_vertical_for_mode() -> bool:
    if CAMERA_MODE == "camo":
        return CAMERA_FLIP_VERTICAL
    if CAMERA_MODE in ("virtual", "droidcam"):
        return DROIDCAM_FLIP_VERTICAL
    return False


def open_video_source() -> tuple[cv2.VideoCapture, str]:
    """Open Camo, DroidCam, or a plain webcam. Returns (capture, label)."""
    global _camera_label

    if CAMERA_MODE == "camo":
        cap, label = open_camo_webcam(
            device_name_contains=CAMO_DEVICE_NAME,
            force_index=CAMO_FORCE_INDEX,
        )
        _camera_label = label
        return cap, label

    if CAMERA_MODE == "virtual":
        cap, label = open_virtual_webcam(
            device_name_contains=CAMERA_DEVICE_NAME,
            allow_index_fallback=CAMERA_ALLOW_INDEX_FALLBACK,
            try_localhost=DROIDCAM_TRY_LOCALHOST,
            wifi_ip=DROIDCAM_WIFI_IP,
            force_index=CAMERA_FORCE_INDEX,
            prefer_http=CAMERA_PREFER_HTTP,
            direct_url=DROIDCAM_DIRECT_URL,
        )
        _camera_label = label
        return cap, label

    if CAMERA_MODE == "droidcam":
        cap, label = open_droidcam(
            wifi_ip=DROIDCAM_WIFI_IP,
            direct_url=DROIDCAM_DIRECT_URL,
            try_localhost=DROIDCAM_TRY_LOCALHOST,
            device_name_contains=CAMERA_DEVICE_NAME,
        )
        _camera_label = label
        return cap, label

    if CAMERA_MODE == "index":
        cap = open_camera_index(CAMERA_INDEX)
        label = f"Webcam index {CAMERA_INDEX}"
        _camera_label = label
        return cap, label

    raise ValueError(
        f'Unknown CAMERA_MODE "{CAMERA_MODE}". '
        'Use "camo", "virtual", "droidcam", or "index".'
    )


def prepare_frame(frame, target_w: int, target_h: int):
    """Fit Camo image into processing size without cropping the field of view."""
    h, w = frame.shape[:2]
    if USE_NATIVE_RESOLUTION and w == target_w and h == target_h:
        return frame
    if FIT_FULL_FRAME:
        return fit_frame_letterbox(frame, target_w, target_h)
    return cv2.resize(frame, (target_w, target_h), interpolation=cv2.INTER_LINEAR)


def build_counting_line(angle_deg: float, width: int, height: int) -> CountingLine:
    cx = LINE_CENTER_X if LINE_CENTER_X is not None else width // 2
    cy = LINE_CENTER_Y if LINE_CENTER_Y is not None else height // 2
    return counting_line_from_angle(
        width,
        height,
        angle_deg,
        center_x=cx,
        center_y=cy,
        length=LINE_LENGTH,
    )


def draw_overlay(
    frame,
    tracks: list[TrackedPerson],
    counting_line: CountingLine,
    line_angle_deg: float,
    current_count: int,
    total_in: int,
    total_out: int,
    has_tracking: bool,
) -> None:
    """Draw boxes, IDs, counting line, and statistics on the frame."""
    fh, fw = frame.shape[:2]
    p1 = (counting_line.x1, counting_line.y1)
    p2 = (counting_line.x2, counting_line.y2)

    cv2.line(frame, p1, p2, (255, 255, 0), 2)

    # Arrow on line showing entry direction (outside +1 → inside -1)
    mid_x = (counting_line.x1 + counting_line.x2) // 2
    mid_y = (counting_line.y1 + counting_line.y2) // 2
    dx = counting_line.x2 - counting_line.x1
    dy = counting_line.y2 - counting_line.y1
    length = max((dx * dx + dy * dy) ** 0.5, 1.0)
    nx, ny = -dy / length, dx / length
    tip = (int(mid_x + nx * 28), int(mid_y + ny * 28))
    cv2.arrowedLine(frame, (mid_x, mid_y), tip, (0, 200, 255), 2, tipLength=0.35)

    label_x = min(counting_line.x1, counting_line.x2, fw - 140)
    label_y = min(counting_line.y1, counting_line.y2) - 8
    cv2.putText(
        frame,
        f"ENTRY LINE ({line_angle_deg:.0f}deg)",
        (max(5, label_x), max(15, label_y)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (255, 255, 0),
        1,
        cv2.LINE_8,
    )
    cv2.putText(
        frame,
        "IN ->",
        (tip[0] - 10, tip[1] + 5),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (0, 200, 255),
        1,
        cv2.LINE_8,
    )
    cv2.putText(
        frame,
        "OUTSIDE",
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1,
        cv2.LINE_8,
    )
    cv2.putText(
        frame,
        "INSIDE",
        (fw - 75, fh - 10),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1,
        cv2.LINE_8,
    )

    for person in tracks:
        color = (0, 255, 0)
        cv2.rectangle(frame, (person.x1, person.y1), (person.x2, person.y2), color, 2)
        label = f"ID {person.track_id} ({person.confidence:.2f})"
        cv2.putText(
            frame,
            label,
            (person.x1, max(person.y1 - 8, 15)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            color,
            1,
            cv2.LINE_AA,
        )
        cx, cy = int(person.center_x), int(person.center_y)
        cv2.circle(frame, (cx, cy), 4, (0, 0, 255), -1)
        if COUNTING_POINT_MODE == "bottom":
            bx, by = int(person.bottom_x), int(person.bottom_y)
            cv2.circle(frame, (bx, by), 5, (255, 0, 255), -1)

    # Stats panel
    stats_y = 30
    lines = [
        f"Passengers on board: {current_count}",
        f"Total entries (IN):  {total_in}",
        f"Total exits (OUT):   {total_out}",
        f"Camera: {_camera_label}",
    ]
    if SHOW_DEBUG:
        lines.append(f"People detected: {len(tracks)}")
        lines.append(f"Counting point: {COUNTING_POINT_MODE}")
    if not has_tracking and tracks:
        lines.append("Waiting for track IDs...")

    for i, text in enumerate(lines):
        cv2.putText(
            frame,
            text,
            (10, stats_y + i * 28),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )


def main() -> int:
    print("Bus Passenger Counter — Phase 1")
    print(f"Camera mode: {CAMERA_MODE}. Press 'q' to quit.")
    if CAMERA_MODE == "camo":
        print("Camo Studio: enable virtual camera + iPhone connected in Camo.")
        print("Run: python camera.py --list   to find the Camo device index.")
    elif CAMERA_MODE == "virtual":
        print("DroidCam: connect Client + iPhone (CAMERA_MODE = 'virtual').")
    elif CAMERA_MODE == "droidcam" and DROIDCAM_WIFI_IP:
        print(f"DroidCam HTTP IP: {DROIDCAM_WIFI_IP}")
    elif CAMERA_MODE == "droidcam":
        print("DroidCam: USB/localhost (set DROIDCAM_TRY_LOCALHOST = True)")
    print("Entry = cross line in arrow direction (outside -> inside).")
    print("Keys: [ / ] = rotate line,  - / + = zoom view,  i = swap IN/OUT,  q = quit.")
    print(
        f"Performance: {FRAME_WIDTH}x{FRAME_HEIGHT}, YOLO imgsz={YOLO_IMGSZ}, "
        f"AI every {PROCESS_EVERY_N_FRAMES} frame(s)."
    )
    try:
        cap, camera_label = open_video_source()
        _camera_label = camera_label
        print(f"Opened: {camera_label}")

        if not wait_for_live_video(
            cap, max_wait_sec=CAMERA_WAIT_FOR_VIDEO_SEC, camo=(CAMERA_MODE == "camo")
        ):
            hint = (
                "Error: No live video.\n"
                "  • Camo: iPhone connected in Camo Studio, virtual camera ON\n"
                "  • DroidCam: tap Start on phone + Client shows video\n"
            )
            print(hint, file=sys.stderr)
            cap.release()
            return 1

        if CAMERA_MODE == "camo":
            apply_camo_low_latency(cap)
            cam_w, cam_h = negotiate_camera_resolution(cap)
            print(f"Camo capture resolution: {cam_w}x{cam_h}")
        else:
            configure_quality(cap)
        print("Live video OK.")
    except (RuntimeError, ValueError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    cv2.setUseOptimized(True)

    tracker = PersonTracker(
        model_path=YOLO_MODEL,
        conf_threshold=CONF_THRESHOLD,
        imgsz=YOLO_IMGSZ,
    )

    line_angle = float(LINE_ANGLE_DEG)
    counting_line: CountingLine | None = None
    passenger_counter: PassengerCounter | None = None
    frame_w, frame_h = FRAME_WIDTH, FRAME_HEIGHT

    window_name = "Bus Passenger Counter"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    bad_frame_streak = 0
    green_recovery_done = False
    fps_smooth = 0.0
    fps_last_time = time.perf_counter()
    view_scale = float(VIEW_SCALE)

    try:
        while True:
            if CAMERA_MODE == "camo" and FRAME_FLUSH_COUNT <= 1:
                success, frame = cap.read()
            else:
                success, frame = grab_latest_frame(cap, flush_count=FRAME_FLUSH_COUNT)
            if not success or frame is None:
                print("Warning: Could not read frame from camera. Retrying...")
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue

            frame = prepare_frame(frame, FRAME_WIDTH, FRAME_HEIGHT)

            if _flip_vertical_for_mode():
                frame = cv2.flip(frame, 0)

            frame_h, frame_w = frame.shape[:2]
            if counting_line is None:
                counting_line = build_counting_line(line_angle, frame_w, frame_h)
                passenger_counter = PassengerCounter(
                    counting_line,
                    point_mode=COUNTING_POINT_MODE,
                )
                cv2.resizeWindow(window_name, frame_w, frame_h)

            frame_ok = is_valid_frame(frame, camo=(CAMERA_MODE == "camo"))
            if not frame_ok:
                bad_frame_streak += 1
                if CAMERA_MODE == "camo":
                    cv2.putText(
                        frame,
                        "No video - open Camo Studio, enable virtual camera",
                        (10, frame_h - 20),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 0, 255),
                        2,
                        cv2.LINE_8,
                    )
                if (
                    CAMERA_MODE != "camo"
                    and bad_frame_streak >= 20
                    and not green_recovery_done
                ):
                    try:
                        cap, camera_label = reopen_if_green(
                            cap,
                            camera_label,
                            wifi_ip=DROIDCAM_WIFI_IP,
                            try_localhost=DROIDCAM_TRY_LOCALHOST,
                            direct_url=DROIDCAM_DIRECT_URL,
                        )
                        _camera_label = camera_label
                        print(f"Switched to: {camera_label}")
                        green_recovery_done = True
                        bad_frame_streak = 0
                        continue
                    except RuntimeError as exc:
                        print(f"Error: {exc}", file=sys.stderr)
                if CAMERA_MODE == "camo":
                    cv2.imshow(window_name, frame)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        break
                    continue

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                continue

            bad_frame_streak = 0

            try:
                tracks = tracker.update(frame)
            except Exception as exc:
                print(f"Tracking error: {exc}", file=sys.stderr)
                tracks = []

            active_ids = {p.track_id for p in tracks}
            has_tracking = len(active_ids) > 0

            assert passenger_counter is not None
            crossings = passenger_counter.process_tracks(tracks, active_ids)

            for track_id, event in crossings:
                direction = "ENTRY" if event == CrossingEvent.IN else "EXIT"
                print(f"Track ID {track_id}: {direction}")

                # Phase 2: send only confirmed crossing events to the backend.
                send_event_to_backend(
                    event_type=event.value,
                    track_id=track_id,
                    passenger_count=passenger_counter.current_count,
                    total_entries=passenger_counter.total_entries,
                    total_exits=passenger_counter.total_exits,
                )

            draw_overlay(
                frame,
                tracks,
                counting_line,
                line_angle,
                passenger_counter.current_count,
                passenger_counter.total_entries,
                passenger_counter.total_exits,
                has_tracking,
            )

            if SHOW_FPS:
                now = time.perf_counter()
                dt = now - fps_last_time
                fps_last_time = now
                if dt > 0:
                    instant_fps = 1.0 / dt
                    fps_smooth = instant_fps if fps_smooth == 0 else fps_smooth * 0.85 + instant_fps * 0.15
                cv2.putText(
                    frame,
                    f"FPS: {fps_smooth:.1f}",
                    (frame_w - 110, frame_h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (180, 180, 180),
                    1,
                    cv2.LINE_8,
                )

            display = frame
            if abs(view_scale - 1.0) > 0.01:
                dw = max(160, int(frame_w * view_scale))
                dh = max(120, int(frame_h * view_scale))
                interp = cv2.INTER_AREA if view_scale < 1.0 else cv2.INTER_LINEAR
                display = cv2.resize(frame, (dw, dh), interpolation=interp)

            cv2.putText(
                display,
                f"View zoom: {view_scale:.1f}x  (- / = keys)",
                (10, display.shape[0] - 8),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.4,
                (160, 160, 160),
                1,
                cv2.LINE_8,
            )
            cv2.imshow(window_name, display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key in (ord("-"), ord("_")):
                view_scale = max(0.4, view_scale - 0.1)
            elif key in (ord("="), ord("+")):
                view_scale = min(2.0, view_scale + 0.1)
            if key == ord("[") and passenger_counter is not None:
                line_angle = (line_angle - 5) % 360
                counting_line = build_counting_line(line_angle, frame_w, frame_h)
                passenger_counter.set_line(counting_line)
            elif key == ord("]") and passenger_counter is not None:
                line_angle = (line_angle + 5) % 360
                counting_line = build_counting_line(line_angle, frame_w, frame_h)
                passenger_counter.set_line(counting_line)
            elif key == ord("i") and passenger_counter is not None:
                passenger_counter.swap_direction()
                print("Swapped IN/OUT direction.")
    finally:
        cap.release()
        cv2.destroyAllWindows()

    if passenger_counter is not None:
        print(
            f"Session ended. On board: {passenger_counter.current_count}, "
            f"entries: {passenger_counter.total_entries}, "
            f"exits: {passenger_counter.total_exits}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
