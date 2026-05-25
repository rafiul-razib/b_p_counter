"""
Small helper for sending confirmed passenger events to the Phase 2 backend.

The camera app should never crash if the backend is offline, so every network
error is caught and printed safely.
"""

from __future__ import annotations

import requests

API_URL = "http://localhost:5000/api/events"


def send_event_to_backend(
    event_type: str,
    track_id: int | str,
    passenger_count: int,
    total_entries: int,
    total_exits: int,
    bus_id: str = "BUS-01",
) -> None:
    """
    Send one IN/OUT event to the Node.js backend.

    This function is intentionally fire-and-forget: failures are logged, but the
    live camera app keeps running.
    """
    payload = {
        "busId": bus_id,
        "trackId": track_id,
        "eventType": event_type,
        "passengerCount": passenger_count,
        "totalEntries": total_entries,
        "totalExits": total_exits,
        "isStaff": False,
        "source": "ai-camera",
    }

    try:
        response = requests.post(API_URL, json=payload, timeout=2)
        response.raise_for_status()
        print(f"Backend saved {event_type} event for track {track_id}")
    except requests.RequestException as exc:
        print(f"Backend event send failed: {exc}")


if __name__ == "__main__":
    # Manual test:
    #   python backend_client.py
    #
    # Use this to confirm the backend and MongoDB are working without running
    # the camera app or waiting for a real line crossing.
    send_event_to_backend(
        event_type="IN",
        track_id="manual-test",
        passenger_count=1,
        total_entries=1,
        total_exits=0,
    )
