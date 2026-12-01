"""Fill a LOCAL EmoGo backend with fake check-ins (for testing the APIs and the export page).

    python tools/seed_fake_data.py http://127.0.0.1:8000 --checkins 6

Every fake record uses participant_id "fake-demo" and device model "FakePhone", so it can
never be mistaken for real phone data.  The script refuses non-local URLs: the public
deployment must only contain data collected by the real app.
"""
import argparse
import datetime as dt
import pathlib
import random
import sys
import urllib.parse
import uuid

import httpx

HERE = pathlib.Path(__file__).resolve().parent
VIDEO = HERE.parent / "tests" / "fixtures" / "fake_vlog_1s.mp4"
UTC = dt.timezone.utc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("base_url")
    ap.add_argument("--checkins", type=int, default=6)
    ap.add_argument("--seed", type=int, default=12)
    args = ap.parse_args()
    host = urllib.parse.urlparse(args.base_url).hostname
    if host not in ("127.0.0.1", "localhost", "testserver"):
        print("refusing to write fake data to a non-local server:", host)
        return 2

    rng = random.Random(args.seed)
    video = VIDEO.read_bytes()
    start = dt.datetime.now(UTC).replace(minute=0, second=0, microsecond=0) - dt.timedelta(days=2)
    lat, lng = 25.0174, 121.5397            # NTU campus, then a small random walk
    common = {"participant_id": "fake-demo", "tz_offset_min": 480,
              "device": {"model": "FakePhone", "os": "Android (fake)", "app_version": "seed"}}
    with httpx.Client(base_url=args.base_url, timeout=30) as c:
        for i in range(args.checkins):
            t = start + dt.timedelta(hours=9 + 5.5 * i + rng.uniform(-0.5, 0.5))
            when = t.isoformat().replace("+00:00", "Z")
            chk = str(uuid.uuid4())
            lat += rng.uniform(-0.004, 0.004)
            lng += rng.uniform(-0.004, 0.004)
            r1 = c.post("/api/sentiments", json=common | {
                "client_id": str(uuid.uuid4()), "checkin_id": chk, "recorded_at": when,
                "mood": rng.randint(1, 5), "trigger": rng.choice(["notification", "manual"]),
                "note": rng.choice(["", "fake: 上課中", "fake: lunch", "fake: tired"])})
            r2 = c.post("/api/gps", json=common | {
                "client_id": str(uuid.uuid4()), "checkin_id": chk, "recorded_at": when,
                "latitude": round(lat, 6), "longitude": round(lng, 6), "accuracy_m": rng.uniform(5, 30)})
            r3 = c.post("/api/vlogs", data={
                "client_id": str(uuid.uuid4()), "checkin_id": chk, "recorded_at": when,
                "participant_id": "fake-demo", "tz_offset_min": "480", "duration_ms": "1000",
                "device_model": "FakePhone", "device_os": "Android (fake)", "app_version": "seed"},
                files={"file": ("fake.mp4", video, "video/mp4")})
            print(when, r1.status_code, r2.status_code, r3.status_code)
    return 0


if __name__ == "__main__":
    sys.exit(main())
