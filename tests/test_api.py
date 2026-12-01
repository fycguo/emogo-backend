"""Backend tests with FAKE data (Sprint backlog item 1: "making & testing your backend APIs using fake data").

Run:  python -m pytest -q tests
"""
import asyncio
import csv
import datetime as dt
import hashlib
import io
import json
import uuid
import zipfile

import httpx
import pytest
from fastapi.testclient import TestClient

import main
from conftest import FIXTURES

UTC = dt.timezone.utc
T0 = dt.datetime.now(UTC).replace(microsecond=0) - dt.timedelta(days=2)


def cid() -> str:
    return str(uuid.uuid4())


def ts(hours: float = 0) -> str:
    return (T0 + dt.timedelta(hours=hours)).isoformat().replace("+00:00", "Z")


def sentiment(**kw):
    rec = {"client_id": cid(), "participant_id": "p-test", "recorded_at": ts(), "tz_offset_min": 480,
           "mood": 4, "trigger": "manual", "device": {"model": "FakePhone", "os": "Android 17", "app_version": "test"}}
    rec.update(kw)
    return rec


def gps(**kw):
    rec = {"client_id": cid(), "participant_id": "p-test", "recorded_at": ts(), "latitude": 25.0173,
           "longitude": 121.5398, "accuracy_m": 12.5, "source": "checkin"}
    rec.update(kw)
    return rec


def vlog_form(**kw):
    form = {"client_id": cid(), "participant_id": "p-test", "recorded_at": ts(), "duration_ms": "1000",
            "device_model": "FakePhone", "device_os": "Android 17", "app_version": "test"}
    form.update(kw)
    return form


def upload(client, data: bytes, name="clip.mp4", mime="video/mp4", **kw):
    form = vlog_form(**kw)
    return client.post("/api/vlogs", data=form, files={"file": (name, data, mime)}), form


# ---------------------------------------------------------------- health & basics
def test_health_reports_empty_database(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["ok"] is True and body["db"] == "up"
    assert body["counts"] == {"sentiments": 0, "vlogs": 0, "gps": 0}


def test_liveness_probe_does_not_need_the_database(monkeypatch):
    monkeypatch.setattr(main, "MONGODB_URI", "mongodb://127.0.0.1:27999")
    monkeypatch.setattr(main, "DB_TIMEOUT_MS", 300)
    main.state.indexes_ready = False
    with TestClient(main.app) as c:
        assert c.get("/healthz").status_code == 200       # Render keeps the deploy ...
        assert c.get("/health").status_code == 503        # ... and /health explains what is wrong


def test_root_redirects_to_export(client):
    r = client.get("/", follow_redirects=False)
    assert r.status_code in (302, 307) and r.headers["location"] == "/export"


def test_openapi_lists_all_endpoints(client):
    paths = client.get("/openapi.json").json()["paths"]
    for p in ["/api/sentiments", "/api/gps", "/api/vlogs", "/api/vlogs/{vlog_id}/file", "/api/summary",
              "/export", "/export/{kind}.csv", "/export/{kind}.json", "/export/emogo_all.zip", "/health"]:
        assert p in paths, p


# ---------------------------------------------------------------- sentiments
def test_sentiment_created_then_duplicate_is_noop(client, raw_db):
    rec = sentiment(mood=5, note="晚餐很好吃")
    r1 = client.post("/api/sentiments", json=rec)
    assert r1.status_code == 201 and r1.json()["status"] == "created"
    r2 = client.post("/api/sentiments", json=rec | {"mood": 1})        # retry with a corrupted body
    assert r2.status_code == 200 and r2.json()["status"] == "duplicate"
    assert r2.json()["id"] == r1.json()["id"]
    assert raw_db.sentiments.count_documents({}) == 1
    stored = raw_db.sentiments.find_one()
    assert stored["mood"] == 5 and stored["note"] == "晚餐很好吃"      # first write wins
    assert stored["recorded_at"] == T0 and stored["received_at"] > T0


@pytest.mark.parametrize("patch, reason", [
    ({"mood": 0}, "mood below 1"),
    ({"mood": 6}, "mood above 5"),
    ({"mood": "happy"}, "mood not a number"),
    ({"recorded_at": "2026-11-27T10:00:00"}, "naive timestamp"),
    ({"recorded_at": "2099-01-01T00:00:00Z"}, "future timestamp"),
    ({"recorded_at": "2001-01-01T00:00:00Z"}, "ancient timestamp"),
    ({"client_id": "x"}, "client_id too short"),
    ({"participant_id": "bad id!"}, "participant_id with spaces"),
    ({"note": "x" * 501}, "note too long"),
    ({"trigger": "cron"}, "unknown trigger"),
])
def test_sentiment_rejects_invalid(client, raw_db, patch, reason):
    r = client.post("/api/sentiments", json=sentiment(**patch))
    assert r.status_code == 422, reason
    assert raw_db.sentiments.count_documents({}) == 0


def test_sentiment_missing_field(client):
    rec = sentiment()
    del rec["mood"]
    assert client.post("/api/sentiments", json=rec).status_code == 422


def test_timezone_offset_is_normalised_to_utc(client, raw_db):
    client.post("/api/sentiments", json=sentiment(recorded_at="2026-11-27T21:30:00+08:00"))
    assert raw_db.sentiments.find_one()["recorded_at"] == dt.datetime(2026, 11, 27, 13, 30, tzinfo=UTC)


# ---------------------------------------------------------------- gps
def test_gps_batch_mixes_new_and_duplicate(client, raw_db):
    a, b = gps(), gps(recorded_at=ts(1), source="background")
    assert client.post("/api/gps", json=a).status_code == 201
    r = client.post("/api/gps", json=[a, b, b])
    assert r.status_code == 200
    assert (r.json()["created"], r.json()["duplicates"]) == (1, 2)
    assert raw_db.gps.count_documents({}) == 2


@pytest.mark.parametrize("patch", [{"latitude": 91}, {"latitude": -90.5}, {"longitude": 181},
                                   {"latitude": 0, "longitude": 0}, {"accuracy_m": -1}, {"source": "satellite"}])
def test_gps_rejects_impossible_values(client, raw_db, patch):
    assert client.post("/api/gps", json=gps(**patch)).status_code == 422
    assert raw_db.gps.count_documents({}) == 0


def test_gps_rejects_nan(client):
    body = json.dumps(gps()).replace("25.0173", "NaN")
    r = client.post("/api/gps", content=body, headers={"content-type": "application/json"})
    assert r.status_code == 422


# ---------------------------------------------------------------- vlogs
def test_vlog_roundtrip_is_byte_identical(client, raw_db, mp4_bytes):
    r, form = upload(client, mp4_bytes)
    assert r.status_code == 201, r.text
    body = r.json()
    assert body["sha256"] == hashlib.sha256(mp4_bytes).hexdigest()
    assert body["duration_s"] == pytest.approx(1.0, abs=0.07)       # read from the MP4 mvhd box
    meta = raw_db.vlogs.find_one()
    assert meta["content_type"] == "video/mp4" and meta["size_bytes"] == len(mp4_bytes)
    assert raw_db["vlog_files.files"].count_documents({}) == 1

    dl = client.get(f"/api/vlogs/{body['id']}/file?download=1")
    assert dl.status_code == 200 and dl.content == mp4_bytes
    assert dl.headers["content-type"] == "video/mp4"
    assert dl.headers["content-disposition"].startswith("attachment;")


def test_vlog_retry_does_not_store_twice(client, raw_db, mp4_bytes):
    r1, form = upload(client, mp4_bytes)
    r2 = client.post("/api/vlogs", data=form, files={"file": ("clip.mp4", mp4_bytes, "video/mp4")})
    assert (r1.status_code, r2.status_code) == (201, 200)
    assert r2.json()["status"] == "duplicate" and r2.json()["id"] == r1.json()["id"]
    assert raw_db.vlogs.count_documents({}) == 1
    assert raw_db["vlog_files.files"].count_documents({}) == 1


def test_vlog_range_requests(client, mp4_bytes):
    vid = upload(client, mp4_bytes)[0].json()["id"]
    url = f"/api/vlogs/{vid}/file"
    r = client.get(url, headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and r.content == mp4_bytes[:100]
    assert r.headers["content-range"] == f"bytes 0-99/{len(mp4_bytes)}"
    r = client.get(url, headers={"Range": "bytes=-50"})
    assert r.status_code == 206 and r.content == mp4_bytes[-50:]
    r = client.get(url, headers={"Range": f"bytes={len(mp4_bytes) - 10}-"})
    assert r.status_code == 206 and r.content == mp4_bytes[-10:]
    assert client.get(url, headers={"Range": f"bytes={len(mp4_bytes)}-"}).status_code == 416
    assert client.get(url, headers={"Range": "lines=1-2"}).status_code == 416


def test_vlog_other_containers_and_durations(client):
    r, _ = upload(client, (FIXTURES / "fake_vlog_2500ms_faststart.mp4").read_bytes())
    assert r.status_code == 201 and r.json()["duration_s"] == pytest.approx(2.5, abs=0.07)
    r, _ = upload(client, (FIXTURES / "fake_vlog_1s.webm").read_bytes(), name="clip.webm", mime="video/webm")
    assert r.status_code == 201 and r.json()["duration_s"] is None


@pytest.mark.parametrize("payload, status", [
    (b"this is not a video " * 100, 415),     # wrong content
    (b"\x00\x00\x00\x18ftypmp42", 422),       # truncated / too small
    (b"", 422),
])
def test_vlog_rejects_non_videos(client, raw_db, payload, status):
    r, _ = upload(client, payload)
    assert r.status_code == status
    assert raw_db.vlogs.count_documents({}) == 0
    assert raw_db["vlog_files.files"].count_documents({}) == 0


def test_vlog_size_limit(client, raw_db, mp4_bytes, monkeypatch):
    monkeypatch.setattr(main, "MAX_VLOG_BYTES", len(mp4_bytes) - 1)
    r, _ = upload(client, mp4_bytes)
    assert r.status_code == 413
    assert raw_db["vlog_files.files"].count_documents({}) == 0


def test_vlog_metadata_is_validated(client, mp4_bytes):
    r, _ = upload(client, mp4_bytes, recorded_at="yesterday")
    assert r.status_code == 422
    r, _ = upload(client, mp4_bytes, participant_id="")
    assert r.status_code == 422


def test_unknown_vlog_ids(client):
    assert client.get("/api/vlogs/not-an-id/file").status_code == 404
    assert client.get("/api/vlogs/0123456789abcdef01234567/file").status_code == 404


# ---------------------------------------------------------------- summary & export
def seed(client, mp4_bytes, hours=(0, 6.5, 13)):
    """Fake three check-ins spread over `hours` (default: 13 h apart -> requirement met)."""
    for h in hours:
        chk = cid()
        client.post("/api/sentiments", json=sentiment(recorded_at=ts(h), checkin_id=chk, mood=int(1 + h % 5)))
        client.post("/api/gps", json=gps(recorded_at=ts(h), checkin_id=chk, latitude=25.0 + h / 1000))
        upload(client, mp4_bytes, recorded_at=ts(h), checkin_id=chk)


def test_summary_span_and_requirement_flag(client, mp4_bytes):
    seed(client, mp4_bytes)
    s = client.get("/api/summary").json()
    for kind in ("sentiments", "gps", "vlogs"):
        assert s["types"][kind]["count"] == 3
        assert s["types"][kind]["span_hours"] == pytest.approx(13.0)
        assert s["types"][kind]["meets_requirement"] is True
    assert set(s["participants"]) == {"p-test"}


def test_requirement_flag_false_when_span_too_short(client, mp4_bytes):
    seed(client, mp4_bytes, hours=(0, 3, 11.9))
    s = client.get("/api/summary").json()
    assert all(not s["types"][k]["meets_requirement"] for k in ("sentiments", "gps", "vlogs"))


def test_list_endpoints_order_and_filters(client, mp4_bytes):
    seed(client, mp4_bytes)
    client.post("/api/sentiments", json=sentiment(participant_id="p-other", recorded_at=ts(20)))
    items = client.get("/api/sentiments").json()["items"]
    assert [i["recorded_at"] for i in items] == sorted((i["recorded_at"] for i in items), reverse=True)
    assert client.get("/api/sentiments?participant_id=p-other").json()["count"] == 1
    assert client.get("/api/sentiments", params={"since": ts(10)}).json()["count"] == 2
    first = client.get("/api/sentiments?order=asc&limit=1").json()["items"][0]["recorded_at"]
    assert dt.datetime.fromisoformat(first) == T0
    vlog = client.get("/api/vlogs").json()["items"][0]
    assert vlog["file_url"].startswith("/api/vlogs/") and "gridfs_id" not in vlog


def test_csv_exports(client, mp4_bytes):
    seed(client, mp4_bytes)
    for kind, n_cols in (("sentiments", 15), ("gps", 17), ("vlogs", 18)):
        r = client.get(f"/export/{kind}.csv")
        assert r.status_code == 200 and r.headers["content-type"].startswith("text/csv")
        assert "attachment" in r.headers["content-disposition"]
        text = r.content.decode("utf-8")
        assert text.startswith("﻿")
        rows = list(csv.DictReader(io.StringIO(text.lstrip("﻿"))))
        assert len(rows) == 3 and len(rows[0]) == n_cols
    rows = list(csv.DictReader(io.StringIO(client.get("/export/vlogs.csv").text.lstrip("﻿"))))
    assert rows[0]["file_url"].startswith("http://testserver/api/vlogs/")
    r = client.get(rows[0]["file_url"].replace("http://testserver", ""))
    assert r.content == mp4_bytes


def test_json_export_matches_api(client, mp4_bytes):
    seed(client, mp4_bytes)
    exported = client.get("/export/gps.json").json()
    assert len(exported) == 3 and {"latitude", "longitude", "recorded_at"} <= set(exported[0])


def test_zip_export_contains_everything(client, mp4_bytes):
    seed(client, mp4_bytes)
    r = client.get("/export/emogo_all.zip")
    assert r.status_code == 200 and r.headers["content-type"] == "application/zip"
    zf = zipfile.ZipFile(io.BytesIO(r.content))
    names = zf.namelist()
    for kind in ("sentiments", "gps", "vlogs"):
        assert f"{kind}.csv" in names and f"{kind}.json" in names
    videos = [n for n in names if n.startswith("vlogs/")]
    assert len(videos) == 3 and all(zf.read(n) == mp4_bytes for n in videos)
    assert json.loads(zf.read("summary.json"))["types"]["vlogs"]["meets_requirement"] is True


def test_export_page_renders_and_escapes_html(client, mp4_bytes):
    seed(client, mp4_bytes)
    client.post("/api/sentiments", json=sentiment(note="<script>alert(1)</script>", recorded_at=ts(14)))
    r = client.get("/export")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    page = r.text
    assert "EmoGo data export" in page and "R14250002" in page
    assert page.count("<video") == 3 and "<svg" in page and 'id="map"' in page
    assert "<script>alert(1)</script>" not in page and "&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "span &gt; 12 h ✓" in page


def test_export_page_empty_database(client):
    r = client.get("/export")
    assert r.status_code == 200 and "No vlogs yet." in r.text


def test_export_key_guard(client, mp4_bytes, monkeypatch):
    monkeypatch.setattr(main, "EXPORT_KEY", "s3cret")
    assert client.post("/api/sentiments", json=sentiment()).status_code == 201   # app uploads stay open
    for url in ("/export", "/export/sentiments.csv", "/api/sentiments", "/api/summary", "/export/emogo_all.zip"):
        assert client.get(url).status_code == 401, url
        assert client.get(url, params={"key": "wrong"}).status_code == 401, url
        assert client.get(url, params={"key": "s3cret"}).status_code == 200, url
    vid = upload(client, mp4_bytes)[0].json()["id"]
    assert client.get(f"/api/vlogs/{vid}/file").status_code == 401
    assert client.get(f"/api/vlogs/{vid}/file?key=s3cret").status_code == 200
    assert "key=s3cret" in client.get("/export?key=s3cret").text           # links keep the key
    assert client.get("/health").json()["export_key_required"] is True


# ---------------------------------------------------------------- robustness
def test_concurrent_retries_create_exactly_one_record(db_name, mp4_bytes):
    """20 simultaneous copies of the same sentiment + 5 of the same vlog (e.g. a flaky network retrying)."""
    async def run():
        main.state.indexes_ready = False
        async with main.app.router.lifespan_context(main.app):
            transport = httpx.ASGITransport(app=main.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as ac:
                rec = sentiment()
                rs = await asyncio.gather(*[ac.post("/api/sentiments", json=rec) for _ in range(20)])
                form = vlog_form()
                vs = await asyncio.gather(*[ac.post("/api/vlogs", data=form,
                                                    files={"file": ("c.mp4", mp4_bytes, "video/mp4")}) for _ in range(5)])
                counts = (await ac.get("/health")).json()["counts"]
                files = await main.state.db["vlog_files.files"].count_documents({})
                return rs, vs, counts, files

    rs, vs, counts, files = asyncio.run(run())
    assert sorted(r.status_code for r in rs) == [200] * 19 + [201]
    assert len({r.json()["id"] for r in rs}) == 1
    assert sorted(r.status_code for r in vs) == [200] * 4 + [201]
    assert counts["sentiments"] == 1 and counts["vlogs"] == 1
    assert files == 1                       # orphaned GridFS copies were cleaned up


def test_database_down_returns_503(monkeypatch):
    monkeypatch.setattr(main, "MONGODB_URI", "mongodb://127.0.0.1:27999")   # nothing listens here
    monkeypatch.setattr(main, "DB_TIMEOUT_MS", 300)
    main.state.indexes_ready = False
    with TestClient(main.app) as c:
        h = c.get("/health")
        assert h.status_code == 503 and h.json()["db"] == "down"
        r = c.post("/api/sentiments", json=sentiment())
        assert r.status_code == 503                       # app keeps the record and retries later
        assert "retry" in r.json()["detail"]


def test_mp4_parser_on_garbage():
    assert main.mp4_duration_s(b"") is None
    assert main.mp4_duration_s(b"\x00\x00\x00\x08moov") is None
    assert main.mp4_duration_s(b"\xff" * 64) is None
    assert main.sniff_video(b"\x00\x00\x00\x14ftypqt  \x00\x00\x00\x00") == "video/quicktime"
