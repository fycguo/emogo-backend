"""EmoGo backend (HW12) -- FastAPI + MongoDB.

The EmoGo phone app (Expo / React Native) collects three kinds of
experience-sampling data and uploads them here:

    sentiments  structured, active      5-point mood rating (+ optional note)
    vlogs       unstructured, active    1-second video clip, stored in GridFS
    gps         structured, passive     latitude / longitude fixes

Design choices
--------------
* Async all the way: FastAPI ``async def`` endpoints + PyMongo's native async
  client (``AsyncMongoClient`` / ``AsyncGridFSBucket``), so a slow MongoDB
  round trip or a video upload never blocks other requests.
* Idempotent writes: every record carries a client-generated ``client_id``
  (UUID) with a unique index.  The phone keeps an offline outbox and simply
  retries until it gets 200/201, so a retry after a lost response can never
  create a duplicate (``$setOnInsert`` upsert).
* Validation at the edge: Pydantic models reject impossible values (mood 6,
  latitude 91, naive timestamps, the (0, 0) "null island", ...); uploaded
  vlogs must really be MP4/QuickTime/WebM containers and the clip length is
  read from the MP4 ``mvhd`` box on the server.
* Export on the backend (not in the app): ``/export`` is a dashboard where the
  data can be inspected and downloaded as CSV / JSON / ZIP (all videos).

Environment variables
---------------------
MONGODB_URI   MongoDB connection string (Atlas ``mongodb+srv://...``); required
              in production, defaults to a local ``mongod`` for development.
MONGODB_DB    database name (default ``emogo``).
EXPORT_KEY    optional; when set, the export page and the read APIs require
              ``?key=<EXPORT_KEY>`` (uploads from the app stay open).
DISPLAY_TZ    time zone used on the export page (default ``Asia/Taipei``).
MAX_VLOG_MB   upload size limit in MB (default 25).

Run locally:  uvicorn main:app --reload
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import hmac
import html
import io
import json
import logging
import os
import re
import struct
import zipfile
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal
from urllib.parse import quote, urlencode
from zoneinfo import ZoneInfo

from bson import ObjectId
from bson.errors import InvalidId
from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Request, Response, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, StreamingResponse
from gridfs import AsyncGridFSBucket
from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError, model_validator
from pymongo import ASCENDING, DESCENDING, AsyncMongoClient
from pymongo.errors import DuplicateKeyError, PyMongoError

APP_VERSION = "1.0.0"
STUDENT_ID = "R14250002"

MONGODB_URI = os.environ.get("MONGODB_URI", "mongodb://127.0.0.1:27017")
MONGODB_DB = os.environ.get("MONGODB_DB", "emogo")
EXPORT_KEY = os.environ.get("EXPORT_KEY", "").strip()
DISPLAY_TZ = ZoneInfo(os.environ.get("DISPLAY_TZ", "Asia/Taipei"))
MAX_VLOG_BYTES = int(float(os.environ.get("MAX_VLOG_MB", "25")) * 1024 * 1024)
DB_TIMEOUT_MS = int(os.environ.get("MONGODB_TIMEOUT_MS", "8000"))
MIN_VLOG_BYTES = 1024          # anything smaller cannot be a real video clip
MAX_LIST = 5000                # hard cap for list endpoints

KINDS = ("sentiments", "vlogs", "gps")
MOODS = {  # value -> (label, emoji, colour); 5 = best, matching the slide's green..red scale
    5: ("very positive", "😄", "#2e9d4f"),
    4: ("positive", "🙂", "#8cc63f"),
    3: ("neutral", "😐", "#f2c12e"),
    2: ("negative", "🙁", "#f28c28"),
    1: ("very negative", "😣", "#d7263d"),
}

log = logging.getLogger("emogo")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

UTC = dt.timezone.utc


# --------------------------------------------------------------------------------------
# Database lifecycle
# --------------------------------------------------------------------------------------
class State:
    client: AsyncMongoClient | None = None
    db: Any = None
    fs: AsyncGridFSBucket | None = None
    indexes_ready = False


state = State()


async def ensure_indexes() -> None:
    """Create indexes once; safe to call repeatedly (MongoDB ignores existing ones)."""
    if state.indexes_ready:
        return
    db = state.db
    for name in KINDS:
        coll = db[name]
        await coll.create_index([("client_id", ASCENDING)], unique=True, name="uniq_client_id")
        await coll.create_index([("recorded_at", ASCENDING)], name="recorded_at")
        await coll.create_index([("participant_id", ASCENDING), ("recorded_at", ASCENDING)], name="participant_time")
    state.indexes_ready = True
    log.info("indexes ready on database %r", db.name)


@asynccontextmanager
async def lifespan(_app: FastAPI):
    state.client = AsyncMongoClient(
        MONGODB_URI,
        tz_aware=True,
        tzinfo=UTC,
        serverSelectionTimeoutMS=DB_TIMEOUT_MS,
        appname=f"emogo-backend/{APP_VERSION}",
    )
    state.db = state.client[MONGODB_DB]
    state.fs = AsyncGridFSBucket(state.db, bucket_name="vlog_files")
    try:
        await state.client.admin.command("ping")
        await ensure_indexes()
    except PyMongoError as exc:  # keep serving; /health reports the problem and requests retry
        log.error("MongoDB not reachable at startup: %s", exc)
    yield
    await state.client.close()
    state.indexes_ready = False


app = FastAPI(
    title="EmoGo backend",
    version=APP_VERSION,
    summary=f"FastAPI + MongoDB backend for the EmoGo experience-sampling app ({STUDENT_ID}).",
    description=(
        "Upload endpoints are used by the EmoGo phone app; `/export` is the human-facing "
        "data-export dashboard (CSV / JSON / ZIP downloads)."
    ),
    lifespan=lifespan,
)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.exception_handler(PyMongoError)
async def _db_error(_request: Request, exc: PyMongoError):
    log.error("database error: %s", exc)
    # 503 tells the phone app "temporary problem, keep the record and retry later"
    return JSONResponse(status_code=503, content={"detail": "database unavailable, please retry"})


@app.exception_handler(RequestValidationError)
async def _validation_error(_request: Request, exc: RequestValidationError):
    # Same shape as FastAPI's default 422, minus the echoed "input" (which may be NaN -> not JSON-serialisable,
    # or a whole video upload).
    errors = [{"loc": list(e.get("loc", ())), "msg": e.get("msg", ""), "type": e.get("type", "")} for e in exc.errors()]
    return JSONResponse(status_code=422, content={"detail": errors})


async def db_ready():
    """Dependency for endpoints that touch MongoDB: retries index creation after a cold start."""
    if not state.indexes_ready:
        await ensure_indexes()
    return state.db


DB = Annotated[Any, Depends(db_ready)]


def export_guard(key: str | None = Query(None, description="Required only if the server sets EXPORT_KEY.")) -> str | None:
    if EXPORT_KEY and not hmac.compare_digest((key or "").encode(), EXPORT_KEY.encode()):
        raise HTTPException(status_code=401, detail="missing or wrong ?key=")
    return key


Guard = Annotated[str | None, Depends(export_guard)]


# --------------------------------------------------------------------------------------
# Input models
# --------------------------------------------------------------------------------------
ID_PATTERN = r"^[A-Za-z0-9_.:-]{8,80}$"
PID_PATTERN = r"^[A-Za-z0-9_.-]{1,64}$"
EARLIEST = dt.datetime(2024, 1, 1, tzinfo=UTC)


def _check_time(v: dt.datetime) -> dt.datetime:
    if v.tzinfo is None or v.utcoffset() is None:
        raise ValueError("recorded_at must include a time zone, e.g. 2026-11-27T13:00:00Z or +08:00")
    v = v.astimezone(UTC)
    if v > dt.datetime.now(UTC) + dt.timedelta(days=1):
        raise ValueError("recorded_at lies in the future")
    if v < EARLIEST:
        raise ValueError("recorded_at is implausibly old")
    return v


class DeviceInfo(BaseModel):
    model_config = ConfigDict(extra="ignore")
    model: str | None = Field(None, max_length=80, description="e.g. SM-S9260")
    os: str | None = Field(None, max_length=40, description="e.g. Android 17")
    app_version: str | None = Field(None, max_length=40)


class RecordIn(BaseModel):
    model_config = ConfigDict(extra="ignore", str_strip_whitespace=True)
    client_id: str = Field(pattern=ID_PATTERN, description="UUID generated on the phone; makes retries idempotent")
    participant_id: str = Field(pattern=PID_PATTERN, description="random per-install participant code")
    recorded_at: Annotated[dt.datetime, AfterValidator(_check_time)] = Field(
        description="ISO-8601 with time zone, when the data was captured")
    tz_offset_min: int | None = Field(None, ge=-840, le=840, description="phone's UTC offset in minutes (+480 = UTC+8)")
    checkin_id: str | None = Field(None, pattern=ID_PATTERN, description="links the mood, vlog and GPS of one check-in")
    device: DeviceInfo | None = None


class SentimentIn(RecordIn):
    mood: int = Field(ge=1, le=5, description="1 = very negative ... 5 = very positive")
    note: str | None = Field(None, max_length=500)
    trigger: Literal["notification", "manual"] | None = Field(None, description="how the check-in was started")


class GpsIn(RecordIn):
    latitude: float = Field(ge=-90, le=90, allow_inf_nan=False)
    longitude: float = Field(ge=-180, le=180, allow_inf_nan=False)
    accuracy_m: float | None = Field(None, ge=0, le=1_000_000, allow_inf_nan=False)
    altitude_m: float | None = Field(None, ge=-1000, le=20000, allow_inf_nan=False)
    speed_mps: float | None = Field(None, ge=0, le=400, allow_inf_nan=False)
    source: Literal["checkin", "background"] = "checkin"

    @model_validator(mode="after")
    def _not_null_island(self):
        if self.latitude == 0 and self.longitude == 0:
            raise ValueError("(0, 0) is the default of a failed GPS fix, not a real position")
        return self


class VlogMeta(RecordIn):
    duration_ms: int | None = Field(None, ge=0, le=600_000, description="length reported by the phone")


# --------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------
def iso(v: dt.datetime | None) -> str | None:
    if v is None:
        return None
    return v.astimezone(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def local(v: dt.datetime | None, fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    return v.astimezone(DISPLAY_TZ).strftime(fmt) if v else ""


def to_doc(rec: RecordIn) -> dict:
    doc = rec.model_dump(exclude_none=True)
    doc["received_at"] = dt.datetime.now(UTC)
    return doc


async def insert_idempotent(coll, doc: dict) -> tuple[str, bool]:
    """Insert unless a record with the same client_id exists. Returns (id, created)."""
    try:
        res = await coll.update_one({"client_id": doc["client_id"]}, {"$setOnInsert": doc}, upsert=True)
        if res.upserted_id is not None:
            return str(res.upserted_id), True
    except DuplicateKeyError:  # two concurrent retries raced; the other one won
        pass
    existing = await coll.find_one({"client_id": doc["client_id"]}, {"_id": 1})
    return str(existing["_id"]), False


def parse_oid(value: str) -> ObjectId:
    try:
        return ObjectId(value)
    except (InvalidId, TypeError):
        raise HTTPException(status_code=404, detail="not found") from None


def sniff_video(data: bytes) -> str | None:
    """Return a MIME type if the bytes look like a video container we accept."""
    if len(data) >= 12 and data[4:8] == b"ftyp":
        brand = data[8:12]
        return "video/quicktime" if brand == b"qt  " else "video/mp4"   # mp4, m4v, 3gp, mov
    if data[:4] == b"\x1a\x45\xdf\xa3":
        return "video/webm"
    return None


def mp4_duration_s(data: bytes) -> float | None:
    """Read the movie duration from the ISO-BMFF 'moov/mvhd' box (no ffmpeg needed)."""

    def boxes(buf: bytes, start: int, end: int):
        pos = start
        while pos + 8 <= end:
            size, kind = struct.unpack(">I4s", buf[pos:pos + 8])
            header = 8
            if size == 1:
                if pos + 16 > end:
                    return
                size = struct.unpack(">Q", buf[pos + 8:pos + 16])[0]
                header = 16
            elif size == 0:
                size = end - pos
            if size < header or pos + size > end:
                return
            yield kind, pos + header, pos + size
            pos += size

    try:
        for kind, body, end in boxes(data, 0, len(data)):
            if kind != b"moov":
                continue
            for sub, sbody, _send in boxes(data, body, end):
                if sub != b"mvhd":
                    continue
                version = data[sbody]
                if version == 1:
                    timescale, duration = struct.unpack(">IQ", data[sbody + 20:sbody + 32])
                else:
                    timescale, duration = struct.unpack(">II", data[sbody + 12:sbody + 20])
                return round(duration / timescale, 3) if timescale else None
    except (struct.error, IndexError):
        return None
    return None


def public_doc(kind: str, doc: dict, key: str | None = None) -> dict:
    """JSON-safe view of a stored document."""
    out: dict[str, Any] = {"id": str(doc["_id"])}
    for k, v in doc.items():
        if k in ("_id", "gridfs_id"):
            continue
        out[k] = iso(v) if isinstance(v, dt.datetime) else v
    if kind == "vlogs":
        out["file_url"] = f"/api/vlogs/{doc['_id']}/file" + (f"?key={quote(key)}" if key else "")
    if kind == "sentiments":
        out["mood_label"] = MOODS[doc["mood"]][0]
    return out


async def fetch(db, kind: str, participant_id: str | None = None, since: dt.datetime | None = None,
                until: dt.datetime | None = None, order: int = ASCENDING, limit: int = MAX_LIST) -> list[dict]:
    query: dict[str, Any] = {}
    if participant_id:
        query["participant_id"] = participant_id
    if since or until:
        query["recorded_at"] = {}
        if since:
            query["recorded_at"]["$gte"] = since
        if until:
            query["recorded_at"]["$lte"] = until
    cursor = db[kind].find(query).sort([("recorded_at", order), ("_id", order)]).limit(limit)
    return await cursor.to_list(length=limit)


async def summarize(db) -> dict:
    """Counts and time span per data type (overall and per participant)."""
    out: dict[str, Any] = {"types": {}, "participants": {}}
    for kind in KINDS:
        cursor = await db[kind].aggregate([
            {"$group": {"_id": "$participant_id", "n": {"$sum": 1},
                        "first": {"$min": "$recorded_at"}, "last": {"$max": "$recorded_at"}}},
        ])
        rows = await cursor.to_list(length=None)
        n = sum(r["n"] for r in rows)
        first = min((r["first"] for r in rows), default=None)
        last = max((r["last"] for r in rows), default=None)
        span_h = round((last - first).total_seconds() / 3600, 2) if first and last else 0.0
        out["types"][kind] = {
            "count": n, "first": iso(first), "last": iso(last), "span_hours": span_h,
            "meets_requirement": n >= 3 and span_h > 12,
        }
        for r in rows:
            p = out["participants"].setdefault(r["_id"], {})
            p[kind] = {"count": r["n"], "first": iso(r["first"]), "last": iso(r["last"])}
    return out


# --------------------------------------------------------------------------------------
# Upload API (used by the phone app)
# --------------------------------------------------------------------------------------
async def _create(db, kind: str, body, response: Response):
    items = body if isinstance(body, list) else [body]
    if len(items) > 500:
        raise HTTPException(status_code=413, detail="at most 500 records per request")
    results = []
    for rec in items:
        rid, created = await insert_idempotent(db[kind], to_doc(rec))
        results.append({"id": rid, "client_id": rec.client_id, "status": "created" if created else "duplicate"})
        log.info("%s %s %s", kind, rec.client_id, "created" if created else "duplicate")
    if isinstance(body, list):
        response.status_code = 200
        return {"created": sum(r["status"] == "created" for r in results),
                "duplicates": sum(r["status"] == "duplicate" for r in results), "results": results}
    response.status_code = 201 if results[0]["status"] == "created" else 200
    return results[0]


@app.post("/api/sentiments", tags=["upload"], status_code=201,
          summary="Store one sentiment (or a list); repeated client_id = no-op")
async def create_sentiment(body: SentimentIn | list[SentimentIn], response: Response, db: DB):
    return await _create(db, "sentiments", body, response)


@app.post("/api/gps", tags=["upload"], status_code=201,
          summary="Store one GPS fix (or a list); repeated client_id = no-op")
async def create_gps(body: GpsIn | list[GpsIn], response: Response, db: DB):
    return await _create(db, "gps", body, response)


@app.post("/api/vlogs", tags=["upload"], status_code=201,
          summary="Upload a 1-second vlog (multipart: file + metadata fields)")
async def create_vlog(
    response: Response,
    db: DB,
    file: Annotated[UploadFile, File(description="MP4 / QuickTime / WebM video")],
    client_id: Annotated[str, Form()],
    participant_id: Annotated[str, Form()],
    recorded_at: Annotated[str, Form()],
    tz_offset_min: Annotated[int | None, Form()] = None,
    checkin_id: Annotated[str | None, Form()] = None,
    duration_ms: Annotated[int | None, Form()] = None,
    device_model: Annotated[str | None, Form()] = None,
    device_os: Annotated[str | None, Form()] = None,
    app_version: Annotated[str | None, Form()] = None,
):
    try:
        device = None
        if device_model or device_os or app_version:
            device = DeviceInfo(model=device_model, os=device_os, app_version=app_version)
        meta = VlogMeta(client_id=client_id, participant_id=participant_id, recorded_at=recorded_at,
                        tz_offset_min=tz_offset_min, checkin_id=checkin_id, duration_ms=duration_ms, device=device)
    except ValidationError as exc:
        raise RequestValidationError(exc.errors(include_url=False)) from None

    existing = await db.vlogs.find_one({"client_id": meta.client_id}, {"_id": 1})
    if existing:  # retry of an upload that already succeeded
        response.status_code = 200
        return {"id": str(existing["_id"]), "client_id": meta.client_id, "status": "duplicate"}

    data = await file.read(MAX_VLOG_BYTES + 1)
    if len(data) > MAX_VLOG_BYTES:
        raise HTTPException(status_code=413, detail=f"video larger than {MAX_VLOG_BYTES // 2**20} MB")
    if len(data) < MIN_VLOG_BYTES:
        raise HTTPException(status_code=422, detail="video file is empty or truncated")
    mime = sniff_video(data)
    if mime is None:
        raise HTTPException(status_code=415, detail="file is not an MP4/QuickTime/WebM video")

    ext = {"video/mp4": "mp4", "video/quicktime": "mov", "video/webm": "webm"}[mime]
    filename = f"{meta.participant_id}_{meta.recorded_at:%Y%m%dT%H%M%SZ}_{meta.client_id[:8]}.{ext}"
    doc = to_doc(meta)
    doc.update(
        filename=filename, content_type=mime, size_bytes=len(data),
        sha256=hashlib.sha256(data).hexdigest(),
        duration_s=mp4_duration_s(data) if mime != "video/webm" else None,
        original_filename=(file.filename or "")[:120],
    )
    grid_id = await state.fs.upload_from_stream(
        filename, io.BytesIO(data), metadata={"client_id": meta.client_id, "content_type": mime})
    doc["gridfs_id"] = grid_id
    try:
        res = await db.vlogs.insert_one(doc)
    except DuplicateKeyError:  # a concurrent retry stored it first -> drop our copy
        await state.fs.delete(grid_id)
        existing = await db.vlogs.find_one({"client_id": meta.client_id}, {"_id": 1})
        response.status_code = 200
        return {"id": str(existing["_id"]), "client_id": meta.client_id, "status": "duplicate"}
    log.info("vlogs %s created (%d bytes, %ss)", meta.client_id, len(data), doc["duration_s"])
    return {"id": str(res.inserted_id), "client_id": meta.client_id, "status": "created",
            "size_bytes": len(data), "duration_s": doc["duration_s"], "sha256": doc["sha256"]}


# --------------------------------------------------------------------------------------
# Read API
# --------------------------------------------------------------------------------------
def _list_endpoint(kind: str):
    async def endpoint(db: DB, key: Guard,
                       participant_id: Annotated[str | None, Query(pattern=PID_PATTERN)] = None,
                       since: dt.datetime | None = None, until: dt.datetime | None = None,
                       order: Literal["asc", "desc"] = "desc",
                       limit: Annotated[int, Query(ge=1, le=MAX_LIST)] = 1000):
        docs = await fetch(db, kind, participant_id, since, until,
                           ASCENDING if order == "asc" else DESCENDING, limit)
        return {"count": len(docs), "items": [public_doc(kind, d, key) for d in docs]}
    endpoint.__name__ = f"list_{kind}"
    return endpoint


for _kind in KINDS:
    app.get(f"/api/{_kind}", tags=["read"], summary=f"List {_kind} (newest first by default)")(_list_endpoint(_kind))


@app.get("/api/summary", tags=["read"], summary="Counts and time span per data type and participant")
async def api_summary(db: DB, _key: Guard):
    return await summarize(db)


@app.get("/api/vlogs/{vlog_id}/file", tags=["read"], summary="Stream (or download) one vlog video; supports Range")
async def vlog_file(vlog_id: str, request: Request, db: DB, _key: Guard, download: bool = False):
    doc = await db.vlogs.find_one({"_id": parse_oid(vlog_id)})
    if not doc:
        raise HTTPException(status_code=404, detail="not found")
    grid_out = await state.fs.open_download_stream(doc["gridfs_id"])
    size = grid_out.length
    disposition = "attachment" if download else "inline"
    headers = {
        "Accept-Ranges": "bytes",
        "Content-Disposition": f'{disposition}; filename="{doc["filename"]}"',
        "Cache-Control": "public, max-age=86400, immutable",
        "ETag": f'"{doc["sha256"][:32]}"',
    }
    start, end = 0, size - 1
    status = 200
    rng = request.headers.get("range")
    if rng:
        m = re.fullmatch(r"bytes=(\d*)-(\d*)", rng.strip())
        if not m or (m.group(1) == "" and m.group(2) == ""):
            raise HTTPException(status_code=416, detail="bad Range header", headers={"Content-Range": f"bytes */{size}"})
        if m.group(1) == "":                       # suffix range: last N bytes
            start = max(0, size - int(m.group(2)))
        else:
            start = int(m.group(1))
            if m.group(2):
                end = min(int(m.group(2)), size - 1)
        if start > end or start >= size:
            raise HTTPException(status_code=416, detail="range not satisfiable", headers={"Content-Range": f"bytes */{size}"})
        status = 206
        headers["Content-Range"] = f"bytes {start}-{end}/{size}"
    headers["Content-Length"] = str(end - start + 1)
    await grid_out.seek(start)

    async def body():
        remaining = end - start + 1
        while remaining > 0:
            chunk = await grid_out.read(min(remaining, 256 * 1024))
            if not chunk:
                break
            remaining -= len(chunk)
            yield chunk

    return StreamingResponse(body(), status_code=status, media_type=doc["content_type"], headers=headers)


# --------------------------------------------------------------------------------------
# Export: CSV / JSON / ZIP downloads
# --------------------------------------------------------------------------------------
CSV_COLUMNS = {
    "sentiments": ["id", "client_id", "participant_id", "checkin_id", "recorded_at_utc", "recorded_at_local",
                   "tz_offset_min", "mood", "mood_label", "note", "trigger", "device_model", "device_os",
                   "app_version", "received_at_utc"],
    "gps": ["id", "client_id", "participant_id", "checkin_id", "recorded_at_utc", "recorded_at_local",
            "tz_offset_min", "latitude", "longitude", "accuracy_m", "altitude_m", "speed_mps", "source",
            "device_model", "device_os", "app_version", "received_at_utc"],
    "vlogs": ["id", "client_id", "participant_id", "checkin_id", "recorded_at_utc", "recorded_at_local",
              "tz_offset_min", "duration_s", "duration_ms_client", "size_bytes", "sha256", "content_type",
              "filename", "file_url", "device_model", "device_os", "app_version", "received_at_utc"],
}


def csv_row(kind: str, doc: dict, base_url: str, key: str | None) -> dict:
    dev = doc.get("device") or {}
    row = {
        "id": str(doc["_id"]), "client_id": doc["client_id"], "participant_id": doc["participant_id"],
        "checkin_id": doc.get("checkin_id", ""), "recorded_at_utc": iso(doc["recorded_at"]),
        "recorded_at_local": local(doc["recorded_at"]), "tz_offset_min": doc.get("tz_offset_min", ""),
        "device_model": dev.get("model", ""), "device_os": dev.get("os", ""),
        "app_version": dev.get("app_version", ""), "received_at_utc": iso(doc.get("received_at")),
    }
    if kind == "sentiments":
        row.update(mood=doc["mood"], mood_label=MOODS[doc["mood"]][0], note=doc.get("note", ""),
                   trigger=doc.get("trigger", ""))
    elif kind == "gps":
        row.update({k: doc.get(k, "") for k in ("latitude", "longitude", "accuracy_m", "altitude_m", "speed_mps", "source")})
    else:
        url = f"{base_url}/api/vlogs/{doc['_id']}/file?download=1" + (f"&key={quote(key)}" if key else "")
        row.update(duration_s=doc.get("duration_s", ""), duration_ms_client=doc.get("duration_ms", ""),
                   size_bytes=doc["size_bytes"], sha256=doc["sha256"], content_type=doc["content_type"],
                   filename=doc["filename"], file_url=url)
    return row


def to_csv(kind: str, docs: list[dict], base_url: str, key: str | None) -> str:
    buf = io.StringIO()
    writer = csv.DictWriter(buf, fieldnames=CSV_COLUMNS[kind], extrasaction="ignore", lineterminator="\n")
    writer.writeheader()
    for d in docs:
        writer.writerow(csv_row(kind, d, base_url, key))
    return "﻿" + buf.getvalue()   # BOM so Excel opens UTF-8 (notes may contain Chinese)


def base_url_of(request: Request) -> str:
    proto = request.headers.get("x-forwarded-proto", request.url.scheme)
    return f"{proto}://{request.headers.get('host', request.url.netloc)}"


def stamp() -> str:
    return dt.datetime.now(DISPLAY_TZ).strftime("%Y%m%d_%H%M")


@app.get("/export/{kind}.csv", tags=["export"], summary="Download one data type as CSV (UTF-8 with BOM)")
async def export_csv(kind: Literal["sentiments", "gps", "vlogs"], request: Request, db: DB, key: Guard,
                     participant_id: Annotated[str | None, Query(pattern=PID_PATTERN)] = None):
    docs = await fetch(db, kind, participant_id)
    return Response(to_csv(kind, docs, base_url_of(request), key), media_type="text/csv; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="emogo_{kind}_{stamp()}.csv"'})


@app.get("/export/{kind}.json", tags=["export"], summary="Download one data type as JSON")
async def export_json(kind: Literal["sentiments", "gps", "vlogs"], db: DB, key: Guard,
                      participant_id: Annotated[str | None, Query(pattern=PID_PATTERN)] = None):
    docs = await fetch(db, kind, participant_id)
    body = json.dumps([public_doc(kind, d, key) for d in docs], ensure_ascii=False, indent=2)
    return Response(body, media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="emogo_{kind}_{stamp()}.json"'})


@app.get("/export/emogo_all.zip", tags=["export"],
         summary="Everything in one ZIP: 3 CSV + 3 JSON + every vlog video + summary.json")
async def export_zip(request: Request, db: DB, key: Guard):
    base = base_url_of(request)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for kind in KINDS:
            docs = await fetch(db, kind)
            zf.writestr(f"{kind}.csv", to_csv(kind, docs, base, key))
            zf.writestr(f"{kind}.json", json.dumps([public_doc(kind, d, key) for d in docs], ensure_ascii=False, indent=2))
            if kind == "vlogs":
                for d in docs:
                    grid_out = await state.fs.open_download_stream(d["gridfs_id"])
                    info = zipfile.ZipInfo(f"vlogs/{d['filename']}",
                                           date_time=d["recorded_at"].astimezone(DISPLAY_TZ).timetuple()[:6])
                    info.compress_type = zipfile.ZIP_STORED   # video is already compressed
                    zf.writestr(info, await grid_out.read())
        summary = await summarize(db)
        summary["exported_at"] = iso(dt.datetime.now(UTC))
        zf.writestr("summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="emogo_all_{stamp()}.zip"'})


# --------------------------------------------------------------------------------------
# Export dashboard (HTML)
# --------------------------------------------------------------------------------------
def esc(v: Any) -> str:
    return html.escape("" if v is None else str(v))


def mood_chart(sentiments: list[dict]) -> str:
    """Inline SVG: mood (1-5) over time."""
    if not sentiments:
        return '<p class="muted">No sentiment records yet.</p>'
    w, h, pl, pr, pt, pb = 900, 240, 46, 16, 14, 34
    times = [d["recorded_at"].timestamp() for d in sentiments]
    t0, t1 = min(times), max(times)
    span = (t1 - t0) or 3600.0
    t0 -= span * 0.03
    t1 += span * 0.03

    def x(t: float) -> float:
        return pl + (t - t0) / (t1 - t0) * (w - pl - pr)

    def y(m: int) -> float:
        return pt + (5 - m) / 4 * (h - pt - pb)

    parts = [f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="Mood over time" class="chart">']
    for m in range(1, 6):
        parts.append(f'<line x1="{pl}" x2="{w - pr}" y1="{y(m):.1f}" y2="{y(m):.1f}" class="grid"/>'
                     f'<text x="{pl - 8}" y="{y(m) + 5:.1f}" text-anchor="end" class="tick">{MOODS[m][1]} {m}</text>')
    # day ticks
    day = dt.datetime.fromtimestamp(t0, DISPLAY_TZ).replace(hour=0, minute=0, second=0, microsecond=0)
    step = dt.timedelta(hours=6) if span < 3 * 86400 else dt.timedelta(days=1)
    tick = day
    while tick.timestamp() <= t1:
        if tick.timestamp() >= t0:
            tx = x(tick.timestamp())
            label = tick.strftime("%m/%d %H:%M") if step < dt.timedelta(days=1) else tick.strftime("%m/%d")
            parts.append(f'<line x1="{tx:.1f}" x2="{tx:.1f}" y1="{pt}" y2="{h - pb}" class="grid v"/>'
                         f'<text x="{tx:.1f}" y="{h - pb + 18}" text-anchor="middle" class="tick">{label}</text>')
        tick += step
    pts = " ".join(f"{x(t):.1f},{y(d['mood']):.1f}" for t, d in zip(times, sentiments))
    parts.append(f'<polyline points="{pts}" class="line"/>')
    for t, d in zip(times, sentiments):
        label, emoji, colour = MOODS[d["mood"]]
        parts.append(f'<circle cx="{x(t):.1f}" cy="{y(d["mood"]):.1f}" r="7" fill="{colour}">'
                     f'<title>{esc(local(d["recorded_at"]))} — {emoji} {d["mood"]} {label}</title></circle>')
    parts.append("</svg>")
    return "".join(parts)


PAGE_CSS = """
/* Material 3 ("Google style") tokens, shared with the EmoGo app */
:root{--bg:#f8fafd;--surface:#fff;--container:#f0f4f9;--high:#e9eef6;--text:#1f1f1f;--muted:#444746;--outline:#c4c7c5;--line:#e3e3e3;
--primary:#0b57d0;--on-primary:#fff;--tonal:#d3e3fd;--on-tonal:#041e49;--ok:#188038;--bad:#d93025;--warn:#e37400}
@media (prefers-color-scheme:dark){:root{--bg:#131314;--surface:#1e1f20;--container:#1e1f20;--high:#282a2c;--text:#e3e3e3;--muted:#c4c7c5;
--outline:#444746;--line:#333537;--primary:#a8c7fa;--on-primary:#062e6f;--tonal:#004a77;--on-tonal:#c2e7ff;--ok:#6dd58c;--bad:#f2b8b5;--warn:#ffb870}}
*{box-sizing:border-box}html{-webkit-text-size-adjust:100%}
body{margin:0;background:var(--bg);color:var(--text);font:14px/20px Roboto,"Noto Sans TC",system-ui,-apple-system,"Segoe UI",sans-serif;letter-spacing:.1px}
a{color:var(--primary);text-decoration:none}a:hover{text-decoration:underline}
.appbar{position:sticky;top:0;z-index:1000;background:var(--bg);border-bottom:1px solid var(--line)}
.appbar .in{max-width:1180px;margin:0 auto;padding:10px 16px;display:flex;align-items:center;gap:14px}
.appbar h1{font-size:22px;line-height:28px;font-weight:400;margin:0}.appbar .sub{color:var(--muted);font-size:12px;line-height:16px}
.appbar .sp{flex:1}.logo{width:40px;height:40px;flex:none}
main{max-width:1180px;margin:0 auto;padding:20px 16px 64px}
h2{font-size:22px;line-height:28px;font-weight:400;margin:0 0 16px}
.muted{color:var(--muted)}
section{background:var(--surface);border-radius:16px;padding:20px;margin-top:16px;border:1px solid var(--line)}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
.card{background:var(--container);border-radius:16px;padding:16px 18px;display:flex;flex-direction:column;gap:6px}
.card .top{display:flex;align-items:center;gap:12px}.avatar{width:40px;height:40px;border-radius:50%;background:var(--tonal);display:grid;place-items:center;font-size:20px}
.card .label{font-size:16px;line-height:24px;font-weight:500}.card .n{font-size:45px;line-height:52px;font-weight:400}
.card .meta{color:var(--muted);font-size:13px}
.chip{display:inline-flex;align-items:center;gap:6px;height:32px;padding:0 12px;border-radius:8px;font-size:14px;font-weight:500;border:1px solid}
.chip:before{content:"";width:8px;height:8px;border-radius:50%;background:currentColor}
.ok{color:var(--ok);border-color:color-mix(in srgb,var(--ok) 40%,transparent);background:color-mix(in srgb,var(--ok) 10%,transparent)}
.no{color:var(--bad);border-color:color-mix(in srgb,var(--bad) 40%,transparent);background:color-mix(in srgb,var(--bad) 10%,transparent)}
.badge{display:inline-flex}
.dl{display:flex;flex-wrap:wrap;gap:8px}
.btn{display:inline-flex;align-items:center;gap:8px;height:40px;padding:0 20px;border-radius:999px;font-weight:500;font-size:14px;background:var(--tonal);color:var(--on-tonal)}
.btn:hover{text-decoration:none;filter:brightness(.97)}.btn.primary{background:var(--primary);color:var(--on-primary)}
.btn{white-space:nowrap}.btn.text{background:transparent;color:var(--primary);padding:0 12px}
.tbl{overflow-x:auto;border:1px solid var(--line);border-radius:12px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:10px 14px;border-bottom:1px solid var(--line);text-align:left;white-space:nowrap}
tbody tr:last-child td{border-bottom:0}tbody tr:hover{background:var(--container)}
th{color:var(--muted);font-weight:500;font-size:12px;background:var(--container)}td.note{white-space:normal;min-width:180px}
.vgrid{display:grid;grid-template-columns:repeat(auto-fill,minmax(190px,1fr));gap:16px}
.vcard{border-radius:16px;overflow:hidden;background:var(--container)}
.vcard video{width:100%;aspect-ratio:9/16;max-height:300px;background:#000;display:block;object-fit:contain}
.vcard div{padding:10px 12px;font-size:13px}
#map{height:380px;border-radius:12px;border:1px solid var(--line);margin-bottom:16px}
.chart{width:100%;height:auto;margin-bottom:12px}.chart .grid{stroke:var(--line)}.chart .grid.v{stroke-dasharray:3 4}
.chart .tick{fill:var(--muted);font-size:12px}.chart .line{fill:none;stroke:var(--outline);stroke-width:2}
code{background:var(--container);padding:1px 6px;border-radius:6px;font-size:13px}
.note-p{margin:12px 0 0;color:var(--muted)}
"""


def _logo_svg() -> str:
    """The EmoGo mark (same as the app icon): five mood-coloured arcs around a blue 'record' dot."""
    colours = [c for _, (_, _, c) in sorted(MOODS.items(), reverse=True)]   # green → red
    r, c = 15.0, 2 * 3.141592653589793 * 15.0
    seg, gap = c / 5 - 4.2, 4.2
    arcs = "".join(
        f'<circle cx="20" cy="20" r="{r}" fill="none" stroke="{col}" stroke-width="5" stroke-linecap="round" '
        f'stroke-dasharray="{seg:.2f} {c - seg:.2f}" stroke-dashoffset="{-(i * (seg + gap)) + c / 4 + c / 10:.2f}"/>'
        for i, col in enumerate(colours))
    return (f'<svg class="logo" viewBox="0 0 40 40" role="img" aria-label="EmoGo">{arcs}'
            f'<circle cx="20" cy="20" r="6.5" fill="#0b57d0"/></svg>')


LOGO_SVG = _logo_svg()


@app.get("/export", response_class=HTMLResponse, tags=["export"], summary="Data-export dashboard (HTML)")
async def export_page(request: Request, db: DB, key: Guard):
    kq = f"?key={quote(key)}" if key else ""
    summary = await summarize(db)
    sentiments = await fetch(db, "sentiments")
    gps = await fetch(db, "gps")
    vlogs = await fetch(db, "vlogs")
    now = dt.datetime.now(DISPLAY_TZ)
    off = now.utcoffset().total_seconds() / 3600
    now_local = now.strftime("%Y-%m-%d %H:%M:%S") + f" (UTC{off:+g})"

    titles = {"vlogs": "🎥 Vlogs", "sentiments": "😊 Sentiments", "gps": "📍 GPS coordinates"}
    cards = []
    for kind in ("vlogs", "sentiments", "gps"):
        s = summary["types"][kind]
        badge = ('<span class="chip badge ok">≥3 records &amp; span &gt; 12 h ✓</span>' if s["meets_requirement"]
                 else '<span class="chip badge no">needs ≥3 records over &gt; 12 h</span>')
        first = local(dt.datetime.fromisoformat(s["first"])) if s["first"] else "—"
        last = local(dt.datetime.fromisoformat(s["last"])) if s["last"] else "—"
        emoji, label = titles[kind].split(" ", 1)
        cards.append(
            f'<div class="card"><div class="top"><div class="avatar">{emoji}</div><div class="label">{label}</div></div>'
            f'<div class="n">{s["count"]}</div>'
            f'<div class="meta">first {esc(first)}<br>last&nbsp; {esc(last)}<br>span <b>{s["span_hours"]:.1f} h</b></div>'
            f'<div style="margin-top:6px">{badge}</div>'
            f'<div class="dl" style="margin-top:8px"><a class="btn" href="/export/{kind}.csv{kq}">CSV</a>'
            f'<a class="btn" href="/export/{kind}.json{kq}">JSON</a></div></div>')

    # vlog cards
    vcards = []
    for d in reversed(vlogs):
        src = f"/api/vlogs/{d['_id']}/file{kq}"
        dl = f"/api/vlogs/{d['_id']}/file?download=1" + (f"&key={quote(key)}" if key else "")
        dur = f'{d["duration_s"]:.2f} s' if d.get("duration_s") is not None else "? s"
        vcards.append(
            f'<div class="vcard"><video controls preload="metadata" playsinline src="{esc(src)}#t=0.01"></video>'
            f'<div><b>{esc(local(d["recorded_at"], "%m/%d %H:%M:%S"))}</b> · {dur} · {d["size_bytes"] / 1024:.0f} KB<br>'
            f'<span class="muted">{esc(d["participant_id"])}</span> · <a href="{esc(dl)}">download</a></div></div>')
    vlog_html = f'<div class="vgrid">{"".join(vcards)}</div>' if vcards else '<p class="muted">No vlogs yet.</p>'

    srows = "".join(
        f'<tr><td>{esc(local(d["recorded_at"]))}</td><td>{MOODS[d["mood"]][1]} {d["mood"]}</td>'
        f'<td>{esc(MOODS[d["mood"]][0])}</td><td class="note">{esc(d.get("note", ""))}</td>'
        f'<td>{esc(d.get("trigger", ""))}</td><td>{esc(d["participant_id"])}</td>'
        f'<td>{esc((d.get("device") or {}).get("model", ""))}</td></tr>' for d in reversed(sentiments))
    def acc(d: dict) -> str:
        return "" if d.get("accuracy_m") is None else f'{d["accuracy_m"]:.0f}'

    grows = "".join(
        f'<tr><td>{esc(local(d["recorded_at"]))}</td><td>{d["latitude"]:.6f}</td><td>{d["longitude"]:.6f}</td>'
        f'<td>{acc(d)}</td><td>{esc(d.get("source", ""))}</td>'
        f'<td>{esc(d["participant_id"])}</td>'
        f'<td><a href="https://www.openstreetmap.org/?mlat={d["latitude"]:.6f}&amp;mlon={d["longitude"]:.6f}#map=17/'
        f'{d["latitude"]:.6f}/{d["longitude"]:.6f}" target="_blank" rel="noopener">map</a></td></tr>'
        for d in reversed(gps))
    prows = "".join(
        f'<tr><td>{esc(pid)}</td>' + "".join(
            f'<td>{p.get(k, {}).get("count", 0)}</td>' for k in ("vlogs", "sentiments", "gps")) + "</tr>"
        for pid, p in sorted(summary["participants"].items()))

    points = [{"lat": d["latitude"], "lng": d["longitude"], "t": local(d["recorded_at"]),
               "acc": d.get("accuracy_m"), "src": d.get("source", "")} for d in gps]
    points_json = json.dumps(points).replace("</", "<\\/")

    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>EmoGo data export · {STUDENT_ID}</title>
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" crossorigin="">
<link rel="preconnect" href="https://fonts.googleapis.com"><link href="https://fonts.googleapis.com/css2?family=Roboto:wght@400;500&display=swap" rel="stylesheet">
<style>{PAGE_CSS}</style></head><body>
<header class="appbar"><div class="in">{LOGO_SVG}
<div><h1>EmoGo data export</h1><div class="sub">{STUDENT_ID} · FastAPI {esc(APP_VERSION)} + MongoDB · times in {esc(str(DISPLAY_TZ))} · generated {esc(now_local)}</div></div>
<div class="sp"></div><a class="btn text" href="/docs">API docs</a></div></header><main>
<div class="cards">{"".join(cards)}</div>
<section><h2>Download everything</h2><div class="dl">
<a class="btn primary" href="/export/emogo_all.zip{kq}">⬇ All data (ZIP: 3 CSV + 3 JSON + every vlog video)</a>
<a class="btn" href="/api/summary{kq}">summary JSON</a><a class="btn" href="/docs">API docs (Swagger)</a></div>
<p class="note-p">Each record keeps the phone-side <code>recorded_at</code> (capture time) and the server-side
<code>received_at</code>; records of one check-in share a <code>checkin_id</code>. Uploads are idempotent on <code>client_id</code>.</p></section>
<section><h2>🎥 Vlogs ({len(vlogs)})</h2>{vlog_html}</section>
<section><h2>😊 Sentiments ({len(sentiments)})</h2>{mood_chart(sentiments)}
<div class="tbl"><table><thead><tr><th>recorded at</th><th>mood</th><th>label</th><th>note</th><th>trigger</th><th>participant</th><th>device</th></tr></thead>
<tbody>{srows or '<tr><td colspan="7" class="muted">No records yet.</td></tr>'}</tbody></table></div></section>
<section><h2>📍 GPS coordinates ({len(gps)})</h2><div id="map"></div>
<div class="tbl" style="margin-top:12px"><table><thead><tr><th>recorded at</th><th>latitude</th><th>longitude</th><th>accuracy (m)</th><th>source</th><th>participant</th><th></th></tr></thead>
<tbody>{grows or '<tr><td colspan="7" class="muted">No records yet.</td></tr>'}</tbody></table></div></section>
<section><h2>Participants</h2><div class="tbl"><table><thead><tr><th>participant_id</th><th>vlogs</th><th>sentiments</th><th>gps</th></tr></thead>
<tbody>{prows or '<tr><td colspan="4" class="muted">No records yet.</td></tr>'}</tbody></table></div></section>
</main>
<script type="application/json" id="pts">{points_json}</script>
<script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js" crossorigin=""></script>
<script>
(function(){{
  var pts = JSON.parse(document.getElementById('pts').textContent);
  var el = document.getElementById('map');
  if (!pts.length || typeof L === 'undefined') {{ el.style.display = pts.length ? 'block' : 'none'; if (pts.length) el.textContent = 'Map library could not load; see the table below.'; return; }}
  var map = L.map(el);
  L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{maxZoom: 19, attribution: '&copy; OpenStreetMap contributors'}}).addTo(map);
  var latlngs = pts.map(function(p){{ return [p.lat, p.lng]; }});
  if (latlngs.length > 1) L.polyline(latlngs, {{color: '#0b57d0', weight: 3, opacity: 0.55}}).addTo(map);
  pts.forEach(function(p, i){{
    L.circleMarker([p.lat, p.lng], {{radius: 7, color: i === pts.length - 1 ? '#d93025' : '#0b57d0', fillOpacity: 0.75}})
      .bindPopup('<b>' + p.t + '</b><br>' + p.lat.toFixed(6) + ', ' + p.lng.toFixed(6) + (p.acc != null ? '<br>±' + Math.round(p.acc) + ' m' : '') + '<br>' + p.src)
      .addTo(map);
  }});
  var bounds = L.latLngBounds(latlngs).pad(0.2);
  function fit(){{ map.invalidateSize(); map.fitBounds(bounds, {{maxZoom: 16}}); }}
  fit();
  // a page opened in a background tab has a 0-px map: refit once it becomes visible
  if (window.ResizeObserver) {{ var w0 = el.clientWidth; new ResizeObserver(function(){{ if (el.clientWidth !== w0) {{ w0 = el.clientWidth; fit(); }} }}).observe(el); }}
}})();
</script></body></html>"""
    return HTMLResponse(page)


# --------------------------------------------------------------------------------------
# Misc
# --------------------------------------------------------------------------------------
@app.get("/", include_in_schema=False)
async def root(key: str | None = None):
    return RedirectResponse("/export" + (f"?{urlencode({'key': key})}" if key else ""))


@app.get("/healthz", tags=["misc"], summary="Liveness only (Render health check; does not touch MongoDB)")
async def healthz():
    # Kept independent of the database so a wrong MONGODB_URI still deploys and /health can explain the problem.
    return {"ok": True, "version": APP_VERSION}


@app.get("/health", tags=["misc"], summary="Liveness + database check (used by the app and the checker)")
async def health():
    try:
        await state.client.admin.command("ping")
        await ensure_indexes()
        counts = {k: await state.db[k].estimated_document_count() for k in KINDS}
    except PyMongoError as exc:
        return JSONResponse(status_code=503, content={"ok": False, "version": APP_VERSION, "db": "down",
                                                      "detail": type(exc).__name__})
    return {"ok": True, "version": APP_VERSION, "db": "up", "database": state.db.name, "counts": counts,
            "export_key_required": bool(EXPORT_KEY), "server_time": iso(dt.datetime.now(UTC))}
