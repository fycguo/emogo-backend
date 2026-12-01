# EmoGo backend (FastAPI + MongoDB)

Backend for the EmoGo experience-sampling app (HW12, R14250002).

| Data | Kind | Stored in |
|---|---|---|
| sentiments (5-point mood + note) | structured, active | collection `sentiments` |
| vlogs (1-second video) | unstructured, active | GridFS bucket `vlog_files` + metadata in `vlogs` |
| GPS (lat, lng) | structured, passive | collection `gps` |

## Endpoints

| Method | Path | Purpose |
|---|---|---|
| POST | `/api/sentiments` | one record or a list (JSON) |
| POST | `/api/gps` | one record or a list (JSON) |
| POST | `/api/vlogs` | multipart: `file` + metadata form fields |
| GET | `/api/{sentiments,gps,vlogs}` | list (filters: `participant_id`, `since`, `until`, `order`, `limit`) |
| GET | `/api/vlogs/{id}/file` | stream / `?download=1`; supports HTTP Range |
| GET | `/api/summary` | counts + first/last time + span per type |
| GET | **`/export`** | data-export dashboard (HTML) |
| GET | `/export/{kind}.csv`, `/export/{kind}.json`, `/export/emogo_all.zip` | downloads |
| GET | `/health`, `/docs` | health check, Swagger UI |

Every record has a phone-generated `client_id` (unique index) so the app can retry uploads safely.

## Run locally

```bash
pip install -r requirements.txt
MONGODB_URI=mongodb://127.0.0.1:27017 uvicorn main:app --reload
python tools/seed_fake_data.py http://127.0.0.1:8000   # fake data, local only
python -m pytest -q tests                              # needs a local mongod
```

## Deploy (Render + MongoDB Atlas)

`render.yaml` is a Render Blueprint. Set `MONGODB_URI` (Atlas connection string) in the Render dashboard.
Optional: `EXPORT_KEY` makes `/export` and the read APIs require `?key=...`.
