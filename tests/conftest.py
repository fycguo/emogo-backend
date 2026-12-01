"""Test fixtures: every test gets a fresh, throw-away MongoDB database (fake data only).

Needs a MongoDB server; default mongodb://127.0.0.1:27017 (override with TEST_MONGODB_URI).
"""
import os
import pathlib
import sys
import uuid

import pytest
from fastapi.testclient import TestClient
from pymongo import MongoClient

ROOT = pathlib.Path(__file__).resolve().parents[1]
FIXTURES = pathlib.Path(__file__).resolve().parent / "fixtures"
sys.path.insert(0, str(ROOT))

TEST_URI = os.environ.get("TEST_MONGODB_URI", "mongodb://127.0.0.1:27017")
os.environ["MONGODB_URI"] = TEST_URI
os.environ["MONGODB_DB"] = "emogo_test_import"

import main  # noqa: E402


@pytest.fixture
def db_name(monkeypatch):
    name = f"emogo_test_{uuid.uuid4().hex[:10]}"
    monkeypatch.setattr(main, "MONGODB_DB", name)
    monkeypatch.setattr(main, "MONGODB_URI", TEST_URI)
    yield name
    MongoClient(TEST_URI).drop_database(name)


@pytest.fixture
def client(db_name):
    main.state.indexes_ready = False
    with TestClient(main.app) as c:
        yield c


@pytest.fixture
def raw_db(db_name):
    """Synchronous handle on the same test database, for white-box assertions."""
    return MongoClient(TEST_URI, tz_aware=True)[db_name]


@pytest.fixture
def mp4_bytes():
    return (FIXTURES / "fake_vlog_1s.mp4").read_bytes()
