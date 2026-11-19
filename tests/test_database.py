import os
import tempfile
import time
from pathlib import Path
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.database import (
    init_db,
    close_db,
    db_save_user,
    db_get_user,
    db_list_users,
    db_delete_user,
    db_load_all_templates,
    db_log_event,
    db_get_recent_logs,
    db_get_stats
)
from app.main import app
import app.config as config


@pytest.fixture
def temp_db():
    tmpdir = tempfile.mkdtemp()
    db_file = Path(tmpdir) / "test_spoofgate.db"
    init_db(db_file)
    yield db_file
    close_db(db_file)
    close_db()
    try:
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
    except Exception:
        pass


def test_sqlite_user_lifecycle(temp_db):
    vec = np.random.randn(128).astype(np.float64)
    vec /= np.linalg.norm(vec)
    seed = 123456789

    # 1. Save user
    db_save_user(
        user_id="testuser",
        key_seed=seed,
        template_vec=vec,
        name="Test User",
        role="Security Staff",
        allowed_zones="campus_gate,lab_cse"
    )

    # 2. Get user
    u = db_get_user("testuser")
    assert u is not None
    assert u["user_id"] == "testuser"
    assert u["name"] == "Test User"
    assert u["role"] == "Security Staff"
    assert u["allowed_zones"] == "campus_gate,lab_cse"

    # 3. Load all templates
    tpls = db_load_all_templates()
    assert "testuser" in tpls
    loaded_seed, loaded_vec = tpls["testuser"]
    assert loaded_seed == seed
    assert np.allclose(loaded_vec, vec, atol=1e-7)

    # 4. List users
    users = db_list_users()
    assert any(usr["user_id"] == "testuser" for usr in users)

    # 5. Delete user
    assert db_delete_user("testuser") is True
    assert db_get_user("testuser") is None


def test_sqlite_audit_logging(temp_db):
    current_ts = time.time() + 1000  # Ensure it is the newest entry
    event = {
        "event_id": f"test-ev-{int(current_ts)}",
        "timestamp": current_ts,
        "device_id": "kiosk-01",
        "zone": "lab_cse",
        "user_id": "nithyananda",
        "decision": "ALLOW",
        "reason_code": "LIVE_MATCH",
        "confidence": 0.98,
        "p_live": 0.95,
        "similarity": 0.65,
        "total_ms": 84.5
    }

    # 1. Log event
    assert db_log_event(event) is True

    # 2. Query logs
    logs = db_get_recent_logs(limit=10)
    assert len(logs) >= 1
    found = next((l for l in logs if l["event_id"] == event["event_id"]), None)
    assert found is not None
    assert found["decision"] == "ALLOW"
    assert found["reason_code"] == "LIVE_MATCH"
    assert found["user_id"] == "nithyananda"

    # 3. Stats
    stats = db_get_stats()
    assert stats["total_events"] >= 1
    assert stats["allow_count"] >= 1


def test_admin_api_endpoints():
    client = TestClient(app)

    # 1. Admin login valid
    r_login = client.post("/api/admin/login", json={"token": config.ADMIN_TOKEN})
    assert r_login.status_code == 200
    assert r_login.json()["ok"] is True

    # 2. Admin login invalid
    r_bad = client.post("/api/admin/login", json={"token": "wrong-token-xyz"})
    assert r_bad.status_code == 401

    # 3. Admin stats
    r_stats = client.get("/api/admin/stats", headers={"Authorization": f"Bearer {config.ADMIN_TOKEN}"})
    assert r_stats.status_code == 200
    assert "total_events" in r_stats.json()

    # 4. Admin users list
    r_users = client.get("/api/admin/users", headers={"Authorization": f"Bearer {config.ADMIN_TOKEN}"})
    assert r_users.status_code == 200
    assert "users" in r_users.json()

    # 5. Admin update user metadata & clearance
    users_list = r_users.json()["users"]
    target_uid = users_list[0]["user_id"] if users_list else "elon_musk"
    r_update = client.put(
        f"/api/admin/users/{target_uid}",
        json={"name": "Updated User Name", "role": "CEO / VIP", "allowed_zones": "campus_gate,lab_cse,server_room,executive_suite"},
        headers={"Authorization": f"Bearer {config.ADMIN_TOKEN}"}
    )
    assert r_update.status_code == 200
    assert r_update.json()["name"] == "Updated User Name"
    assert r_update.json()["role"] == "CEO / VIP"
