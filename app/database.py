"""SpoofGate Local SQLite Database Persistence Layer.

Provides ACID persistence, WAL concurrency, indexed audit queries, and zero-leakage cancelable biometric template storage.
Zero external network or cloud dependencies. 100% on-device.
"""

import secrets
import json
import os
import sqlite3
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Tuple
import os
import tempfile
import numpy as np

from . import config

def _resolve_db_path() -> Path:
    env_p = os.environ.get("SPOOFGATE_DB_PATH")
    if env_p:
        p = Path(env_p)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p
    target_dir = config.STORE_DIR
    try:
        target_dir.mkdir(parents=True, exist_ok=True)
        test_f = target_dir / ".write_test"
        test_f.touch()
        test_f.unlink()
        return target_dir / "spoofgate.db"
    except Exception:
        # Graceful fallback for read-only serverless environments (AWS Lambda / Vercel)
        tmp_dir = Path(tempfile.gettempdir()) / "spoofgate"
        tmp_dir.mkdir(parents=True, exist_ok=True)
        return tmp_dir / "spoofgate.db"

DB_PATH = _resolve_db_path()

_local = threading.local()


def get_db(path: Optional[Path] = None) -> sqlite3.Connection:
    """Returns a thread-local SQLite connection with WAL mode and row factory."""
    target_path = str(path or DB_PATH)
    if not hasattr(_local, "connections"):
        _local.connections = {}
    if target_path not in _local.connections:
        conn = sqlite3.connect(target_path, timeout=10.0, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        # WAL mode for high concurrent read/write throughput
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        _local.connections[target_path] = conn
    return _local.connections[target_path]


def close_db(path: Optional[Path] = None):
    """Closes cached thread-local connection for a specific path or all connections."""
    if not hasattr(_local, "connections"):
        return
    if path is not None:
        target = str(path)
        conn = _local.connections.pop(target, None)
        if conn:
            try:
                conn.close()
            except Exception:
                pass
    else:
        for p, conn in list(_local.connections.items()):
            try:
                conn.close()
            except Exception:
                pass
        _local.connections.clear()


def init_db(path: Optional[Path] = None):
    """Initializes tables, indices, and migrates legacy JSON/JSONL data if present."""
    target_path = Path(path or DB_PATH)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    conn = get_db(target_path)

    with conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                user_id TEXT PRIMARY KEY,
                name TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'Employee',
                allowed_zones TEXT NOT NULL DEFAULT 'campus_gate,lab_cse,server_room',
                key_seed INTEGER NOT NULL,
                template BLOB NOT NULL,
                enrolled_at TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1
            );
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS audit_logs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                event_id TEXT UNIQUE NOT NULL,
                timestamp REAL NOT NULL,
                ts_iso TEXT NOT NULL,
                device_id TEXT NOT NULL DEFAULT 'kiosk-01',
                session_id TEXT DEFAULT '',
                zone TEXT NOT NULL DEFAULT 'campus_gate',
                user_id TEXT DEFAULT '',
                decision TEXT NOT NULL,
                reason_code TEXT NOT NULL,
                confidence REAL DEFAULT 0.0,
                p_live REAL DEFAULT 0.0,
                similarity REAL DEFAULT 0.0,
                total_ms REAL DEFAULT 0.0,
                capture_ms REAL DEFAULT 0.0,
                scenario_label TEXT DEFAULT '',
                extra_json TEXT DEFAULT '{}'
            );
        """)

        conn.execute("""
            CREATE TABLE IF NOT EXISTS offline_queue (
                event_id TEXT PRIMARY KEY,
                payload_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                is_synced INTEGER NOT NULL DEFAULT 0
            );
        """)

        # Fast indices for audit querying & filtering
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_ts ON audit_logs(timestamp DESC);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_decision ON audit_logs(decision);")
        conn.execute("CREATE INDEX IF NOT EXISTS idx_audit_user ON audit_logs(user_id);")

    # Migrate legacy templates.json and keys.json if users table is empty
    _migrate_legacy_data(conn)


def _migrate_legacy_data(conn: sqlite3.Connection):
    """Safely imports legacy flat JSON templates and attempts.jsonl into SQLite."""
    try:
        user_count = conn.execute("SELECT COUNT(*) FROM users;").fetchone()[0]
        if user_count == 0:
            tpl_path = config.STORE_DIR / "templates.json"
            key_path = config.KEYS_DIR / "keys.json"
            if tpl_path.exists() and key_path.exists():
                tpl_data = json.loads(tpl_path.read_text(encoding="utf-8"))
                key_data = json.loads(key_path.read_text(encoding="utf-8"))
                now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                with conn:
                    for uid, vec_list in tpl_data.items():
                        seed = int(key_data.get(uid, 0))
                        vec_arr = np.array(vec_list, dtype=np.float64)
                        blob = vec_arr.tobytes()
                        conn.execute("""
                            INSERT OR REPLACE INTO users 
                            (user_id, name, role, allowed_zones, key_seed, template, enrolled_at, is_active)
                            VALUES (?, ?, ?, ?, ?, ?, ?, 1);
                        """, (uid, uid.capitalize(), "Administrator" if uid in ("nithyananda", "admin") else "Staff",
                              "campus_gate,lab_cse,server_room", seed, blob, now_iso))
                print(f"[DB] Migrated {len(tpl_data)} legacy user templates into SQLite database: {DB_PATH.name}")
    except Exception as e:
        print(f"[DB] Legacy template migration warning: {e}")

    try:
        log_count = conn.execute("SELECT COUNT(*) FROM audit_logs;").fetchone()[0]
        if log_count == 0 and config.LOG_FILE.exists():
            rows = []
            with open(config.LOG_FILE, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        d = json.loads(line)
                        ev_id = d.get("event_id") or f"legacy-{secrets.token_hex(6)}"
                        ts = float(d.get("timestamp") or d.get("ts") or time.time())
                        iso = d.get("time_iso") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))
                        rows.append((
                            ev_id,
                            ts,
                            iso,
                            str(d.get("device_id") or "kiosk-01"),
                            str(d.get("session_id") or ""),
                            str(d.get("zone") or "campus_gate"),
                            str(d.get("user_id") or d.get("identity", {}).get("user_id") or ""),
                            str(d.get("decision") or "DENY"),
                            str(d.get("reason_code") or d.get("reason") or "UNKNOWN"),
                            float(d.get("confidence") or 0.0),
                            float(d.get("p_live") or 0.0),
                            float(d.get("sim") or d.get("similarity") or 0.0),
                            float(d.get("total_ms") or 0.0),
                            float(d.get("capture_ms") or 0.0),
                            str(d.get("scenario_label") or ""),
                            json.dumps(d)
                        ))
                    except Exception:
                        continue
            if rows:
                with conn:
                    conn.executemany("""
                        INSERT OR IGNORE INTO audit_logs
                        (event_id, timestamp, ts_iso, device_id, session_id, zone, user_id, decision, reason_code,
                         confidence, p_live, similarity, total_ms, capture_ms, scenario_label, extra_json)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """, rows)
                print(f"[DB] Migrated {len(rows)} legacy audit log records into SQLite database.")
    except Exception as e:
        print(f"[DB] Legacy log migration warning: {e}")


# ===================================================================
# User Management API
# ===================================================================

def db_save_user(
    user_id: str,
    key_seed: int,
    template_vec: np.ndarray,
    name: str = "",
    role: str = "Employee",
    allowed_zones: str = "campus_gate,lab_cse,server_room"
) -> bool:
    """Saves or updates an enrolled user with their cancelable template in SQLite."""
    conn = get_db()
    now_iso = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    blob = template_vec.astype(np.float64).tobytes()
    display_name = name.strip() if name and name.strip() else user_id.capitalize()
    with conn:
        conn.execute("""
            INSERT INTO users (user_id, name, role, allowed_zones, key_seed, template, enrolled_at, is_active)
            VALUES (?, ?, ?, ?, ?, ?, ?, 1)
            ON CONFLICT(user_id) DO UPDATE SET
                name = excluded.name,
                role = excluded.role,
                allowed_zones = excluded.allowed_zones,
                key_seed = excluded.key_seed,
                template = excluded.template,
                enrolled_at = excluded.enrolled_at,
                is_active = 1;
        """, (user_id.lower().strip(), display_name, role.strip(), allowed_zones.strip(), key_seed, blob, now_iso))
    return True


def db_update_user(user_id: str, name: str, role: str, allowed_zones: str) -> bool:
    """Updates user metadata (name, role, allowed_zones) in SQLite."""
    conn = get_db()
    with conn:
        cursor = conn.execute("""
            UPDATE users
            SET name = ?, role = ?, allowed_zones = ?
            WHERE user_id = ?;
        """, (name.strip(), role.strip(), allowed_zones.strip(), user_id.lower().strip()))
    return cursor.rowcount > 0


def db_delete_user(user_id: str) -> bool:
    """Permanently deletes a user and revokes their cancelable template from SQLite."""
    conn = get_db()
    with conn:
        cursor = conn.execute("DELETE FROM users WHERE user_id = ?;", (user_id.lower().strip(),))
    return cursor.rowcount > 0


def db_get_user(user_id: str) -> Optional[Dict[str, Any]]:
    """Fetches a single user record from SQLite."""
    conn = get_db()
    row = conn.execute("""
        SELECT user_id, name, role, allowed_zones, key_seed, enrolled_at, is_active
        FROM users WHERE user_id = ?;
    """, (user_id.lower().strip(),)).fetchone()
    if not row:
        return None
    return dict(row)


def db_list_users() -> List[Dict[str, Any]]:
    """Returns all enrolled users sorted by enrollment date."""
    conn = get_db()
    rows = conn.execute("""
        SELECT user_id, name, role, allowed_zones, enrolled_at, is_active
        FROM users ORDER BY enrolled_at DESC;
    """).fetchall()
    return [dict(r) for r in rows]


def db_load_all_templates() -> Dict[str, Tuple[int, np.ndarray]]:
    """Loads all active user cancelable templates into RAM for high-throughput 1:N matching."""
    conn = get_db()
    rows = conn.execute("""
        SELECT user_id, key_seed, template FROM users WHERE is_active = 1;
    """).fetchall()
    result = {}
    for r in rows:
        uid = r["user_id"]
        seed = int(r["key_seed"])
        vec = np.frombuffer(r["template"], dtype=np.float64)
        result[uid] = (seed, vec)
    return result


# ===================================================================
# Audit Logging API
# ===================================================================

def db_log_event(event: Dict[str, Any]) -> bool:
    """Inserts a structured audit event into SQLite atomically."""
    conn = get_db()
    ev_id = event.get("event_id") or f"ev-{int(time.time()*1000)}"
    ts = float(event.get("timestamp") or event.get("ts") or time.time())
    iso = event.get("time_iso") or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))
    dev = str(event.get("device_id") or "kiosk-01")
    sid = str(event.get("session_id") or "")
    zone = str(event.get("zone") or "campus_gate")
    uid = str(event.get("user_id") or event.get("identity", {}).get("user_id") or "")
    dec = str(event.get("decision") or "DENY")
    reason = str(event.get("reason_code") or event.get("reason") or "UNKNOWN")
    conf = float(event.get("confidence") or 0.0)
    p_live = float(event.get("p_live") or 0.0)
    sim = float(event.get("sim") or event.get("similarity") or 0.0)
    total_ms = float(event.get("total_ms") or 0.0)
    capture_ms = float(event.get("capture_ms") or 0.0)
    scen = str(event.get("scenario_label") or "")

    with conn:
        conn.execute("""
            INSERT OR REPLACE INTO audit_logs
            (event_id, timestamp, ts_iso, device_id, session_id, zone, user_id, decision, reason_code,
             confidence, p_live, similarity, total_ms, capture_ms, scenario_label, extra_json)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
        """, (ev_id, ts, iso, dev, sid, zone, uid, dec, reason, conf, p_live, sim, total_ms, capture_ms, scen, json.dumps(event)))
    return True


def db_get_recent_logs(limit: int = 100, decision: Optional[str] = None) -> List[Dict[str, Any]]:
    """Returns recent audit logs from SQLite for the admin dashboard."""
    conn = get_db()
    if decision:
        rows = conn.execute("""
            SELECT id, event_id, timestamp, ts_iso, device_id, session_id, zone, user_id, decision,
                   reason_code, confidence, p_live, similarity, total_ms, scenario_label
            FROM audit_logs
            WHERE decision = ?
            ORDER BY timestamp DESC LIMIT ?;
        """, (decision, limit)).fetchall()
    else:
        rows = conn.execute("""
            SELECT id, event_id, timestamp, ts_iso, device_id, session_id, zone, user_id, decision,
                   reason_code, confidence, p_live, similarity, total_ms, scenario_label
            FROM audit_logs
            ORDER BY timestamp DESC LIMIT ?;
        """, (limit,)).fetchall()
    return [dict(r) for r in rows]


def db_get_stats() -> Dict[str, Any]:
    """Computes real-time statistics from SQLite database."""
    conn = get_db()
    total_events = conn.execute("SELECT COUNT(*) FROM audit_logs;").fetchone()[0]
    total_users = conn.execute("SELECT COUNT(*) FROM users WHERE is_active = 1;").fetchone()[0]
    allow_count = conn.execute("SELECT COUNT(*) FROM audit_logs WHERE decision = 'ALLOW';").fetchone()[0]
    deny_count = conn.execute("SELECT COUNT(*) FROM audit_logs WHERE decision = 'DENY';").fetchone()[0]
    spoof_count = conn.execute("SELECT COUNT(*) FROM audit_logs WHERE reason_code = 'SPOOF_DETECTED';").fetchone()[0]
    avg_lat = conn.execute("SELECT AVG(total_ms) FROM audit_logs WHERE total_ms > 0;").fetchone()[0] or 0.0

    db_size = DB_PATH.stat().st_size if DB_PATH.exists() else 0

    return {
        "database_file": str(DB_PATH.name),
        "database_size_bytes": db_size,
        "database_size_kb": round(db_size / 1024, 1),
        "total_users": total_users,
        "total_events": total_events,
        "allow_count": allow_count,
        "deny_count": deny_count,
        "spoof_count": spoof_count,
        "avg_latency_ms": round(float(avg_lat), 2)
    }
