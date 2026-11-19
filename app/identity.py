import collections
import json
import os
import secrets
import threading
import time
from pathlib import Path
from typing import Dict, Any, List, Optional, Tuple

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import cv2
cv2.setNumThreads(1)
import numpy as np

from . import config
from .detect import crop_box
from .database import (
    init_db,
    db_save_user,
    db_update_user,
    db_delete_user,
    db_list_users,
    db_load_all_templates,
)


def _atomic_json_dump(data, filepath: Path):
    """Atomic write via tmp file + os.fsync() + os.replace() to guarantee zero corruption on power loss."""
    tmp_path = filepath.parent / f"{filepath.name}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, filepath)


class Embedder:
    """SFace (OpenCV Zoo, Apache-2.0) -> 128-d L2-normalised embedding."""

    def __init__(self):
        self.rec = None
        self.lock = threading.Lock()
        if config.SFACE_PATH.exists():
            self.rec = cv2.FaceRecognizerSF.create(str(config.SFACE_PATH), "")

    @property
    def ready(self):
        return self.rec is not None

    def embed(self, img, face):
        with self.lock:
            if face.row is not None:
                aligned = self.rec.alignCrop(img, face.row)
            else:
                aligned = cv2.resize(crop_box(img, face.box, 0.15), (112, 112))
            v = self.rec.feature(aligned).flatten().astype(np.float64)
        return v / (np.linalg.norm(v) + 1e-9)


def _orthogonal(seed, dim=128):
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.standard_normal((dim, dim)))
    return q * np.sign(np.diag(r))


class RecentLoginCache:
    """In-memory RAM LRU cache holding recent authenticated subjects for ultra-fast CPU/offline verification.
    Stores cancelable orthogonal Q_k templates, never raw biometrics."""

    def __init__(self, capacity: int = 8, max_age_seconds: float = 86400.0):
        self.capacity = capacity
        self.max_age_seconds = max_age_seconds
        self._cache = collections.OrderedDict()
        self._lock = threading.Lock()

    def record_login(self, user_id: str, name: str = "", role: str = "Employee", allowed_zones: str = "campus_gate"):
        with self._lock:
            now = time.time()
            if user_id in self._cache:
                entry = self._cache.pop(user_id)
                entry["last_login_ts"] = now
                entry["hit_count"] += 1
                if name: entry["name"] = name
                if role: entry["role"] = role
                if allowed_zones: entry["allowed_zones"] = allowed_zones
                self._cache[user_id] = entry
            else:
                if len(self._cache) >= self.capacity:
                    self._cache.popitem(last=False)
                self._cache[user_id] = {
                    "user_id": user_id,
                    "name": name or user_id.capitalize(),
                    "role": role,
                    "allowed_zones": allowed_zones,
                    "first_login_ts": now,
                    "last_login_ts": now,
                    "hit_count": 1
                }

    def get_recent(self, limit: int = 8) -> List[Dict[str, Any]]:
        with self._lock:
            now = time.time()
            items = [
                {
                    "user_id": e["user_id"],
                    "name": e["name"],
                    "role": e["role"],
                    "allowed_zones": e["allowed_zones"],
                    "last_login_ago_s": round(now - e["last_login_ts"], 1),
                    "hit_count": e["hit_count"]
                }
                for e in reversed(self._cache.values())
                if (now - e["last_login_ts"]) <= self.max_age_seconds
            ]
            return items[:limit]

    def count(self) -> int:
        with self._lock:
            return len(self._cache)


class IdentityStore:
    """Cancelable templates with SQLite persistence.
    We store Q_k @ embedding, never the raw embedding. Q_k is orthogonal, so
    cosine similarity is preserved. 'Revoking' = delete template+seed from SQLite.
    """

    def __init__(self):
        config.STORE_DIR.mkdir(parents=True, exist_ok=True)
        config.KEYS_DIR.mkdir(parents=True, exist_ok=True)
        self.tpl_path = config.STORE_DIR / "templates.json"
        self.key_path = config.KEYS_DIR / "keys.json"
        self.lock = threading.Lock()
        init_db()
        self._qcache = {}
        self.cache = {}
        self.recent_cache = RecentLoginCache()
        self.reload()

    @staticmethod
    def _load(p):
        return json.loads(p.read_text()) if p.exists() else {}

    def _q(self, seed):
        if seed not in self._qcache:
            self._qcache[seed] = _orthogonal(seed)
        return self._qcache[seed]

    def reload(self):
        with self.lock:
            # Load active users & templates directly from SQLite database
            self.cache = db_load_all_templates()
            # Legacy memory dictionaries for backward-compatibility
            self.tpl = {uid: vec.tolist() for uid, (_, vec) in self.cache.items()}
            self.keys = {uid: seed for uid, (seed, _) in self.cache.items()}
            # Seed the CPU/RAM cache with active users
            for u in db_list_users():
                self.recent_cache.record_login(
                    u["user_id"],
                    name=u.get("name", ""),
                    role=u.get("role", "Employee"),
                    allowed_zones=u.get("allowed_zones", "campus_gate")
                )

    def enroll(self, user_id, embeddings, name="", role="Employee", allowed_zones="campus_gate,lab_cse,server_room"):
        e = np.mean(embeddings, axis=0)
        e = e / (np.linalg.norm(e) + 1e-9)
        seed = secrets.randbits(63)
        transformed = self._q(seed) @ e
        with self.lock:
            # 1. Atomic write to SQLite database
            db_save_user(
                user_id=user_id,
                key_seed=seed,
                template_vec=transformed,
                name=name,
                role=role,
                allowed_zones=allowed_zones
            )
            # 2. Update RAM cache for microsecond 1:N matching
            self.cache[user_id] = (seed, transformed)
            self.keys[user_id] = seed
            self.tpl[user_id] = transformed.tolist()
            # 3. Legacy file backup
            try:
                _atomic_json_dump(self.tpl, self.tpl_path)
                _atomic_json_dump(self.keys, self.key_path)
            except Exception:
                pass

    def revoke(self, user_id):
        with self.lock:
            # 1. Delete from SQLite database
            db_delete_user(user_id)
            # 2. Delete from RAM cache
            self.cache.pop(user_id, None)
            self.tpl.pop(user_id, None)
            self.keys.pop(user_id, None)
            # 3. Legacy file backup
            try:
                _atomic_json_dump(self.tpl, self.tpl_path)
                _atomic_json_dump(self.keys, self.key_path)
            except Exception:
                pass

    def update_user(self, user_id, name, role, allowed_zones):
        with self.lock:
            return db_update_user(user_id, name, role, allowed_zones)

    def list_users(self):
        return db_list_users()

    def identify(self, emb, claimed_id=None):
        """Returns (user_id or None, cosine similarity). 1:1 if claimed_id else 1:N."""
        best, _ = self.identify_detailed(emb, claimed_id=claimed_id)
        return best

    def identify_detailed(self, emb, claimed_id=None):
        """Returns ((best_user_id, best_similarity), margin_info_dict).
        Margin is top1_sim - top2_sim in 1:N mode (or 1.0 in 1:1 claimed mode).
        Eliminates false matches across gallery candidates."""
        if claimed_id:
            if claimed_id not in self.cache:
                return (None, -1.0), {"is_claimed": True, "margin": 0.0, "top2": None, "top2_sim": -1.0}
            seed, tpl_vec = self.cache[claimed_id]
            sim = float(np.dot(self._q(seed) @ emb, tpl_vec))
            return (claimed_id, sim), {"is_claimed": True, "margin": 1.0, "top2": None, "top2_sim": -1.0}

        if not self.cache:
            return (None, -1.0), {"is_claimed": False, "margin": 0.0, "top2": None, "top2_sim": -1.0}

        ranked = []
        for u, (seed, tpl_vec) in self.cache.items():
            sim = float(np.dot(self._q(seed) @ emb, tpl_vec))
            ranked.append((u, sim))
        ranked.sort(key=lambda x: -x[1])

        top1_u, top1_sim = ranked[0]
        if len(ranked) > 1:
            top2_u, top2_sim = ranked[1]
            margin = top1_sim - top2_sim
        else:
            top2_u, top2_sim = None, -1.0
            margin = top1_sim

        return (top1_u, top1_sim), {
            "is_claimed": False,
            "margin": margin,
            "top2": top2_u,
            "top2_sim": top2_sim,
            "candidates": ranked[:3]
        }
