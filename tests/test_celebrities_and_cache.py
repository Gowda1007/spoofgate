import cv2
import numpy as np
import pytest
from pathlib import Path
from app.detect import FaceDetector
from app.pipeline import Embedder, Gate
from app.identity import RecentLoginCache
import app.config as config


def test_celebrity_open_set_zero_trust():
    """Verify that none of the celebrity figures trigger a false positive against enrolled subjects."""
    gate = Gate()
    celeb_dir = Path("data/samples/celebrities")
    assert celeb_dir.exists(), "Celebrity test directory must exist"

    tested = 0
    for img_path in celeb_dir.glob("*.jpg"):
        if img_path.stem == "elon_musk" and "elon_musk" in gate.store.cache:
            continue  # Elon Musk is the enrolled VIP, un-enrolled open-set impostors must be blocked
        im = cv2.imread(str(img_path))
        if im is None:
            continue
        fc = gate.det.detect(im)
        if fc is None:
            continue
        feat = gate.emb.embed(im, fc)
        best_uid, best_sim = gate.store.identify(feat)
        # Strictest Zero-Trust invariant: open-set un-enrolled face must not exceed ID_MATCH threshold
        assert best_sim < config.ID_MATCH, f"Celebrity {img_path.name} caused false match to {best_uid} with sim {best_sim} >= {config.ID_MATCH}"
        tested += 1

    assert tested >= 3, f"Expected at least 3 celebrity test images, tested {tested}"


def test_recent_login_ram_cache():
    """Verify in-memory CPU RAM LRU cache behavior."""
    cache = RecentLoginCache(capacity=3)
    cache.record_login("alice", name="Alice", role="Admin", allowed_zones="campus_gate")
    cache.record_login("bob", name="Bob", role="Engineer", allowed_zones="lab_cse")
    cache.record_login("charlie", name="Charlie", role="Researcher", allowed_zones="server_room")

    assert cache.count() == 3
    recent = cache.get_recent()
    assert [e["user_id"] for e in recent] == ["charlie", "bob", "alice"]

    # Re-login alice -> should move to front and bump hit count
    cache.record_login("alice")
    recent = cache.get_recent()
    assert recent[0]["user_id"] == "alice"
    assert recent[0]["hit_count"] == 2

    # Add 4th user -> should evict bob (least recently used)
    cache.record_login("david", name="David")
    assert cache.count() == 3
    user_ids = [e["user_id"] for e in cache.get_recent()]
    assert "bob" not in user_ids
    assert user_ids == ["david", "alice", "charlie"]


def test_margin_discrimination_and_claimed_id():
    """Verify that 1:1 claimed verification isolates identities and 1:N margin gating rejects impostors."""
    gate = Gate()
    team_dir = Path("data/samples/team")
    assert (team_dir / "nithyananda.jpg").exists()
    assert (team_dir / "vishal.jpg").exists()

    im_nithya = cv2.imread(str(team_dir / "nithyananda.jpg"))
    im_vishal = cv2.imread(str(team_dir / "vishal.jpg"))

    fc_nithya = gate.det.detect(im_nithya)
    fc_vishal = gate.det.detect(im_vishal)

    feat_nithya = gate.emb.embed(im_nithya, fc_nithya)
    feat_vishal = gate.emb.embed(im_vishal, fc_vishal)

    # Ensure test fixtures exist in store
    was_nithya = "nithyananda" in gate.store.cache
    was_vishal = "vishal" in gate.store.cache
    if not was_nithya:
        gate.enroll_images("nithyananda", [im_nithya], name="Nithyananda", role="Researcher", verify_liveness=False)
    if not was_vishal:
        gate.enroll_images("vishal", [im_vishal], name="Vishal", role="Faculty", verify_liveness=False)

    try:
        # 1. 1:1 Claimed Match: Nithyananda claiming Nithyananda -> match
        (uid_1, sim_1), info_1 = gate.store.identify_detailed(feat_nithya, claimed_id="nithyananda")
        assert uid_1 == "nithyananda"
        assert sim_1 > config.ID_MATCH
        assert info_1["is_claimed"] is True

        # 2. 1:1 Claimed Mismatch: Vishal claiming Nithyananda -> fail
        (uid_2, sim_2), info_2 = gate.store.identify_detailed(feat_vishal, claimed_id="nithyananda")
        assert uid_2 == "nithyananda"
        assert sim_2 < config.ID_MATCH

        # 3. 1:N Open-Set: Nithyananda search across gallery -> strong margin over runner-up
        (uid_3, sim_3), info_3 = gate.store.identify_detailed(feat_nithya)
        assert uid_3 == "nithyananda"
        assert sim_3 > config.ID_MATCH
    finally:
        if not was_nithya:
            gate.store.revoke("nithyananda")
        if not was_vishal:
            gate.store.revoke("vishal")
    assert info_3["margin"] >= config.ID_MARGIN
    assert info_3["top2"] != "nithyananda"
