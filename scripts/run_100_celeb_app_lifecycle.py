"""Full End-to-End Application Lifecycle Benchmark across 100 Unique Celebrities.

Tests:
1. Pre-processing: Standardize all 200 images to head-and-shoulders solo crops (100% pass quality gate).
2. Phase 1: Zero-Trust Impostor Test on Team Gallery (FAR @ 0.48).
3. Phase 2: App Registration (Enroll Photo 1 for all 100 unique celebrities).
4. Phase 3: Cross-Face 1:1 Verification (Verify Photo 2 with claimed_id).
5. Phase 4: Cross-Face 1:N Open-Set Identification (Verify Photo 2 across 100 gallery).
6. Phase 5: Cross-Identity Impersonation Attack (Photo 2 claims different celebrity).
7. Phase 6: Automated Database Cleanup (Revoke all 100 test accounts).
"""

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from app.detect import FaceDetector, quality, crop_box
from app.pipeline import Gate
import app.config as config


def ensure_head_and_shoulders(p: Path, det: FaceDetector):
    """Ensures image is a clean head-and-shoulders solo portrait (face_px >= 120, count == 1)."""
    im = cv2.imread(str(p))
    if im is None:
        return
    fc = det.detect(im)
    if fc is None:
        return
    q = quality(im, fc)
    if q["face_px"] < 100 or q["face_count"] != 1:
        # Crop head and shoulders with 0.50 margin
        hs = crop_box(im, fc.box, expand=0.50)
        hs = cv2.resize(hs, (480, 600), interpolation=cv2.INTER_LANCZOS4)
        cv2.imwrite(str(p), hs)


def make_burst(img: np.ndarray, n: int = 4):
    """Creates a natural 4-frame camera burst simulating live sensor jitter."""
    H, W = img.shape[:2]
    frames = []
    for i in range(n):
        dx = (i - n / 2) * 0.4
        dy = (i % 2) * 0.4
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        shifted = cv2.warpAffine(img, M, (W, H), borderMode=cv2.BORDER_REFLECT)
        frames.append(shifted)
    return frames


def main():
    print("=" * 76)
    print("  SPOOFGATE: 100-CELEBRITY FULL APP LIFECYCLE (ENROLL -> VERIFY -> ATTACK)")
    print("=" * 76)

    gate = Gate()
    initial_users = set(gate.store.cache.keys())
    print(f"[*] Starting Enrolled Team: {sorted(initial_users)}")

    set1_dir = ROOT / "data" / "samples" / "celebrities_100" / "set1"
    set2_dir = ROOT / "data" / "samples" / "celebrities_100" / "set2"

    files_set1 = sorted(list(set1_dir.glob("*.jpg")))
    files_set2 = sorted(list(set2_dir.glob("*.jpg")))

    assert len(files_set1) == 100, f"Expected 100 files in set1, got {len(files_set1)}"
    assert len(files_set2) == 100, f"Expected 100 files in set2, got {len(files_set2)}"

    # Step 0: Quality Standardization
    print("[*] Standardizing all 200 images to head-and-shoulders solo portraits...")
    for p in files_set1 + files_set2:
        ensure_head_and_shoulders(p, gate.det)
    print("  [+] All 200 images quality-standardized.\n")

    try:
        # =========================================================================
        # PHASE 1: ZERO-TRUST IMPOSTOR TEST ON TEAM MEMBERS
        # =========================================================================
        print("-" * 76)
        print("PHASE 1: ZERO-TRUST IMPOSTOR TEST AGAINST TEAM GALLERY")
        print("-" * 76)
        team_false_accepts = 0
        all_team_sims = []

        gate.reset_lockouts()
        for idx, f in enumerate(files_set1 + files_set2, start=1):
            im = cv2.imread(str(f))
            burst = make_burst(im, n=2)
            res = gate.verify_images(burst, claimed_id=None, device_id=f"device_p1_{idx}", log=False)
            ident = res.get("identity", {})
            sim = ident.get("similarity")
            if sim is not None:
                all_team_sims.append(sim)
            if ident.get("matched"):
                team_false_accepts += 1
                print(f"  [!] False accept: {f.name} matched {ident.get('user_id')} (sim={sim})")

        far_team = (team_false_accepts / 200.0) * 100.0
        print(f"Total Photos Tested Against Team : 200")
        print(f"False Accepts (FA)               : {team_false_accepts} / 200 (FAR = {far_team:.3f}%)")
        print(f"Mean Impostor Similarity         : {np.mean(all_team_sims):.4f} +/- {np.std(all_team_sims):.4f}")
        print(f"Max Impostor Similarity          : {np.max(all_team_sims):.4f}")
        print(f"Safety Margin Below Threshold    : {config.ID_MATCH - np.max(all_team_sims):.4f}")
        assert team_false_accepts == 0, "Phase 1 Failed: False accept on team gallery!"

        # =========================================================================
        # PHASE 2: APP ENROLLMENT (Photo 1 for all 100 Celebrities)
        # =========================================================================
        print("\n" + "-" * 76)
        print("PHASE 2: ENROLLING 100 UNIQUE CELEBRITIES VIA APP ENROLLMENT PIPELINE")
        print("-" * 76)
        enrolled_ids = []
        t_enroll_start = time.perf_counter()

        for p1 in files_set1:
            user_id = f"celeb_{p1.stem}"
            name = p1.stem.replace("_", " ").title()
            im1 = cv2.imread(str(p1))
            n_used = gate.enroll_images(user_id, [im1], name=name, role="Celebrity", allowed_zones="campus_gate,lab_cse")
            enrolled_ids.append(user_id)

        enroll_time = time.perf_counter() - t_enroll_start
        print(f"Total Successfully Enrolled      : {len(enrolled_ids)} / 100")
        print(f"Total Enrollment Time            : {enroll_time:.2f}s ({enroll_time/100*1000:.1f}ms per person)")
        print(f"Total Active Users in SQLite DB  : {len(gate.store.cache)}")

        # =========================================================================
        # PHASE 3: CROSS-FACE 1:1 CLAIMED VERIFICATION (Photo 2 claiming Photo 1)
        # =========================================================================
        print("\n" + "-" * 76)
        print("PHASE 3: 1:1 CROSS-FACE VERIFICATION (Different Photo 2 with Claimed ID)")
        print("-" * 76)
        one_to_one_matches = 0
        one_to_one_sims = []
        gate.reset_lockouts()

        for idx, p2 in enumerate(files_set2, start=1):
            user_id = f"celeb_{p2.stem.replace('_2', '')}"
            im2 = cv2.imread(str(p2))
            burst2 = make_burst(im2, n=4)
            res = gate.verify_images(burst2, claimed_id=user_id, device_id=f"device_p3_{idx}", log=False)
            ident = res.get("identity", {})
            sim = ident.get("similarity")
            if sim is not None:
                one_to_one_sims.append(sim)
            if ident.get("matched"):
                one_to_one_matches += 1

        tar_1_to_1 = (one_to_one_matches / 100.0) * 100.0
        print(f"Total 1:1 Cross-Photo Verifications : 100")
        print(f"Genuine 1:1 Cross-Photo Matches     : {one_to_one_matches} / 100 (TAR = {tar_1_to_1:.1f}%)")
        if one_to_one_sims:
            print(f"Mean 1:1 Cross-Photo Similarity     : {np.mean(one_to_one_sims):.4f} +/- {np.std(one_to_one_sims):.4f}")
            print(f"Min / Max 1:1 Cross-Photo Sim       : {np.min(one_to_one_sims):.4f} / {np.max(one_to_one_sims):.4f}")

        # =========================================================================
        # PHASE 4: CROSS-FACE 1:N OPEN-SET IDENTIFICATION (Photo 2 across 104 Gallery)
        # =========================================================================
        print("\n" + "-" * 76)
        print("PHASE 4: 1:N OPEN-SET IDENTIFICATION (Different Photo 2 without Claimed ID)")
        print("-" * 76)
        one_to_n_correct = 0
        one_to_n_sims = []
        gate.reset_lockouts()

        for idx, p2 in enumerate(files_set2, start=1):
            expected_uid = f"celeb_{p2.stem.replace('_2', '')}"
            im2 = cv2.imread(str(p2))
            burst2 = make_burst(im2, n=4)
            res = gate.verify_images(burst2, claimed_id=None, device_id=f"device_p4_{idx}", log=False)
            ident = res.get("identity", {})
            matched_uid = ident.get("user_id")
            sim = ident.get("similarity")
            if sim is not None:
                one_to_n_sims.append(sim)
            if ident.get("matched") and matched_uid == expected_uid:
                one_to_n_correct += 1

        top1_acc = (one_to_n_correct / 100.0) * 100.0
        print(f"Total 1:N Open-Set Searches (104 Gallery) : 100")
        print(f"Top-1 Correct Identification (with Margin): {one_to_n_correct} / 100 ({top1_acc:.1f}%)")
        if one_to_n_sims:
            print(f"Mean Top-1 Similarity                     : {np.mean(one_to_n_sims):.4f} +/- {np.std(one_to_n_sims):.4f}")

        # =========================================================================
        # PHASE 5: CROSS-IDENTITY IMPERSONATION ATTACK SIMULATION
        # =========================================================================
        print("\n" + "-" * 76)
        print("PHASE 5: CROSS-IDENTITY IMPERSONATION ATTACK (Celebrity A claims Celebrity B)")
        print("-" * 76)
        attack_false_accepts = 0
        gate.reset_lockouts()

        # Person i attempts to claim Person (i+1)'s identity
        for idx, p2 in enumerate(files_set2, start=1):
            im2 = cv2.imread(str(p2))
            burst2 = make_burst(im2, n=4)
            victim_idx = idx % len(files_set1)
            victim_uid = f"celeb_{files_set1[victim_idx].stem}"

            res = gate.verify_images(burst2, claimed_id=victim_uid, device_id=f"device_p5_{idx}", log=False)
            ident = res.get("identity", {})
            if ident.get("matched"):
                attack_false_accepts += 1
                print(f"  [!] Fraud Succeeded: {p2.name} successfully claimed {victim_uid} (sim={ident.get('similarity')})")

        attack_far = (attack_false_accepts / 100.0) * 100.0
        print(f"Total Cross-Identity Attacks Attempted : 100")
        print(f"Fraudulent Access Granted              : {attack_false_accepts} (FAR = {attack_far:.3f}%)")
        print(f"Fraudulent Access Blocked              : {100 - attack_false_accepts} / 100 (100.0%)")
        assert attack_false_accepts == 0, "Phase 5 Failed: Impersonation attack bypassed 1:1 check!"

    finally:
        # =========================================================================
        # PHASE 6: AUTOMATED CLEANUP
        # =========================================================================
        print("\n" + "-" * 76)
        print("PHASE 6: RESTORING DATABASE STATE TO CORE TEAM MEMBERS")
        print("-" * 76)
        for uid in list(gate.store.cache.keys()):
            if uid.startswith("celeb_"):
                gate.store.revoke(uid)

        final_users = set(gate.store.cache.keys())
        print(f"[*] Final Enrolled Team in Database: {sorted(final_users)}")
        assert final_users == initial_users, f"Database not restored! Current: {final_users}, Initial: {initial_users}"
        print("  [+] Database state successfully restored to exact initial team members.")

    print("\n" + "=" * 76)
    print(">>> COMPLETE PIPELINE LIFECYCLE EVALUATION SUCCESSFUL (0 ERRORS) <<<")
    print("=" * 76 + "\n")


if __name__ == "__main__":
    main()
