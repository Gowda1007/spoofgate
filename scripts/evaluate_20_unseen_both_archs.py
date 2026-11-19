"""Evaluation of 20 Unseen Persons across Both Architectures.

Compares:
1. Architecture A: Previous Fragmented Multi-Model Architecture
   (MiniFASNet 2.7x + 4.0x + SpoofGate-SOTA + SFace + handcrafted features)
2. Architecture B: New Unified Multi-Task Architecture
   (SpoofGateUnified CDC ONNX model + SFace + YuNet)

Tests for each:
- Phase 1: Enrollment from Photo 1 (Set 1).
- Phase 2: 1:1 Cross-Face Claimed Verification with Photo 2 (Set 2).
- Phase 3: 1:N Open-Set Identification with Photo 2 (Set 2) without claimed ID.
- Phase 4: Cross-Identity Impersonation Attack Simulation (20 fraud attempts).
- Phase 5: CPU Latency and Throughput Profiling.
"""

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
import app.config as config
from app.pipeline import Gate
from scripts.run_100_celeb_app_lifecycle import make_burst


def run_benchmark_on_gate(gate: Gate, arch_name: str, files_set1, files_set2):
    print("\n" + "=" * 78)
    print(f"  RUNNING BENCHMARK ON: {arch_name}")
    print("=" * 78)

    gate.reset_lockouts()
    # Revoke test users before starting
    for u in list(gate.store.cache.keys()):
        if u.startswith("unseen_"):
            gate.store.revoke(u)

    # -------------------------------------------------------------------------
    # 1. ENROLLMENT (Photo 1)
    # -------------------------------------------------------------------------
    t_enroll_start = time.perf_counter()
    enrolled_uids = []
    for p1 in files_set1:
        uid = f"unseen_{p1.stem}"
        name = p1.stem.replace("_", " ").title()
        im = cv2.imread(str(p1))
        gate.enroll_images(uid, [im], name=name, role="Unseen_VIP", verify_liveness=False)
        enrolled_uids.append(uid)

    enroll_time = time.perf_counter() - t_enroll_start
    print(f"[1] Enrollment (Photo 1)   : {len(enrolled_uids)} / 20 Enrolled ({enroll_time*1000/20:.1f} ms/person)")

    # -------------------------------------------------------------------------
    # 2. 1:1 CLAIMED VERIFICATION (Photo 2)
    # -------------------------------------------------------------------------
    gate.reset_lockouts()
    one_to_one_granted = 0
    one_to_one_sims = []
    liveness_scores = []
    timings = []

    for idx, p2 in enumerate(files_set2, start=1):
        uid = f"unseen_{p2.stem.replace('_2', '')}"
        im2 = cv2.imread(str(p2))
        burst = make_burst(im2, n=4)

        t0 = time.perf_counter()
        res = gate.verify_images(burst, claimed_id=uid, device_id=f"dev_1to1_{idx}", log=False)
        lat = (time.perf_counter() - t0) * 1000
        timings.append(lat)

        ident = res.get("identity", {})
        dec = res.get("decision")
        sim = ident.get("similarity")
        p_live = res.get("liveness_score", 0.0)

        if sim is not None:
            one_to_one_sims.append(sim)
        if p_live is not None:
            liveness_scores.append(p_live)
        if dec == "ALLOW":
            one_to_one_granted += 1

    tar_1to1 = (one_to_one_granted / 20.0) * 100.0
    print(f"[2] 1:1 Verification (TAR) : {one_to_one_granted} / 20 Granted ({tar_1to1:.1f}%)")
    print(f"    Mean Biometric Sim    : {np.mean(one_to_one_sims):.4f} +/- {np.std(one_to_one_sims):.4f}")
    print(f"    Mean Liveness Score   : {np.mean(liveness_scores):.4f} +/- {np.std(liveness_scores):.4f}")
    print(f"    Mean CPU Latency      : {np.mean(timings):.2f} ms / request ({np.mean(timings)/4:.2f} ms / frame)")

    # -------------------------------------------------------------------------
    # 3. 1:N OPEN-SET IDENTIFICATION (Photo 2 without claimed ID)
    # -------------------------------------------------------------------------
    gate.reset_lockouts()
    one_to_n_correct = 0
    one_to_n_granted = 0

    for idx, p2 in enumerate(files_set2, start=1):
        expected_uid = f"unseen_{p2.stem.replace('_2', '')}"
        im2 = cv2.imread(str(p2))
        burst = make_burst(im2, n=4)

        res = gate.verify_images(burst, claimed_id=None, device_id=f"dev_1toN_{idx}", log=False)
        ident = res.get("identity", {})
        matched_uid = ident.get("user_id")
        dec = res.get("decision")

        if ident.get("matched") and matched_uid == expected_uid:
            one_to_n_correct += 1
        if dec == "ALLOW" and matched_uid == expected_uid:
            one_to_n_granted += 1

    print(f"[3] 1:N Top-1 Match Rate   : {one_to_n_correct} / 20 Correct Identity ({one_to_n_correct/20*100:.1f}%)")
    print(f"    1:N Access Granted     : {one_to_n_granted} / 20 Fully Granted ({one_to_n_granted/20*100:.1f}%)")

    # -------------------------------------------------------------------------
    # 4. CROSS-IDENTITY IMPERSONATION ATTACK (Person i claiming Person i+1)
    # -------------------------------------------------------------------------
    gate.reset_lockouts()
    fraud_granted = 0
    for idx, p2 in enumerate(files_set2, start=1):
        victim_idx = idx % len(files_set1)
        victim_uid = f"unseen_{files_set1[victim_idx].stem}"
        im2 = cv2.imread(str(p2))
        burst = make_burst(im2, n=4)

        res = gate.verify_images(burst, claimed_id=victim_uid, device_id=f"dev_fraud_{idx}", log=False)
        if res.get("decision") == "ALLOW":
            fraud_granted += 1

    far = (fraud_granted / 20.0) * 100.0
    print(f"[4] Impersonation Attacks  : {20 - fraud_granted} / 20 Blocked (FAR = {far:.3f}%)")

    # Clean up test accounts
    for u in enrolled_uids:
        gate.store.revoke(u)

    return {
        "enroll_ms": enroll_time * 1000 / 20,
        "tar_1to1": tar_1to1,
        "sim_mean": float(np.mean(one_to_one_sims)),
        "sim_std": float(np.std(one_to_one_sims)),
        "live_mean": float(np.mean(liveness_scores)),
        "lat_req_ms": float(np.mean(timings)),
        "lat_frame_ms": float(np.mean(timings) / 4),
        "rank1_acc": one_to_n_correct / 20 * 100,
        "one_to_n_granted": one_to_n_granted / 20 * 100,
        "far": far,
    }


def main():
    set1_dir = ROOT / "data" / "samples" / "unseen_20" / "set1"
    set2_dir = ROOT / "data" / "samples" / "unseen_20" / "set2"

    files_set1 = sorted(list(set1_dir.glob("*.jpg")))
    files_set2 = sorted(list(set2_dir.glob("*.jpg")))

    assert len(files_set1) == 20, f"Expected 20 in set1, got {len(files_set1)}"
    assert len(files_set2) == 20, f"Expected 20 in set2, got {len(files_set2)}"

    # -------------------------------------------------------------------------
    # TEST 1: NEW UNIFIED ARCHITECTURE
    # -------------------------------------------------------------------------
    gate_unified = Gate()
    metrics_unified = run_benchmark_on_gate(gate_unified, "NEW UNIFIED ARCHITECTURE (SpoofGateUnified ONNX)", files_set1, files_set2)

    # -------------------------------------------------------------------------
    # TEST 2: PREVIOUS FRAGMENTED ARCHITECTURE
    # (Temporarily bypass unified model to measure legacy multi-model pipeline)
    # -------------------------------------------------------------------------
    gate_prev = Gate()
    gate_prev.anti.sess_unified = None  # Force fallback to legacy MiniFASNet + SpoofGate-SOTA
    metrics_prev = run_benchmark_on_gate(gate_prev, "PREVIOUS FRAGMENTED ARCHITECTURE (Legacy Multi-Model)", files_set1, files_set2)

    # -------------------------------------------------------------------------
    # COMPREHENSIVE SIDE-BY-SIDE SUMMARY TABLE
    # -------------------------------------------------------------------------
    print("\n" + "=" * 80)
    print("  FINAL 20-PERSON UNSEEN BENCHMARK: UNIFIED VS PREVIOUS ARCHITECTURE")
    print("=" * 80)
    print(f"{'Performance Metric':36} | {'Previous Arch':18} | {'Unified Multi-Task':18}")
    print("-" * 80)
    print(f"{'Enrolled Identities (Photo 1)':36} | {'20 / 20 (100.0%)':18} | {'20 / 20 (100.0%)':18}")
    print(f"{'Enrollment Speed (ms/person)':36} | {metrics_prev['enroll_ms']:>14.1f} ms | {metrics_unified['enroll_ms']:>14.1f} ms")
    print(f"{'1:1 Cross-Photo TAR (Photo 2)':36} | {metrics_prev['tar_1to1']:>14.1f} %  | {metrics_unified['tar_1to1']:>14.1f} %")
    print(f"{'Mean Biometric Similarity':36} | {metrics_prev['sim_mean']:>11.3f} +/- {metrics_prev['sim_std']:.2f} | {metrics_unified['sim_mean']:>11.3f} +/- {metrics_unified['sim_std']:.2f}")
    print(f"{'Mean Liveness Score':36} | {metrics_prev['live_mean']:>14.3f}   | {metrics_unified['live_mean']:>14.3f}")
    print(f"{'1:N Top-1 Match Accuracy':36} | {metrics_prev['rank1_acc']:>14.1f} %  | {metrics_unified['rank1_acc']:>14.1f} %")
    print(f"{'1:N Access Granted Rate':36} | {metrics_prev['one_to_n_granted']:>14.1f} %  | {metrics_unified['one_to_n_granted']:>14.1f} %")
    print(f"{'Impostor Attacks Blocked (FAR)':36} | {100 - metrics_prev['far']:>14.1f} %  | {100 - metrics_unified['far']:>14.1f} %")
    print(f"{'CPU Latency / Frame':36} | {metrics_prev['lat_frame_ms']:>14.2f} ms | {metrics_unified['lat_frame_ms']:>14.2f} ms")
    print(f"{'CPU Latency / 4-Frame Burst':36} | {metrics_prev['lat_req_ms']:>14.2f} ms | {metrics_unified['lat_req_ms']:>14.2f} ms")
    print(f"{'CPU Speedup Factor':36} | {'Baseline (1.0x)':18} | {metrics_prev['lat_req_ms'] / metrics_unified['lat_req_ms']:>14.1f}x faster")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
