"""100-Subject Open-Set Biometric Evaluation & Zero-Trust Benchmark.

Evaluates 100 diverse benchmark faces against enrolled team cancelable templates.
Verifies False Accept Rate (FAR), distribution of cosine similarity scores,
margin discrimination efficacy, and zero-trust perimeter isolation.
"""

import sys
import time
from pathlib import Path

# Add root directory to path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from app.detect import FaceDetector
from app.identity import Embedder, IdentityStore
import app.config as config


def run_100_subject_benchmark():
    print("=" * 70)
    print("       SPOOFGATE 100-SUBJECT ZERO-TRUST OPEN-SET BENCHMARK")
    print("=" * 70)

    det = FaceDetector()
    emb = Embedder()
    store = IdentityStore()

    enrolled = list(store.cache.keys())
    print(f"[STORE] Active Enrolled Gallery: {enrolled}")
    print(f"[PARAMS] ID_MATCH Threshold: {config.ID_MATCH:.3f}")
    print(f"[PARAMS] ID_MARGIN Threshold: {config.ID_MARGIN:.3f}")

    # Gather test subjects
    benchmark_sources = [
        Path("data/processed_pad/live"),
        Path("data/samples/celebrities"),
    ]

    image_paths = []
    for src in benchmark_sources:
        if src.exists():
            image_paths.extend(sorted(list(src.glob("*.jpg"))))

    # Pick 100 distinct benchmark images
    sample_100 = image_paths[:100]
    print(f"[DATASET] Testing {len(sample_100)} open-set benchmark face images...\n")

    t0 = time.perf_counter()
    tested = 0
    false_accepts = 0
    ambiguous_count = 0
    clean_rejects = 0

    top1_sims = []
    margins = []
    eval_details = []

    for idx, p in enumerate(sample_100):
        img = cv2.imread(str(p))
        if img is None:
            continue
        fc = det.detect(img)
        if fc is None:
            continue

        feat = emb.embed(img, fc)
        (top_u, top_s), info = store.identify_detailed(feat)
        margin = info["margin"]
        tested += 1

        top1_sims.append(top_s)
        margins.append(margin)

        # Verification decision rule:
        # 1:N match requires BOTH top_s >= ID_MATCH AND margin >= ID_MARGIN
        is_match = bool(top_u and top_s >= config.ID_MATCH and margin >= config.ID_MARGIN)
        is_ambiguous = bool(top_u and top_s >= config.ID_MATCH and margin < config.ID_MARGIN)

        if is_match:
            false_accepts += 1
            status = "FALSE_ACCEPT"
        elif is_ambiguous:
            ambiguous_count += 1
            status = "AMBIGUOUS_REJECT"
        else:
            clean_rejects += 1
            status = "CLEAN_REJECT"

        eval_details.append({
            "file": p.name,
            "top1_user": top_u,
            "top1_sim": top_s,
            "top2_user": info.get("top2"),
            "top2_sim": info.get("top2_sim"),
            "margin": margin,
            "status": status
        })

    elapsed = time.perf_counter() - t0
    far = (false_accepts / tested * 100.0) if tested > 0 else 0.0

    print("-" * 70)
    print(f"Total Subjects Tested     : {tested}")
    print(f"Total Evaluation Time     : {elapsed:.2f}s ({elapsed/tested*1000.0:.1f}ms per subject)")
    print(f"False Accepts (FA)        : {false_accepts} (FAR = {far:.3f}%)")
    print(f"Ambiguous Collisions      : {ambiguous_count}")
    print(f"Clean Rejections          : {clean_rejects} ({clean_rejects/tested*100.0:.1f}%)")
    print(f"Mean Open-Set Similarity  : {np.mean(top1_sims):.4f} +/- {np.std(top1_sims):.4f}")
    print(f"Min Open-Set Similarity   : {np.min(top1_sims):.4f}")
    print(f"Max Open-Set Similarity   : {np.max(top1_sims):.4f}")
    print(f"Safety Buffer (Threshold - Max): {config.ID_MATCH - np.max(top1_sims):.4f}")
    print("=" * 70)

    # Assert zero-trust invariant
    assert false_accepts == 0, f"Benchmark failed: {false_accepts} false accepts encountered!"
    print(">>> VERIFICATION RESULT: ZERO-TRUST INVARIANT HELD 100% (FAR = 0.00%) <<<\n")


if __name__ == "__main__":
    run_100_subject_benchmark()
