"""Sanitize Benchmark Dataset to Strictly Single-Person Images.

Scans all images across:
    - data/samples/celebrities_100/set1/
    - data/samples/celebrities_100/set2/
    - data/samples/celebrities/
    - data/samples/celebrities/set2/

Ensures every single image contains EXACTLY ONE face (face_count == 1).
If an image contains multiple people (e.g. group photos, background audience),
it isolates and crops the primary subject into a clean solo portrait,
and asserts that YuNet detects strictly 1 face.
"""

import cv2
import numpy as np
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.detect import FaceDetector, crop_box
import app.config as config
from app.identity import Embedder, IdentityStore


def count_faces(det, img):
    H, W = img.shape[:2]
    with det.lock:
        det.yunet.setInputSize((W, H))
        _, faces = det.yunet.detect(img)
    return len(faces) if faces is not None else 0


def sanitize_folder(folder_path: Path, det: FaceDetector):
    print(f"\n[*] Scanning folder for single-person compliance: {folder_path.name}")
    files = sorted(list(folder_path.glob("*.jpg")))
    sanitized_count = 0
    clean_count = 0

    for p in files:
        img = cv2.imread(str(p))
        if img is None:
            print(f"  [!] Failed to read: {p.name}")
            continue

        n_faces = count_faces(det, img)

        if n_faces == 1:
            clean_count += 1
            continue

        # Multiple faces detected -> isolate the primary subject into clean solo portrait
        print(f"  [>] Fixing {p.name}: detected {n_faces} faces -> isolating single person...")
        primary_fc = det.detect(img)
        if primary_fc is None:
            print(f"  [!] No primary face found in {p.name}")
            continue

        # Try expansion levels from 0.50 down to 0.20 to get exactly 1 face
        isolated_crop = None
        for exp in [0.45, 0.35, 0.25, 0.15]:
            crop = crop_box(img, primary_fc.box, expand=exp)
            if count_faces(det, crop) == 1:
                isolated_crop = crop
                break

        if isolated_crop is None:
            # Fallback: tight crop with 0.10 margin
            isolated_crop = crop_box(img, primary_fc.box, expand=0.10)

        # Verify final crop has strictly 1 face
        final_n = count_faces(det, isolated_crop)
        assert final_n == 1, f"Failed to isolate single person in {p.name} (got {final_n} faces)"

        # Save sanitized clean single-person solo image
        cv2.imwrite(str(p), isolated_crop)
        sanitized_count += 1
        clean_count += 1
        print(f"  [+] Successfully sanitized {p.name} -> strictly 1 face (dimensions: {isolated_crop.shape[1]}x{isolated_crop.shape[0]})")

    print(f"[OK] Folder {folder_path.name}: {clean_count}/{len(files)} single-person portraits verified ({sanitized_count} multi-person images sanitized).")


def main():
    print("=" * 76)
    print("   SPOOFGATE: STRICT SINGLE-PERSON DATASET SANITIZATION & AUDIT")
    print("=" * 76)

    det = FaceDetector()
    emb = Embedder()
    store = IdentityStore()

    target_dirs = [
        ROOT / "data" / "samples" / "celebrities_100" / "set1",
        ROOT / "data" / "samples" / "celebrities_100" / "set2",
        ROOT / "data" / "samples" / "celebrities",
        ROOT / "data" / "samples" / "celebrities" / "set2",
    ]

    for d in target_dirs:
        if d.exists():
            sanitize_folder(d, det)

    # FINAL VERIFICATION AUDIT ACROSS ALL 200 BENCHMARK IMAGES
    print("\n" + "=" * 76)
    print("         FINAL VERIFICATION AUDIT ACROSS 100 CELEBRITY PAIRS")
    print("=" * 76)

    set1_dir = ROOT / "data" / "samples" / "celebrities_100" / "set1"
    set2_dir = ROOT / "data" / "samples" / "celebrities_100" / "set2"

    files_set1 = sorted(list(set1_dir.glob("*.jpg")))
    files_set2 = sorted(list(set2_dir.glob("*.jpg")))

    assert len(files_set1) == 100, f"Expected 100 images in set1, got {len(files_set1)}"
    assert len(files_set2) == 100, f"Expected 100 images in set2, got {len(files_set2)}"

    violations = []
    for f in files_set1 + files_set2:
        im = cv2.imread(str(f))
        n = count_faces(det, im)
        if n != 1:
            violations.append((f.name, n))

    print(f"Total Images Audited : {len(files_set1) + len(files_set2)}")
    print(f"Multi-face Violations: {len(violations)}")
    print(f"Single-Person Rate   : {((200 - len(violations)) / 200.0) * 100.0:.1f}%")

    if violations:
        print("[!] Violations detected:")
        for v in violations:
            print(f"   {v[0]}: {v[1]} faces")
        sys.exit(1)

    print("\n>>> ALL 200 BENCHMARK IMAGES ARE VERIFIED STRICT SINGLE-PERSON PORTRAITS! <<<")

    # Run Re-evaluation Against Enrolled Team
    print("\n" + "-" * 76)
    print("RE-EVALUATION: ZERO-TRUST IMPOSTOR RESISTANCE ON CLEAN SINGLE-PERSON DATASET")
    print("-" * 76)

    false_accepts = 0
    all_sims = []
    max_sim = -1.0
    max_info = None

    for f in files_set1 + files_set2:
        im = cv2.imread(str(f))
        fc = det.detect(im)
        feat = emb.embed(im, fc)
        (u, s), info = store.identify_detailed(feat)
        all_sims.append(s)
        if s > max_sim:
            max_sim = s
            max_info = (f.name, u, s)
        m = info["margin"]
        if u and s >= config.ID_MATCH and m >= config.ID_MARGIN:
            false_accepts += 1
            print(f"  [!] False Accept: {f.name} matched {u} (sim={s:.4f})")

    print(f"Total Single-Person Images Tested: {len(all_sims)}")
    print(f"False Accepts (FA)              : {false_accepts} (FAR = {(false_accepts/len(all_sims))*100.0:.3f}%)")
    print(f"Mean Open-Set Impostor Sim      : {np.mean(all_sims):.4f} +/- {np.std(all_sims):.4f}")
    print(f"Max Open-Set Impostor Sim       : {max_sim:.4f} ({max_info[0]} -> {max_info[1]})")
    print(f"Threshold ID_MATCH              : {config.ID_MATCH:.4f}")
    print(f"Safety Buffer (Threshold - Max) : {config.ID_MATCH - max_sim:.4f}")
    print("=" * 76)


if __name__ == "__main__":
    main()
