import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from app.detect import FaceDetector, quality
from app.pipeline import Embedder, Gate
import app.config as config

det = FaceDetector()
emb = Embedder()
gate = Gate()

set1_dir = Path("data/samples/celebrities")
set2_dir = Path("data/samples/celebrities/set2")

def get_face_emb(path):
    im = cv2.imread(str(path))
    if im is None:
        return None, None, f"Could not read {path}"
    fc = det.detect(im)
    if fc is None:
        return None, None, f"No face detected in {path}"
    q = quality(im, fc)
    feature = emb.embed(im, fc)
    return feature, q, fc

print("================================================================================")
print("              SPOOFGATE BIOMETRIC ZERO-TRUST DISCRIMINATION AUDIT               ")
print("================================================================================")

# Process Set 1
set1_embs = {}
for p in sorted(set1_dir.glob("*.jpg")):
    f, q, fc = get_face_emb(p)
    if f is not None:
        set1_embs[p.stem] = (f, q)
        print(f"[Set 1] {p.stem:15s}: Box={fc.box}, FacePx={q['face_px']}, Sharp={q['sharpness']:.1f}, Yaw={q['yaw']:.2f}")

# Process Set 2 (including Jensen Huang)
set2_embs = {}
for p in sorted(set2_dir.glob("*.jpg")):
    f, q, fc = get_face_emb(p)
    if f is not None:
        set2_embs[p.stem] = (f, q)
        print(f"[Set 2] {p.stem:15s}: Box={fc.box}, FacePx={q['face_px']}, Sharp={q['sharpness']:.1f}, Yaw={q['yaw']:.2f}")

print("\n--------------------------------------------------------------------------------")
print(" PART 1: INTRA-PERSON VERIFICATION (Same Person across 2 Different Photos)     ")
print("--------------------------------------------------------------------------------")
pairs = [
    ("elon_musk", "elon_musk_2"),
    ("sundar_pichai", "sundar_pichai_2"),
    ("bill_gates", "bill_gates_2"),
    ("sam_altman", "sam_altman_2"),
]

for p1, p2 in pairs:
    if p1 in set1_embs and p2 in set2_embs:
        sim = float(np.dot(set1_embs[p1][0], set2_embs[p2][0]))
        matched = sim >= config.ID_MATCH
        verdict = "PASS (VERIFIED MATCH)" if matched else "FAIL (UNDER THRESHOLD)"
        print(f"  {p1:15s} vs {p2:15s}: Cosine Similarity = {sim:+.4f} | Threshold={config.ID_MATCH:.3f} -> {verdict}")

print("\n--------------------------------------------------------------------------------")
print(" PART 2: NVIDIA FOUNDER & CEO JENSEN HUANG BENCHMARK                           ")
print("--------------------------------------------------------------------------------")
if "jensen_huang" in set2_embs:
    jh_emb = set2_embs["jensen_huang"][0]
    print("Testing Jensen Huang against all enrolled subjects in SQLite database:")
    best_uid, best_sim = gate.store.identify(jh_emb)
    print(f"  -> Best Enrolled Match: '{best_uid}' with Cosine Similarity = {best_sim:+.4f}")
    if best_sim < config.ID_MATCH:
        print(f"  -> ZERO-TRUST SUCCESS: Jensen Huang is correctly rejected (sim {best_sim:.4f} < {config.ID_MATCH:.3f})")
    else:
        print(f"  -> FALSE ACCEPTANCE ALERT: sim {best_sim:.4f} >= {config.ID_MATCH:.3f}")

    print("\nTesting Jensen Huang against other public figures (Inter-Person Cross-Similarity):")
    for name, (other_emb, _) in set1_embs.items():
        cross_sim = float(np.dot(jh_emb, other_emb))
        print(f"  Jensen Huang vs {name:15s}: {cross_sim:+.4f}")

print("\n--------------------------------------------------------------------------------")
print(" PART 3: ENROLLED USERS VERIFICATION RE-CHECK                                  ")
print("--------------------------------------------------------------------------------")
user_photos = {
    "vishal": "C:/Users/Nithyananda/.gemini/antigravity/brain/3c5293b6-9dd0-4707-bf10-414b4d598fd4/.user_uploaded/media_1795000571995_0a259d6d.jpg",
    "chinmay": "C:/Users/Nithyananda/.gemini/antigravity/brain/3c5293b6-9dd0-4707-bf10-414b4d598fd4/.user_uploaded/media_1795000571991_81ea1dbc.jpg",
    "abhilash": "C:/Users/Nithyananda/.gemini/antigravity/brain/3c5293b6-9dd0-4707-bf10-414b4d598fd4/.user_uploaded/media_1795000571968_26a09d79.jpg",
}

for uid, pth in user_photos.items():
    f, q, fc = get_face_emb(pth)
    best_uid, sim = gate.store.identify(f)
    print(f"  {uid:12s} Photo -> Matched '{best_uid}' with Similarity = {sim:+.4f}")
print("================================================================================")
