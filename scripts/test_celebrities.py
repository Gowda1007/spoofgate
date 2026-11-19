import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import cv2
import numpy as np
from app.detect import FaceDetector, quality
from app.pipeline import Embedder, Gate

det = FaceDetector()
emb = Embedder()
gate = Gate()

celeb_dir = Path("data/samples/celebrities")
celeb_faces = {}
for p in sorted(celeb_dir.glob("*.jpg")):
    im = cv2.imread(str(p))
    if im is None:
        continue
    fc = det.detect(im)
    if fc is None:
        print(f"{p.name}: No face detected!")
        continue
    q = quality(im, fc)
    feat = emb.embed(im, fc)
    celeb_faces[p.stem] = (feat, q, fc.box)
    print(f"{p.stem:15s}: detected={fc.box}, ok={q['ok']}, face_px={q['face_px']}, sharp={q['sharpness']}")

print("\n=== SFace Cosine Similarity Matrix between Celebrities ===")
names = list(celeb_faces.keys())
for i in range(len(names)):
    for j in range(len(names)):
        sim = float(np.dot(celeb_faces[names[i]][0], celeb_faces[names[j]][0]))
        print(f"{names[i]:15s} vs {names[j]:15s}: {sim:+.4f}")

print("\n=== Testing Celebrity vs Enrolled Database Users ===")
for name in names:
    best_uid, best_sim = gate.store.identify(celeb_faces[name][0])
    print(f"Celebrity {name:15s} matched to {best_uid} with similarity {best_sim:+.4f}")
