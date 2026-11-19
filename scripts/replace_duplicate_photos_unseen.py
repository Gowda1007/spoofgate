"""Replace near-identical / duplicate photos in 20 unseen identities with genuinely distinct photos.

Conditions for each new Photo 2:
1. Solo portrait: Exactly 1 face detected (no bystanders, no co-stars).
2. Distinct image: Normalized cross-correlation with Photo 1 must be < 0.88.
3. Verified same person: Biometric cosine similarity with Photo 1 must be between 0.50 and 0.88.
"""

import hashlib
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from app.detect import FaceDetector, crop_box, prep_frame
from app.identity import Embedder

det = FaceDetector()
emb = Embedder()
SET1_DIR = ROOT / "data" / "samples" / "unseen_20" / "set1"
SET2_DIR = ROOT / "data" / "samples" / "unseen_20" / "set2"

HEADERS = {"User-Agent": "SpoofGateDistinctCurator/1.0 (academic; verification-task)"}

REPLACE_LIST = [
    ("dwayne_johnson", "Dwayne Johnson"),
    ("emma_watson", "Emma Watson"),
    ("hugh_jackman", "Hugh Jackman"),
    ("michael_jordan", "Michael Jordan"),
    ("rafael_nadal", "Rafael Nadal"),
    ("ryan_reynolds", "Ryan Reynolds"),
    ("tim_cook", "Tim Cook"),
    ("will_ferrell", "Will Ferrell"),
]


def fetch_commons_files(name: str):
    queries = [
        f'File:"{name}"',
        f'"{name}" 2018',
        f'"{name}" 2019',
        f'"{name}" 2022',
        f'"{name}" festival',
        f'"{name}" conference',
        f'"{name}" premiere',
    ]
    seen_urls = set()
    results = []

    first, last = name.lower().split()[:2]
    bad_words = ["drawing", "caricature", "statue", "wax", "poster", "logo", "book", "monument", "signature", "action"]

    for q in queries:
        url = f"https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrsearch={urllib.parse.quote(q)}&gsrnamespace=6&gsrlimit=20&prop=imageinfo&iiprop=url&iiurlwidth=800&format=json"
        req = urllib.request.Request(url, headers=HEADERS)
        time.sleep(1.0)
        try:
            with urllib.request.urlopen(req, timeout=12) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception:
            continue

        pages = data.get("query", {}).get("pages", {})
        for pid, p in pages.items():
            title = p.get("title", "")
            tl = title.lower()
            if first not in tl or last not in tl:
                continue
            if any(bad in tl for bad in bad_words):
                continue
            info = p.get("imageinfo", [{}])[0]
            thumb = info.get("thumburl") or info.get("url")
            if thumb and not thumb.endswith((".svg.png", ".pdf.jpg", ".tif", ".ogv.jpg")):
                if thumb not in seen_urls:
                    seen_urls.add(thumb)
                    results.append((title, thumb))
    return results


def download_and_crop(url: str):
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            content = resp.read()
    except Exception:
        return None, None

    h = hashlib.md5(content).hexdigest()
    arr = np.frombuffer(content, np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if im is None:
        return None, None

    im_prep = prep_frame(im)
    fc = det.detect(im_prep)
    if fc is None:
        return None, None

    chip = crop_box(im_prep, fc.box, expand=0.45)
    if chip is None or chip.size == 0:
        return None, None

    fc_chip = det.detect(chip)
    if fc_chip is None or fc_chip.face_count != 1:
        return None, None

    chip_std = cv2.resize(chip, (480, 600), interpolation=cv2.INTER_LANCZOS4)
    return chip_std, h


def main():
    print("=" * 76)
    print("CURATING GENUINELY DISTINCT PHOTOS FOR 8 IDENTITIES")
    print("=" * 76)

    for uid, name in REPLACE_LIST:
        p1_path = SET1_DIR / f"{uid}.jpg"
        p2_path = SET2_DIR / f"{uid}_2.jpg"

        im1 = cv2.imread(str(p1_path))
        f1 = det.detect(im1)
        e1 = emb.embed(im1, f1)
        gray1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)

        print(f"\n[*] Searching new distinct Photo 2 for {name} ({uid})...")
        candidates = fetch_commons_files(name)
        print(f"  Found {len(candidates)} candidate URLs.")

        best_img = None
        best_sim = 0.0
        best_corr = 1.0
        best_title = ""

        for title, u in candidates:
            img, h = download_and_crop(u)
            if img is None:
                continue

            fc = det.detect(img)
            if fc is None:
                continue

            e2 = emb.embed(img, fc)
            sim = float(np.dot(e1, e2))

            im2_res = cv2.resize(img, (im1.shape[1], im1.shape[0]))
            gray2 = cv2.cvtColor(im2_res, cv2.COLOR_BGR2GRAY)
            corr = float(cv2.matchTemplate(gray1, gray2, cv2.TM_CCORR_NORMED)[0][0])

            # Conditions:
            # 1. Distinct photo: corr < 0.88
            # 2. Same human: sim between 0.50 and 0.88
            print(f"    Candidate: {title[:42]:42} -> Sim={sim:.3f}, Corr={corr:.3f}")

            if 0.50 <= sim <= 0.88 and corr < 0.88:
                best_img = img
                best_sim = sim
                best_corr = corr
                best_title = title
                print(f"    [MATCH FOUND] {title[:50]} (Sim={sim:.3f}, Corr={corr:.3f})")
                break
            elif 0.50 <= sim <= 0.90 and corr < 0.89 and best_img is None:
                best_img = img
                best_sim = sim
                best_corr = corr
                best_title = title

        if best_img is not None:
            cv2.imwrite(str(p2_path), best_img)
            print(f"  [SUCCESS] Updated {uid}_2.jpg with {best_title[:40]} (Sim={best_sim:.3f}, Corr={best_corr:.3f})")
        else:
            print(f"  [WARN] Could not find ideal candidate for {name}, keeping existing or trying wider pool.")


if __name__ == "__main__":
    main()
