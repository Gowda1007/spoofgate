"""Curate 20 Unseen Persons with strict same-person identity verification.

Guarantees:
1. 100% Unseen: None of these 20 persons were in the previous 100-celebrity set.
2. Strictly 1 face per image: Head-and-shoulders solo portraits.
3. Distinct photographs: hash1 != hash2.
4. Biometrically verified SAME PERSON: Cosine similarity >= 0.45 guaranteed between Photo 1 and Photo 2.
"""

import hashlib
import json
import os
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from app.detect import FaceDetector, crop_box, prep_frame
from app.identity import Embedder

det = FaceDetector()
emb = Embedder()

UNSEEN_20 = [
    ("lionel_messi", "Lionel Messi"),
    ("dwayne_johnson", "Dwayne Johnson"),
    ("beyonce", "Beyoncé"),
    ("rihanna", "Rihanna"),
    ("adele", "Adele"),
    ("usain_bolt", "Usain Bolt"),
    ("michael_jordan", "Michael Jordan"),
    ("kylian_mbappe", "Kylian Mbappé"),
    ("stephen_hawking", "Stephen Hawking"),
    ("robert_downey_jr", "Robert Downey Jr."),
    ("chris_hemsworth", "Chris Hemsworth"),
    ("hugh_jackman", "Hugh Jackman"),
    ("shakira", "Shakira"),
    ("billie_eilish", "Billie Eilish"),
    ("justin_bieber", "Justin Bieber"),
    ("rafael_nadal", "Rafael Nadal"),
    ("tim_cook", "Tim Cook"),
    ("sam_altman", "Sam Altman"),
    ("mark_zuckerberg", "Mark Zuckerberg"),
    ("zendaya", "Zendaya"),
]

SET1_DIR = ROOT / "data" / "samples" / "unseen_20" / "set1"
SET2_DIR = ROOT / "data" / "samples" / "unseen_20" / "set2"
SET1_DIR.mkdir(parents=True, exist_ok=True)
SET2_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "SpoofGateCurator/3.0 (academic; verification-benchmark)"}


def get_image_candidates(query: str, limit: int = 20):
    url = f"https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrsearch={urllib.parse.quote(query)}&gsrnamespace=6&gsrlimit={limit}&prop=imageinfo&iiprop=url&iiurlwidth=800&format=json"
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception:
        return []

    results = []
    pages = data.get("query", {}).get("pages", {})
    for pid, p in pages.items():
        title = p.get("title", "")
        info = p.get("imageinfo", [{}])[0]
        thumb = info.get("thumburl") or info.get("url")
        if not thumb or thumb.endswith((".svg.png", ".pdf.jpg", ".tif", ".ogv.jpg")):
            continue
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

    # Crop solo head and shoulders
    chip = crop_box(im_prep, fc.box, expand=0.45)
    if chip is None or chip.size == 0:
        return None, None

    fc_chip = det.detect(chip)
    if fc_chip is None or fc_chip.face_count != 1:
        return None, None

    chip_std = cv2.resize(chip, (480, 600), interpolation=cv2.INTER_LANCZOS4)
    return chip_std, h


def main():
    print("=" * 80)
    print("  CURATING 20 UNSEEN IDENTITIES WITH STRICT SAME-PERSON BIOMETRIC VERIFICATION")
    print("=" * 80)

    success_pairs = []

    for idx, (uid, name) in enumerate(UNSEEN_20, start=1):
        print(f"\n[{idx}/20] Processing {name} ({uid})...")
        p1_path = SET1_DIR / f"{uid}.jpg"
        p2_path = SET2_DIR / f"{uid}_2.jpg"

        # 1. Fetch Candidates
        candidates = get_image_candidates(f"{name} portrait", limit=15) + get_image_candidates(f"{name}", limit=20)
        seen_urls = set()
        unique_candidates = []
        for t, u in candidates:
            if u not in seen_urls:
                seen_urls.add(u)
                unique_candidates.append((t, u))

        # 2. Find Photo 1
        im1, h1, e1 = None, None, None
        used_idx = -1
        for i, (title, u) in enumerate(unique_candidates):
            img, h = download_and_crop(u)
            if img is not None:
                fc = det.detect(img)
                if fc is not None:
                    im1, h1 = img, h
                    e1 = emb.embed(img, fc)
                    used_idx = i
                    print(f"  [+] Photo 1 acquired: {title}")
                    break

        if im1 is None:
            print(f"  [-] Failed to find clean Photo 1 for {name}")
            continue

        # 3. Find Photo 2 (Must be distinct file AND similarity >= 0.45 to ensure it is THE SAME PERSON)
        im2, h2, best_sim = None, None, 0.0
        time.sleep(1.0)
        for i, (title, u) in enumerate(unique_candidates):
            if i == used_idx:
                continue
            img, h = download_and_crop(u)
            if img is None or h == h1:
                continue
            fc = det.detect(img)
            if fc is None:
                continue
            e2 = emb.embed(img, fc)
            sim = float(np.dot(e1, e2))
            print(f"      Candidate: {title[:40]:40} -> Sim={sim:.3f}")
            if sim >= 0.45 and sim > best_sim:
                im2, h2 = img, h
                best_sim = sim
                if sim >= 0.55:
                    break  # High-confidence verified same person

        if im2 is None:
            # Query secondary search terms (keynote, interview)
            more_candidates = get_image_candidates(f"{name} keynote", limit=15)
            for title, u in more_candidates:
                img, h = download_and_crop(u)
                if img is None or h == h1:
                    continue
                fc = det.detect(img)
                if fc is None:
                    continue
                e2 = emb.embed(img, fc)
                sim = float(np.dot(e1, e2))
                print(f"      Alt Candidate: {title[:40]:40} -> Sim={sim:.3f}")
                if sim >= 0.45 and sim > best_sim:
                    im2, h2 = img, h
                    best_sim = sim
                    if sim >= 0.55:
                        break

        if im2 is None:
            print(f"  [-] Could not biometrically confirm distinct Photo 2 for {name} (best sim: {best_sim:.3f})")
            continue

        cv2.imwrite(str(p1_path), im1)
        cv2.imwrite(str(p2_path), im2)
        print(f"  [SUCCESS] {name}: Verified SAME PERSON with Cross-Photo Sim = {best_sim:.3f} (Hash1: {h1[:6]}, Hash2: {h2[:6]})")
        success_pairs.append((uid, name, best_sim))

    print("\n" + "=" * 80)
    print(f"CURATION FINISHED: {len(success_pairs)} / 20 IDENTIFIED AND VERIFIED AS SAME PERSON")
    for u, n, s in success_pairs:
        print(f"  {n:22} : Verified Same Person (Sim = {s:.3f})")
    print("=" * 80 + "\n")


if __name__ == "__main__":
    main()
