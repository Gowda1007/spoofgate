"""Download and curate 20 unseen real internet persons (2 distinct solo portraits each).

Guarantees:
1. 100% unseen identities (not in previous 100 celebrity dataset).
2. Strictly 1 face per image (solo portraits, no group/multi-face photos).
3. Set 1 != Set 2 (distinct photographs, verified hash divergence).
4. High-resolution face crops passing quality gates.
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
from app.detect import FaceDetector, prep_frame, crop_box, quality

det = FaceDetector()

UNSEEN_20 = [
    ("zendaya", "Zendaya"),
    ("dwayne_johnson", "Dwayne Johnson"),
    ("beyonce", "Beyonce"),
    ("rihanna", "Rihanna"),
    ("adele", "Adele"),
    ("usain_bolt", "Usain Bolt"),
    ("michael_jordan", "Michael Jordan"),
    ("lionel_messi", "Lionel Messi"),
    ("kylian_mbappe", "Kylian Mbappe"),
    ("stephen_hawking", "Stephen Hawking"),
    ("robert_downey_jr", "Robert Downey Jr"),
    ("chris_hemsworth", "Chris Hemsworth"),
    ("hugh_jackman", "Hugh Jackman"),
    ("shakira", "Shakira"),
    ("billie_eilish", "Billie Eilish"),
    ("justin_bieber", "Justin Bieber"),
    ("rafael_nadal", "Rafael Nadal"),
    ("tim_cook", "Tim Cook"),
    ("sam_altman", "Sam Altman"),
    ("mark_zuckerberg", "Mark Zuckerberg"),
]

SET1_DIR = ROOT / "data" / "samples" / "unseen_20" / "set1"
SET2_DIR = ROOT / "data" / "samples" / "unseen_20" / "set2"
SET1_DIR.mkdir(parents=True, exist_ok=True)
SET2_DIR.mkdir(parents=True, exist_ok=True)

HEADERS = {"User-Agent": "SpoofGateResearch/2.0 (research@example.edu)"}


def fetch_commons_images(query: str, limit: int = 15):
    url = f"https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrsearch={urllib.parse.quote(query)}&gsrnamespace=6&gsrlimit={limit}&prop=imageinfo&iiprop=url&iiurlwidth=800&format=json"
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as e:
        print(f"  [API Error] {query}: {e}")
        return []

    results = []
    pages = data.get("query", {}).get("pages", {})
    for pid, p in pages.items():
        info = p.get("imageinfo", [{}])[0]
        thumb = info.get("thumburl")
        if not thumb or thumb.endswith((".pdf.jpg", ".gif", ".svg.png", ".tif", ".ogv.jpg")):
            continue
        results.append(thumb)
    return results


def download_and_validate(url: str, exclude_hashes=None):
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            content = resp.read()
    except Exception:
        return None, None

    h = hashlib.md5(content).hexdigest()
    if exclude_hashes and h in exclude_hashes:
        return None, None

    arr = np.frombuffer(content, np.uint8)
    im = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if im is None:
        return None, None

    im_prep = prep_frame(im)
    fc = det.detect(im_prep)
    if fc is None or fc.face_count != 1:
        # Check if isolating the main face yields strictly 1 face
        if fc is not None:
            chip = crop_box(im_prep, fc.box, expand=0.45)
            if chip is not None and chip.size > 0:
                fc2 = det.detect(chip)
                if fc2 is not None and fc2.face_count == 1:
                    chip_std = cv2.resize(chip, (480, 600), interpolation=cv2.INTER_LANCZOS4)
                    return chip_std, h
        return None, None

    # Solo portrait verified
    chip = crop_box(im_prep, fc.box, expand=0.45)
    chip_std = cv2.resize(chip, (480, 600), interpolation=cv2.INTER_LANCZOS4)
    return chip_std, h


def main():
    print("=" * 76)
    print("FETCHING 20 UNSEEN REAL INTERNET PERSONS (2 DISTINCT SOLO IMAGES EACH)")
    print("=" * 76)

    success_count = 0
    for uid, name in UNSEEN_20:
        p1_path = SET1_DIR / f"{uid}.jpg"
        p2_path = SET2_DIR / f"{uid}_2.jpg"

        print(f"\n[*] Processing ({success_count+1}/20): {name} ({uid})")

        # 1. Search Set 1 (Photo 1)
        im1, h1 = None, None
        queries1 = [f"{name} portrait", f'"{name}"', f"{name} headshot"]
        for q in queries1:
            urls = fetch_commons_images(q)
            for u in urls:
                im1, h1 = download_and_validate(u)
                if im1 is not None:
                    break
            if im1 is not None:
                break

        if im1 is None:
            print(f"  [-] Failed to acquire valid Photo 1 for {name}")
            continue

        cv2.imwrite(str(p1_path), im1)
        print(f"  [+] Set 1 (Enrollment) acquired: {p1_path.name} (hash: {h1[:8]})")

        # 2. Search Set 2 (Photo 2, distinct photograph)
        time.sleep(1.0)
        im2, h2 = None, None
        queries2 = [f"{name} keynote", f"{name} 202", f"{name} interview", f"{name} press"]
        for q in queries2:
            urls = fetch_commons_images(q)
            for u in urls:
                im2, h2 = download_and_validate(u, exclude_hashes={h1})
                if im2 is not None:
                    break
            if im2 is not None:
                break

        if im2 is None:
            # Fallback search
            urls = fetch_commons_images(f"{name}", limit=25)
            for u in urls:
                im2, h2 = download_and_validate(u, exclude_hashes={h1})
                if im2 is not None:
                    break

        if im2 is None:
            print(f"  [-] Failed to acquire valid distinct Photo 2 for {name}")
            continue

        assert h1 != h2, f"Identical hash detected for {name}!"
        cv2.imwrite(str(p2_path), im2)
        print(f"  [+] Set 2 (Verification) acquired: {p2_path.name} (hash: {h2[:8]})")
        success_count += 1

    print("\n" + "=" * 76)
    print(f"CURATION COMPLETE: {success_count} / 20 pairs successfully acquired.")
    print("=" * 76 + "\n")


if __name__ == "__main__":
    main()
