"""Targeted download and strict biometric verification for remaining 7 unseen celebrities.
Ensures:
1. Exact name match in Wikimedia file title.
2. Strictly 1 face per image (head and shoulders solo crop).
3. Hash1 != Hash2 (distinct files).
4. Cross-photo cosine similarity >= 0.50 (verified same person).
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
import app.config as config
from app.detect import FaceDetector, crop_box, prep_frame
from app.identity import Embedder

det = FaceDetector()
emb = Embedder()
SET1_DIR = ROOT / "data" / "samples" / "unseen_20" / "set1"
SET2_DIR = ROOT / "data" / "samples" / "unseen_20" / "set2"

HEADERS = {"User-Agent": "SpoofGateCuratorVerified/5.0 (academic; verification-task)"}

SEVEN_NAMES = [
    ("tom_cruise", "Tom Cruise"),
    ("johnny_depp", "Johnny Depp"),
    ("emma_watson", "Emma Watson"),
    ("henry_cavill", "Henry Cavill"),
    ("ryan_reynolds", "Ryan Reynolds"),
    ("chris_evans", "Chris Evans"),
    ("will_ferrell", "Will Ferrell"),
]


def fetch_commons_files(name: str):
    q = f'File:"{name}"'
    url = f"https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrsearch={urllib.parse.quote(q)}&gsrnamespace=6&gsrlimit=25&prop=imageinfo&iiprop=url&iiurlwidth=800&format=json"
    req = urllib.request.Request(url, headers=HEADERS)
    time.sleep(1.2)  # Avoid 429
    try:
        with urllib.request.urlopen(req, timeout=12) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="ignore"))
    except Exception as e:
        print(f"  [API ERR] {name}: {e}")
        return []

    results = []
    first, last = name.lower().split()[:2]
    pages = data.get("query", {}).get("pages", {})
    for pid, p in pages.items():
        title = p.get("title", "")
        tl = title.lower()
        if first not in tl or last not in tl:
            continue
        if any(bad in tl for bad in ["drawing", "caricature", "statue", "wax", "poster", "logo", "book"]):
            continue
        info = p.get("imageinfo", [{}])[0]
        thumb = info.get("thumburl") or info.get("url")
        if thumb and not thumb.endswith((".svg.png", ".pdf.jpg", ".tif", ".ogv.jpg")):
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
    print("FETCHING & VERIFYING REMAINING 7 UNSEEN IDENTITIES")
    print("=" * 76)

    for uid, name in SEVEN_NAMES:
        p1_path = SET1_DIR / f"{uid}.jpg"
        p2_path = SET2_DIR / f"{uid}_2.jpg"

        if p1_path.exists() and p2_path.exists():
            print(f"[SKIP] {name} already exists.")
            continue

        print(f"\n[*] Processing {name} ({uid})...")
        candidates = fetch_commons_files(name)
        print(f"  Found {len(candidates)} candidate files matching '{name}'.")

        im1, h1, e1 = None, None, None
        used_idx = -1
        for i, (title, u) in enumerate(candidates):
            img, h = download_and_crop(u)
            if img is not None:
                fc = det.detect(img)
                if fc is not None:
                    im1, h1 = img, h
                    e1 = emb.embed(img, fc)
                    used_idx = i
                    print(f"  [+] Photo 1: {title[:45]}")
                    break

        if im1 is None:
            print(f"  [-] Failed to acquire Photo 1 for {name}")
            continue

        im2, h2, best_sim = None, None, 0.0
        for i, (title, u) in enumerate(candidates):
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
            if sim >= 0.50 and sim > best_sim:
                im2, h2 = img, h
                best_sim = sim
                if sim >= 0.56:
                    break

        if im2 is None:
            print(f"  [-] Could not verify Photo 2 for {name} (best sim: {best_sim:.3f})")
            continue

        cv2.imwrite(str(p1_path), im1)
        cv2.imwrite(str(p2_path), im2)
        print(f"  [SUCCESS] {name}: Verified SAME PERSON with Sim = {best_sim:.3f}")

    print("\n[+] Verification run complete.")


if __name__ == "__main__":
    main()
