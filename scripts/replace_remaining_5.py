"""Replace duplicate photos for the remaining 5 identities:
michael_jordan, rafael_nadal, ryan_reynolds, tim_cook, will_ferrell.
"""

import hashlib
import json
import socket
import time
import urllib.parse
import urllib.request
from pathlib import Path
import sys

socket.setdefaulttimeout(8)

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

HEADERS = {"User-Agent": "SpoofGateCuratorRemaining/3.0 (academic; task)"}

REMAINING_5 = [
    ("michael_jordan", "Michael Jordan"),
    ("rafael_nadal", "Rafael Nadal"),
    ("ryan_reynolds", "Ryan Reynolds"),
    ("tim_cook", "Tim Cook"),
    ("will_ferrell", "Will Ferrell"),
]


def fetch_candidate_urls(name: str):
    search_queries = [
        f'"{name}" portrait',
        f'File:"{name}"',
        f'"{name}" press conference',
        f'"{name}" speech',
        f'"{name}" interview',
    ]
    first, last = name.lower().split()[:2]
    bad = ["drawing", "caricature", "statue", "wax", "poster", "logo", "book", "monument", "signature", "jersey", "shoe", "action", "dunk", "court"]
    urls = []
    seen = set()

    for q in search_queries:
        api_url = f"https://commons.wikimedia.org/w/api.php?action=query&generator=search&gsrsearch={urllib.parse.quote(q)}&gsrnamespace=6&gsrlimit=15&prop=imageinfo&iiprop=url&iiurlwidth=800&format=json"
        req = urllib.request.Request(api_url, headers=HEADERS)
        time.sleep(0.5)
        try:
            with urllib.request.urlopen(req, timeout=6) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
        except Exception:
            continue

        pages = data.get("query", {}).get("pages", {})
        for pid, p in pages.items():
            t = p.get("title", "")
            tl = t.lower()
            if first not in tl or last not in tl:
                continue
            if any(b in tl for b in bad):
                continue
            info = p.get("imageinfo", [{}])[0]
            thumb = info.get("thumburl") or info.get("url")
            if thumb and not thumb.endswith((".svg.png", ".pdf.jpg", ".tif", ".ogv.jpg")):
                if thumb not in seen:
                    seen.add(thumb)
                    urls.append((t, thumb))
    return urls


def download_and_crop(url: str):
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=7) as resp:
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
    print("=" * 76, flush=True)
    print("FETCHING VERIFIED DISTINCT PHOTOS FOR REMAINING 5 IDENTITIES", flush=True)
    print("=" * 76, flush=True)

    for uid, name in REMAINING_5:
        p1_path = SET1_DIR / f"{uid}.jpg"
        p2_path = SET2_DIR / f"{uid}_2.jpg"

        im1 = cv2.imread(str(p1_path))
        f1 = det.detect(im1)
        e1 = emb.embed(im1, f1)
        gray1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)

        print(f"\n[*] Processing {name} ({uid})...", flush=True)
        candidates = fetch_candidate_urls(name)
        print(f"  Found {len(candidates)} candidate files.", flush=True)

        found = False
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

            print(f"    Candidate: {title[:40]:40} -> Sim={sim:.3f}, Corr={corr:.3f}", flush=True)

            # Strict distinct photo + same human condition:
            # corr < 0.88 means not the same photo/angle/event
            # 0.50 <= sim <= 0.88 means verified same person
            if 0.50 <= sim <= 0.88 and corr < 0.88:
                cv2.imwrite(str(p2_path), img)
                print(f"  [SUCCESS] Updated {uid}_2.jpg: {title[:45]} (Sim={sim:.3f}, Corr={corr:.3f})", flush=True)
                found = True
                break

        if not found:
            print(f"  [WARN] No candidate met strict conditions for {name}.", flush=True)


if __name__ == "__main__":
    main()
