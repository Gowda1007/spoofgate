"""Targeted resolution for Michael Jordan and Tim Cook.
1. Michael Jordan: Replace both Set 1 and Set 2 with genuine solo portraits of Michael Jordan (NBA legend).
2. Tim Cook: Fetch a distinct second photo from a different Apple keynote/event.
"""

import hashlib
import json
import socket
import time
import urllib.parse
import urllib.request
from pathlib import Path
import sys

socket.setdefaulttimeout(10)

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

HEADERS = {"User-Agent": "SpoofGateTargetFix/4.0 (academic; verification)"}


def download_and_crop(url: str):
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            content = resp.read()
    except Exception as e:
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


def fetch_file_urls(titles):
    urls = []
    for t in titles:
        url = f"https://commons.wikimedia.org/w/api.php?action=query&titles={urllib.parse.quote(t)}&prop=imageinfo&iiprop=url&iiurlwidth=800&format=json"
        req = urllib.request.Request(url, headers=HEADERS)
        try:
            with urllib.request.urlopen(req, timeout=8) as resp:
                data = json.loads(resp.read().decode("utf-8", errors="ignore"))
            pages = data.get("query", {}).get("pages", {})
            for pid, p in pages.items():
                info = p.get("imageinfo", [{}])[0]
                u = info.get("thumburl") or info.get("url")
                if u:
                    urls.append((t, u))
        except Exception:
            pass
        time.sleep(0.5)
    return urls


def fix_michael_jordan():
    print("\n--- Fixing Michael Jordan ---")
    # Specific known Wikimedia Commons files of Michael Jordan
    titles = [
        "File:Steve Lipfosky -- Michael Jordan (1997) (cropped).jpg",
        "File:Michael Jordan in 2014.jpg",
        "File:Michael Jordan 1984 by UPI.jpg",
        "File:Michael Jordan at the White House (cropped).jpg",
        "File:Steve Lipfosky -- Michael Jordan (1997).jpg",
    ]
    candidates = fetch_file_urls(titles)
    print(f"Acquired {len(candidates)} candidates for Michael Jordan.")

    valid = []
    for t, u in candidates:
        img, h = download_and_crop(u)
        if img is not None:
            f = det.detect(img)
            if f is not None:
                e = emb.embed(img, f)
                valid.append((t, img, h, e))
                print(f"  Valid face: {t}")

    if len(valid) >= 2:
        # Check pairs for same person + distinct photo
        for i in range(len(valid)):
            t1, im1, h1, e1 = valid[i]
            for j in range(i + 1, len(valid)):
                t2, im2, h2, e2 = valid[j]
                sim = float(np.dot(e1, e2))
                im2_res = cv2.resize(im2, (im1.shape[1], im1.shape[0]))
                g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)
                g2 = cv2.cvtColor(im2_res, cv2.COLOR_BGR2GRAY)
                corr = float(cv2.matchTemplate(g1, g2, cv2.TM_CCORR_NORMED)[0][0])
                print(f"  Pair ({t1[:25]} vs {t2[:25]}): Sim={sim:.3f}, Corr={corr:.3f}")
                if 0.50 <= sim <= 0.88 and corr < 0.88:
                    cv2.imwrite(str(SET1_DIR / "michael_jordan.jpg"), im1)
                    cv2.imwrite(str(SET2_DIR / "michael_jordan_2.jpg"), im2)
                    print(f"  [SUCCESS] Michael Jordan enrolled and verified! Sim={sim:.3f}, Corr={corr:.3f}")
                    return True
    return False


def fix_tim_cook():
    print("\n--- Fixing Tim Cook ---")
    titles = [
        "File:Tim Cook 2017 (cropped).jpg",
        "File:Tim Cook (cropped).jpg",
        "File:Tim Cook in 2019 (cropped).jpg",
        "File:Tim Cook Apple CEO.jpg",
        "File:Tim Cook May 2014.jpg",
        "File:Tim Cook at WWDC 2014 (cropped).jpg",
        "File:Tim Cook in China (cropped).jpg",
    ]
    candidates = fetch_file_urls(titles)
    print(f"Acquired {len(candidates)} candidates for Tim Cook.")

    im1 = cv2.imread(str(SET1_DIR / "tim_cook.jpg"))
    f1 = det.detect(im1)
    e1 = emb.embed(im1, f1)
    g1 = cv2.cvtColor(im1, cv2.COLOR_BGR2GRAY)

    for t, u in candidates:
        img, h = download_and_crop(u)
        if img is None:
            continue
        f2 = det.detect(img)
        if f2 is None:
            continue
        e2 = emb.embed(img, f2)
        sim = float(np.dot(e1, e2))
        im2_res = cv2.resize(img, (im1.shape[1], im1.shape[0]))
        g2 = cv2.cvtColor(im2_res, cv2.COLOR_BGR2GRAY)
        corr = float(cv2.matchTemplate(g1, g2, cv2.TM_CCORR_NORMED)[0][0])
        print(f"  Candidate {t[:35]}: Sim={sim:.3f}, Corr={corr:.3f}")
        if 0.50 <= sim <= 0.88 and corr < 0.88:
            cv2.imwrite(str(SET2_DIR / "tim_cook_2.jpg"), img)
            print(f"  [SUCCESS] Tim Cook Photo 2 updated! Sim={sim:.3f}, Corr={corr:.3f}")
            return True
    return False


if __name__ == "__main__":
    res_mj = fix_michael_jordan()
    res_tc = fix_tim_cook()
    print(f"\nFinal: Michael Jordan = {res_mj}, Tim Cook = {res_tc}")
