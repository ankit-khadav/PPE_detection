#!/usr/bin/env python3
"""
Step 4 - Sanity-check labels and (optionally) render boxes onto images for review.

Checks every labels/train/*.txt for:
  - valid class id (0..11)
  - 5 fields per line
  - normalized coords in [0,1]
Prints a per-class count and lists any malformed files.

Optional visual review:
    python 04_verify_labels.py --draw 1417 1626 --out review_vis
draws boxes for imageLO..imageHI into ./review_vis so you can eyeball them.
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "images" / "train"
LBL_DIR = ROOT / "labels" / "train"
NAMES = ["Helmet", "Gloves", "Vest", "Boots", "Goggles", "none", "Person",
         "no_helmet", "no_goggle", "no_gloves", "no_boots", "no_vest"]


def check():
    counts = {i: 0 for i in range(12)}
    bad = []
    for f in sorted(LBL_DIR.glob("*.txt")):
        for ln, line in enumerate(f.read_text().splitlines(), 1):
            line = line.strip()
            if not line:
                continue
            p = line.split()
            if len(p) != 5:
                bad.append(f"{f.name}:{ln} wrong field count"); continue
            try:
                c = int(p[0]); coords = [float(x) for x in p[1:]]
            except ValueError:
                bad.append(f"{f.name}:{ln} non-numeric"); continue
            if not (0 <= c <= 11):
                bad.append(f"{f.name}:{ln} class {c} out of range")
            elif any(not (0 <= v <= 1) for v in coords):
                bad.append(f"{f.name}:{ln} coords out of [0,1]")
            else:
                counts[c] += 1
    print("Per-class box counts:")
    for i in range(12):
        print(f"  {i:2d} {NAMES[i]:11s}: {counts[i]}")
    print(f"\nMalformed lines: {len(bad)}")
    for b in bad[:30]:
        print("  ", b)


def draw(lo, hi, out):
    import cv2
    outdir = ROOT / out; outdir.mkdir(exist_ok=True)
    for img in sorted(IMG_DIR.glob("*.jpg")):
        s = img.stem
        if not (s.startswith("image") and s[5:].isdigit()):
            continue
        if not (lo <= int(s[5:]) <= hi):
            continue
        lf = LBL_DIR / f"{s}.txt"
        im = cv2.imread(str(img)); H, W = im.shape[:2]
        if lf.exists():
            for line in lf.read_text().splitlines():
                p = line.split()
                if len(p) != 5:
                    continue
                c = int(p[0]); cx, cy, w, h = [float(x) for x in p[1:]]
                x1, y1 = int((cx - w/2)*W), int((cy - h/2)*H)
                x2, y2 = int((cx + w/2)*W), int((cy + h/2)*H)
                cv2.rectangle(im, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(im, NAMES[c], (x1, max(0, y1-5)),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        cv2.imwrite(str(outdir / f"{s}.jpg"), im)
    print(f"Rendered review images into {outdir}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--draw", nargs=2, type=int, metavar=("LO", "HI"))
    ap.add_argument("--out", default="review_vis")
    a = ap.parse_args()
    check()
    if a.draw:
        draw(a.draw[0], a.draw[1], a.out)
