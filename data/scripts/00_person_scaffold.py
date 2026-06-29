#!/usr/bin/env python3
"""
Step 0 (head start) - Pre-place accurate Person boxes for the office images.

COCO person detection is robust even though the fine-grained PPE models are not,
so this gives you correct `Person` (class 6) boxes for free. Output goes to a
SEPARATE folder (labels_person_scaffold/train) so nothing in labels/train is touched.

When you hand-label your seed set, start from these scaffolds: the Person box is
already drawn; you just add Helmet/Vest/Gloves/etc on top, then move/copy the file
into labels/train.
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "images" / "train"
OUT_DIR = ROOT / "labels_person_scaffold" / "train"
PERSON_USER_ID = 6


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", default=str(ROOT.parent / "models" / "pretrained" / "yolov8m.pt"))
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--range", nargs=2, type=int, default=[1417, 1626])
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    lo, hi = args.range

    imgs = [p for p in sorted(IMG_DIR.glob("*.jpg"))
            if p.stem.startswith("image") and p.stem[5:].isdigit()
            and lo <= int(p.stem[5:]) <= hi]
    n_box = 0
    for img in imgs:
        r = model.predict(str(img), conf=args.conf, imgsz=args.imgsz,
                          device=args.device, classes=[0], verbose=False)[0]  # COCO person=0
        rows = []
        for b in r.boxes:
            x, y, w, h = b.xywhn[0].tolist()
            rows.append(f"{PERSON_USER_ID} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
            n_box += 1
        (OUT_DIR / f"{img.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
    print(f"Scaffolded {len(imgs)} images, {n_box} person boxes -> {OUT_DIR}")


if __name__ == "__main__":
    main()
