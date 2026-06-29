#!/usr/bin/env python3
"""
Step 3 - Auto-label the remaining (still-unlabeled) office images.

Runs a model over images/train and writes YOLO label files into labels/train,
ALWAYS mapped to YOUR 12-class IDs. It maps by CLASS NAME, so it works whether you
point it at:
  - your fine-tuned model (runs/.../best.pt, already 12-class)  -> identity mapping
  - or the raw Pretrained/ppe_full.pt (14-class)                -> name-based remap

Safety:
  - By default it ONLY writes labels for images that don't already have one,
    so your hand-labeled seed and existing labels are never overwritten.
  - Use --overwrite to redo everything (e.g. after a better model is trained).
  - Use --range 1417 1626 to restrict to your office images.

Review the output in LabelImg/Roboflow before adding to training. Auto-labels are a
draft: correct mistakes, then re-run step 1 + step 2 to improve the model (active learning).
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "images" / "train"
LBL_DIR = ROOT / "labels" / "train"

# Canonical: YOUR class name -> YOUR id
USER_IDS = {
    "Helmet": 0, "Gloves": 1, "Vest": 2, "Boots": 3, "Goggles": 4, "none": 5,
    "Person": 6, "no_helmet": 7, "no_goggle": 8, "no_gloves": 9,
    "no_boots": 10, "no_vest": 11,
}
# Aliases used by Pretrained/ppe_full.pt -> YOUR class name
ALIASES = {
    "Hardhat": "Helmet", "Safety Vest": "Vest", "NO-Hardhat": "no_helmet",
    "NO-Goggles": "no_goggle", "NO-Gloves": "no_gloves", "NO-Safety Vest": "no_vest",
    # ignored (not in your scheme): Mask, NO-Mask, Fall-Detected, Ladder, Safety Cone, machinery, vehicle
}


def to_user_id(model_class_name: str):
    name = ALIASES.get(model_class_name, model_class_name)
    return USER_IDS.get(name)   # None if not part of your scheme -> skipped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True, help="path to model .pt")
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--range", nargs=2, type=int, metavar=("LO", "HI"),
                    help="only label imageLO..imageHI (e.g. 1417 1626)")
    args = ap.parse_args()

    LBL_DIR.mkdir(parents=True, exist_ok=True)
    model = YOLO(args.weights)
    print("Model classes:", model.names)

    def in_range(stem):
        if not args.range:
            return True
        if stem.startswith("image") and stem[5:].isdigit():
            return args.range[0] <= int(stem[5:]) <= args.range[1]
        return False

    todo = [p for p in sorted(IMG_DIR.glob("*.jpg"))
            if in_range(p.stem) and (args.overwrite or not (LBL_DIR / f"{p.stem}.txt").exists())]
    print(f"Images to label: {len(todo)}")

    written = skipped_cls = 0
    for img in todo:
        r = model.predict(str(img), conf=args.conf, imgsz=args.imgsz,
                          device=args.device, verbose=False)[0]
        rows = []
        for b in r.boxes:
            uid = to_user_id(model.names[int(b.cls[0])])
            if uid is None:
                skipped_cls += 1
                continue
            x, y, w, h = b.xywhn[0].tolist()   # normalized cx,cy,w,h
            rows.append(f"{uid} {x:.6f} {y:.6f} {w:.6f} {h:.6f}")
        (LBL_DIR / f"{img.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        written += 1
    print(f"Wrote {written} label files. Skipped {skipped_cls} out-of-scheme detections.")
    print("REMINDER: review these drafts before training on them.")


if __name__ == "__main__":
    main()
