#!/usr/bin/env python3
"""
Hybrid auto-labeler (draft boxes).

Combines two models because no single available model handles your domain well:
  - yolov8m.pt (COCO)  -> reliable `Person` boxes (class 6)
  - ppe_full.pt        -> PPE items (helmet/vest/gloves/goggles + negatives), name-mapped

Writes YOLO labels (your 12-class IDs) into labels/train for the requested range,
only for images that don't already have a label (use --overwrite to force).

NOTE: these are DRAFTS. ppe_full.pt is weak on small/distant office subjects, so the
PPE boxes need a human review pass. Person boxes are trustworthy. Review with:
    python 04_verify_labels.py --draw 1417 1626 --out review_vis
"""
import argparse
from pathlib import Path
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
IMG_DIR = ROOT / "images" / "train"
LBL_DIR = ROOT / "labels" / "train"
MODELS = ROOT.parent / "models" / "pretrained"

USER_IDS = {"Helmet":0,"Gloves":1,"Vest":2,"Boots":3,"Goggles":4,"none":5,
            "Person":6,"no_helmet":7,"no_goggle":8,"no_gloves":9,"no_boots":10,"no_vest":11}
ALIASES = {"Hardhat":"Helmet","Safety Vest":"Vest","NO-Hardhat":"no_helmet",
           "NO-Goggles":"no_goggle","NO-Gloves":"no_gloves","NO-Safety Vest":"no_vest"}

def uid(name):
    return USER_IDS.get(ALIASES.get(name, name))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--person_weights", default=str(MODELS / "yolov8m.pt"))
    ap.add_argument("--ppe_weights", default=str(MODELS / "ppe_full.pt"))
    ap.add_argument("--person_conf", type=float, default=0.40)
    ap.add_argument("--ppe_conf", type=float, default=0.25)
    ap.add_argument("--imgsz", type=int, default=768)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--range", nargs=2, type=int, default=[1417, 1626])
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    LBL_DIR.mkdir(parents=True, exist_ok=True)
    person = YOLO(args.person_weights)
    ppe = YOLO(args.ppe_weights)
    lo, hi = args.range

    def in_range(s):
        return s.startswith("image") and s[5:].isdigit() and lo <= int(s[5:]) <= hi

    todo = [p for p in sorted(IMG_DIR.glob("*.jpg"))
            if in_range(p.stem) and (args.overwrite or not (LBL_DIR / f"{p.stem}.txt").exists())]
    print(f"Images to label: {len(todo)}")

    n_person = n_ppe = 0
    for i, img in enumerate(todo, 1):
        rows = []
        rp = person.predict(str(img), conf=args.person_conf, imgsz=args.imgsz,
                            device=args.device, classes=[0], verbose=False)[0]
        for b in rp.boxes:
            x,y,w,h = b.xywhn[0].tolist(); rows.append(f"6 {x:.6f} {y:.6f} {w:.6f} {h:.6f}"); n_person += 1
        rq = ppe.predict(str(img), conf=args.ppe_conf, imgsz=args.imgsz,
                        device=args.device, verbose=False)[0]
        for b in rq.boxes:
            cid = uid(ppe.names[int(b.cls[0])])
            if cid is None or cid == 6:
                continue
            x,y,w,h = b.xywhn[0].tolist(); rows.append(f"{cid} {x:.6f} {y:.6f} {w:.6f} {h:.6f}"); n_ppe += 1
        (LBL_DIR / f"{img.stem}.txt").write_text("\n".join(rows) + ("\n" if rows else ""))
        if i % 25 == 0:
            print(f"  {i}/{len(todo)} done")
    print(f"Done. Person boxes: {n_person}, PPE boxes: {n_ppe}, files: {len(todo)}")
    print("REVIEW these drafts before training.")

if __name__ == "__main__":
    main()
