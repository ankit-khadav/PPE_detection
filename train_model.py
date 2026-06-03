"""
train_model.py
--------------
Two-stage YOLOv8 fine-tuning for the 51ddhesh/PPE_Detection dataset.
 
Stage 1 (sanity, ~10 min on a laptop):
    python train_model.py --epochs 10 --base yolov8s.pt --name ppe_sanity --batch 16
 
Stage 2 (production, target mAP@50 > 0.90):
    python train_model.py --epochs 100 --base yolov8m.pt --name ppe_v1 --batch -1
 
Eval on test set (after training):
    python train_model.py --eval-only --weights runs/detect/ppe_v1/weights/best.pt
 
The data.yaml that ships with the dataset (data/raw_sh17/PPE/data.yaml) is used
by default. Ultralytics resolves train/valid/test paths relative to that file.
"""
 
import argparse
from pathlib import Path
 
from ultralytics import YOLO
 
 
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/raw_sh17/PPE/data.yaml",
                    help="path to dataset data.yaml")
    ap.add_argument("--base", default="yolov8m.pt",
                    help="pretrained weights to fine-tune from "
                         "(yolov8n.pt / yolov8s.pt / yolov8m.pt / yolov8l.pt)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--batch", type=int, default=-1,
                    help="-1 = auto (Ultralytics chooses); set explicit int on small GPUs")
    ap.add_argument("--name", default="ppe_v1", help="run name under runs/detect/")
    ap.add_argument("--patience", type=int, default=25,
                    help="early-stop patience in epochs")
    ap.add_argument("--device", default="",
                    help="'' = auto, '0' = first CUDA, 'mps' = Apple Silicon, 'cpu' = CPU")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--freeze", type=int, default=0,
                    help="freeze first N layers (10 = freeze backbone; big speedup)")
    ap.add_argument("--cache", default="",
                    help="'' (off), 'ram' (fastest, needs RAM), or 'disk' (fast, persistent)")
    ap.add_argument("--fraction", type=float, default=1.0,
                    help="fraction of training data to use (0.0–1.0). 0.5 = half.")
 
    # eval-only
    ap.add_argument("--eval-only", action="store_true",
                    help="skip training and run validation on the test split")
    ap.add_argument("--weights", default="",
                    help="weights to load for --eval-only (e.g. runs/detect/ppe_v1/weights/best.pt)")
    return ap.parse_args()
 
 
def train(args):
    print(f"\n>>> Loading base model: {args.base}")
    model = YOLO(args.base)
 
    print(f">>> Training on {args.data}")
    print(f"    epochs={args.epochs}  imgsz={args.imgsz}  batch={args.batch}")
    print(f"    device={args.device or 'auto'}  patience={args.patience}\n")
 
    cache_arg = args.cache if args.cache else False  # False = no cache, 'ram'/'disk' = enable
 
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        name=args.name,
        patience=args.patience,
        device=args.device,
        workers=args.workers,
        freeze=args.freeze if args.freeze > 0 else None,
        cache=cache_arg,
        fraction=args.fraction,
 
        # Augmentation — moderate, suitable for safety-PPE imagery
        hsv_h=0.015,
        hsv_s=0.7,
        hsv_v=0.4,
        degrees=0.0,
        translate=0.1,
        scale=0.5,
        shear=0.0,
        perspective=0.0,
        flipud=0.0,
        fliplr=0.5,
        mosaic=1.0,
        mixup=0.1,
        copy_paste=0.0,
 
        # Optim
        optimizer="auto",
        cos_lr=True,
 
        # Output
        plots=True,
        save=True,
        verbose=True,
    )
 
    # Auto-eval on test split when training is done
    print("\n>>> Training finished. Running validation on the TEST split...\n")
    best = Path("runs") / "detect" / args.name / "weights" / "best.pt"
    if best.exists():
        eval_model = YOLO(str(best))
        eval_model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device)
        print(f"\n>>> Best weights: {best}")
    else:
        print(f"!! Could not find {best} — skipping test eval.")
 
 
def eval_only(args):
    weights = args.weights or f"runs/detect/{args.name}/weights/best.pt"
    print(f">>> Loading weights: {weights}")
    model = YOLO(weights)
    print(f">>> Validating on {args.data} (split=test)\n")
    model.val(data=args.data, split="test", imgsz=args.imgsz, device=args.device)
 
 
def main():
    args = parse_args()
    if args.eval_only:
        eval_only(args)
    else:
        train(args)
 
 
if __name__ == "__main__":
    main()