#!/usr/bin/env python3
"""
Step 2 - Fine-tune the 6-class PPE detector on Apple-Silicon GPU (MPS).

Trains on the weighted list from step 1 (office images oversampled) and validates
on images/val (now includes a held-out office slice). Best weights land in
runs/detect/<name>/weights/best.pt.

GPU (MPS) notes for this machine (Apple M5, 8-core GPU, 16 GB unified memory):
  - device defaults to 'mps' -> trains on the GPU, not the CPU.
  - PYTORCH_ENABLE_MPS_FALLBACK=1 is set so the few ops MPS lacks fall back to CPU
    instead of crashing.
  - batch/imgsz defaults are sized for 16 GB shared memory. If you hit an
    out-of-memory error, lower --batch first, then --imgsz.

Usage:
    python scripts/02_finetune.py                          # MPS, sensible defaults
    python scripts/02_finetune.py --imgsz 960 --batch 6    # higher res, smaller batch
    python scripts/02_finetune.py --epochs 5 --name smoke  # quick pipeline smoke test
"""
import os
# Must be set BEFORE torch is imported (ultralytics imports torch).
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent


def resolve_device(requested: str) -> str:
    """Pick MPS when available; warn and fall back to CPU otherwise."""
    if requested == "mps":
        if torch.backends.mps.is_available():
            return "mps"
        print("⚠️  MPS not available — falling back to CPU (training will be slow).")
        return "cpu"
    return requested


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data_weighted.yaml"),
                    help="6-class weighted dataset yaml (from step 1)")
    ap.add_argument("--weights", default="yolo11s.pt",
                    help="base model: yolo11s.pt (best fit for 16GB MPS) | yolo11m.pt (heavier) | a PPE .pt")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--imgsz", type=int, default=768,
                    help="office subjects are small/distant -> larger helps; 768 balances accuracy/memory")
    ap.add_argument("--batch", type=int, default=8,
                    help="sized for 16GB unified memory; lower if you hit OOM")
    ap.add_argument("--device", default="mps", help="'mps' (Apple GPU) | 'cpu' | '0' CUDA")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--name", default="ppe_6class")
    ap.add_argument("--patience", type=int, default=25)
    args = ap.parse_args()

    device = resolve_device(args.device)
    # AMP (fp16) produces NaN losses on Apple MPS and is pointless on CPU -> fp32 there.
    use_amp = device not in ("mps", "cpu")
    print(f">>> device={device}  base={args.weights}  imgsz={args.imgsz}  batch={args.batch}  amp={use_amp}")

    model = YOLO(args.weights)   # head auto-resizes to the 6 classes in the data yaml
    model.train(
        data=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        device=device,
        workers=args.workers,
        amp=use_amp,
        name=args.name,
        patience=args.patience,
        # Augmentations for a small, fixed-camera office/warehouse domain:
        # synthesise lighting/scale variation so the model generalises in-place.
        hsv_h=0.015, hsv_s=0.7, hsv_v=0.5,   # colour / brightness jitter
        degrees=5, translate=0.1, scale=0.5, # mild geometric variety
        fliplr=0.5, mosaic=1.0, close_mosaic=10,
        optimizer="auto", cos_lr=True, plots=True,
        project=str(ROOT / "runs" / "detect"),
    )

    best = ROOT / "runs" / "detect" / args.name / "weights" / "best.pt"
    if best.exists():
        print(f"\n>>> Evaluating best weights on the test split (incl. office)…")
        YOLO(str(best)).val(data=args.data, split="test", imgsz=args.imgsz, device=device)
        print(f"\nDone. Best weights: {best}")
        print(f"Deploy:  cp '{best}' ../models/pretrained/ppe_full.pt")


if __name__ == "__main__":
    main()
