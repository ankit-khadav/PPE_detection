#!/usr/bin/env python3
"""
Step 1 - Build a weighted training list.

Your new office images (image1417..image1626) are the ones that matter most for
office accuracy, but they are a minority next to the ~1142 existing train images.
This script "oversamples" the office images (lists each one OVERSAMPLE times) so the
trainer sees them more often -> the model pays more attention to your environment.

It writes:
  - train_weighted.txt   (image paths, office images repeated OVERSAMPLE times)
  - data_weighted.yaml   (a copy of data.yaml whose `train:` points at that txt)

Only images that ALREADY have a non-empty label file in labels/train are included,
so unlabeled images never enter training. Run step 1 again whenever you add new
hand-labeled / corrected office labels.
"""
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parent.parent          # the dataset root
IMG_DIR = ROOT / "images" / "train"
LBL_DIR = ROOT / "labels" / "train"

OVERSAMPLE = 5                 # how many times to repeat each office image (tune 3-8)
OFFICE_LO, OFFICE_HI = 1417, 1730   # your self-generated office image range


def office_index(stem: str):
    """Return the integer N for 'imageN', else None."""
    if stem.startswith("image") and stem[5:].isdigit():
        return int(stem[5:])
    return None


def has_label(stem: str) -> bool:
    p = LBL_DIR / f"{stem}.txt"
    return p.exists() and p.stat().st_size > 0


def main():
    lines, n_office, n_other = [], 0, 0
    # Include every image extension present in the dataset — .jpeg/.png images were
    # being silently dropped from training when only *.jpg was globbed.
    imgs = sorted(p for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG")
                  for p in IMG_DIR.glob(ext))
    for img in imgs:
        stem = img.stem
        if not has_label(stem):
            continue                      # skip unlabeled images
        idx = office_index(stem)
        is_office = idx is not None and OFFICE_LO <= idx <= OFFICE_HI
        repeat = OVERSAMPLE if is_office else 1
        lines += [str(img.resolve())] * repeat
        if is_office:
            n_office += 1
        else:
            n_other += 1

    out_txt = ROOT / "train_weighted.txt"
    out_txt.write_text("\n".join(lines) + "\n")

    # Write a data yaml that uses the weighted list for training
    base = yaml.safe_load((ROOT / "data.yaml").read_text())
    base["path"] = str(ROOT)
    base["train"] = str(out_txt)
    (ROOT / "data_weighted.yaml").write_text(yaml.safe_dump(base, sort_keys=False))

    print(f"Labeled office images : {n_office} (each listed x{OVERSAMPLE})")
    print(f"Labeled other images  : {n_other}")
    print(f"Total training entries : {len(lines)}")
    print(f"Wrote {out_txt}")
    print(f"Wrote {ROOT/'data_weighted.yaml'}  <- use this as `data=` when training")


if __name__ == "__main__":
    main()
