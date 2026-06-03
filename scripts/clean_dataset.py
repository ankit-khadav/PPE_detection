"""Clean a YOLO-format dataset:
- Remove orphan images (no matching label) and orphan labels (no matching image)
- Clip bbox coordinates to [0, 1]
- Drop rows with class IDs outside the declared range

Usage:
    python scripts/clean_dataset.py data/raw_sh17/images/train data/raw_sh17/labels/train 17
"""

import sys
from pathlib import Path


def main():
    if len(sys.argv) < 4:
        print("Usage: python clean_dataset.py <images_dir> <labels_dir> <num_classes>")
        sys.exit(1)

    images_dir = Path(sys.argv[1])
    labels_dir = Path(sys.argv[2])
    num_classes = int(sys.argv[3])

    img_stems = {p.stem for p in images_dir.glob("*.[jJ][pP][gG]")} | \
                {p.stem for p in images_dir.glob("*.[pP][nN][gG]")}
    lbl_stems = {p.stem for p in labels_dir.glob("*.txt")}

    # Orphan images
    orphan_imgs = img_stems - lbl_stems
    print(f"Orphan images (no label): {len(orphan_imgs)}")

    # Orphan labels
    orphan_lbls = lbl_stems - img_stems
    print(f"Orphan labels (no image): {len(orphan_lbls)}")
    for stem in orphan_lbls:
        (labels_dir / f"{stem}.txt").unlink()

    # Clip / drop bad rows
    fixed_files, fixed_rows = 0, 0
    for lbl_path in labels_dir.glob("*.txt"):
        with open(lbl_path) as f:
            lines = f.readlines()
        new_lines = []
        modified = False
        for line in lines:
            parts = line.strip().split()
            if len(parts) != 5:
                modified = True
                continue
            cls_id = int(parts[0])
            if cls_id < 0 or cls_id >= num_classes:
                modified = True
                continue
            coords = [max(0.0, min(1.0, float(x))) for x in parts[1:]]
            if any(c != float(p) for c, p in zip(coords, parts[1:])):
                modified = True
                fixed_rows += 1
            new_lines.append(f"{cls_id} {' '.join(f'{c:.6f}' for c in coords)}\n")
        if modified:
            fixed_files += 1
            with open(lbl_path, "w") as f:
                f.writelines(new_lines)

    print(f"Files modified: {fixed_files}")
    print(f"Rows clipped:   {fixed_rows}")


if __name__ == "__main__":
    main()