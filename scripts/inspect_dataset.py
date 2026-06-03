"""
inspect_dataset.py
------------------
YOLO-format dataset inspector for 51ddhesh/PPE_Detection.
 
Expected structure:
    data/raw_sh17/PPE/
        data.yaml
        train/
            images/  *.jpg / *.png
            labels/  *.txt   (YOLO format: class cx cy w h)
        valid/
            images/
            labels/
        test/
            images/
            labels/
 
Run:
    python inspect_dataset.py
    # or point at a different root:
    python inspect_dataset.py --root data/raw_sh17/PPE
"""
 
import argparse
import sys
from collections import Counter, defaultdict
from pathlib import Path
 
import yaml
 
 
PRIORITY_CLASSES = {"helmet", "vest", "gloves"}  # what we actually care about
HEALTH_MIN = 1000  # >= 1000 instances is "healthy" for transfer learning
 
 
def load_class_names(data_yaml: Path):
    """Read class names from data.yaml. Supports both list and dict 'names' formats."""
    with open(data_yaml, "r") as f:
        cfg = yaml.safe_load(f)
 
    names = cfg.get("names")
    if isinstance(names, dict):
        # {0: "Vest", 1: "Helmet", ...}
        names = [names[i] for i in sorted(names.keys())]
    elif not isinstance(names, list):
        raise ValueError(f"Unexpected 'names' format in {data_yaml}: {type(names)}")
 
    return names, cfg
 
 
def scan_split(split_dir: Path, class_names):
    """Scan one split (train/valid/test) and return stats."""
    images_dir = split_dir / "images"
    labels_dir = split_dir / "labels"
 
    if not images_dir.exists() or not labels_dir.exists():
        return None
 
    image_files = sorted(
        [p for p in images_dir.iterdir()
         if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")]
    )
    label_files = sorted([p for p in labels_dir.iterdir() if p.suffix.lower() == ".txt"])
 
    image_stems = {p.stem for p in image_files}
    label_stems = {p.stem for p in label_files}
 
    images_without_labels = sorted(image_stems - label_stems)
    labels_without_images = sorted(label_stems - image_stems)
 
    class_counts = Counter()
    images_with_priority_class = defaultdict(set)  # class_name -> set of image stems
    empty_label_files = []
    malformed_files = []
 
    for lbl in label_files:
        try:
            lines = [ln.strip() for ln in lbl.read_text().splitlines() if ln.strip()]
        except Exception as e:
            malformed_files.append((lbl.name, f"read error: {e}"))
            continue
 
        if not lines:
            empty_label_files.append(lbl.name)
            continue
 
        for ln in lines:
            parts = ln.split()
            if len(parts) < 5:
                malformed_files.append((lbl.name, f"bad line: {ln!r}"))
                continue
            try:
                cls_id = int(parts[0])
            except ValueError:
                malformed_files.append((lbl.name, f"bad class id: {parts[0]!r}"))
                continue
 
            if cls_id < 0 or cls_id >= len(class_names):
                malformed_files.append((lbl.name, f"class id out of range: {cls_id}"))
                continue
 
            cls_name = class_names[cls_id]
            class_counts[cls_name] += 1
 
            if cls_name.lower() in PRIORITY_CLASSES:
                images_with_priority_class[cls_name.lower()].add(lbl.stem)
 
    return {
        "images_dir": images_dir,
        "labels_dir": labels_dir,
        "n_images": len(image_files),
        "n_labels": len(label_files),
        "images_without_labels": images_without_labels,
        "labels_without_images": labels_without_images,
        "class_counts": class_counts,
        "images_with_priority_class": images_with_priority_class,
        "empty_label_files": empty_label_files,
        "malformed_files": malformed_files,
    }
 
 
def health_label(count: int) -> str:
    if count >= HEALTH_MIN:
        return "OK"
    if count >= HEALTH_MIN // 2:
        return "WARN"
    return "BAD"
 
 
def print_split_report(split_name: str, stats, class_names):
    print(f"\n=== {split_name.upper()} ===")
    if stats is None:
        print(f"  (skipped — directory not found)")
        return
 
    print(f"  images:                {stats['n_images']}")
    print(f"  label files:           {stats['n_labels']}")
    print(f"  images w/o labels:     {len(stats['images_without_labels'])}")
    print(f"  labels w/o images:     {len(stats['labels_without_images'])}")
    print(f"  empty label files:    {len(stats['empty_label_files'])}")
    print(f"  malformed entries:     {len(stats['malformed_files'])}")
 
    if stats["malformed_files"]:
        print("    first 5 malformed:")
        for name, reason in stats["malformed_files"][:5]:
            print(f"      - {name}: {reason}")
 
    print("\n  class instance counts:")
    total = 0
    for cls in class_names:
        cnt = stats["class_counts"].get(cls, 0)
        total += cnt
        marker = ""
        if cls.lower() in PRIORITY_CLASSES:
            marker = f"   [{health_label(cnt)}]"
        print(f"    {cls:<14} {cnt:>6}{marker}")
    print(f"    {'TOTAL':<14} {total:>6}")
 
    print("\n  unique images per priority class:")
    for cls in PRIORITY_CLASSES:
        n = len(stats["images_with_priority_class"].get(cls, set()))
        print(f"    {cls:<14} {n:>6} images")
 
 
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw_sh17/PPE",
                    help="dataset root containing data.yaml and train/valid/test/")
    args = ap.parse_args()
 
    root = Path(args.root)
    data_yaml = root / "data.yaml"
 
    if not data_yaml.exists():
        print(f"ERROR: {data_yaml} not found.")
        print("Make sure --root points at the folder that contains data.yaml.")
        sys.exit(1)
 
    class_names, cfg = load_class_names(data_yaml)
 
    print("=" * 60)
    print("PPE DATASET INSPECTION (YOLO format)")
    print("=" * 60)
    print(f"root:    {root.resolve()}")
    print(f"yaml:    {data_yaml}")
    print(f"classes: {class_names}  (nc={len(class_names)})")
 
    overall_class_counts = Counter()
    for split in ("train", "valid", "test"):
        stats = scan_split(root / split, class_names)
        print_split_report(split, stats, class_names)
        if stats:
            overall_class_counts.update(stats["class_counts"])
 
    print("\n" + "=" * 60)
    print("OVERALL CLASS HEALTH (train+valid+test)")
    print("=" * 60)
    for cls in class_names:
        cnt = overall_class_counts.get(cls, 0)
        marker = ""
        if cls.lower() in PRIORITY_CLASSES:
            marker = f"   [{health_label(cnt)}]"
        print(f"  {cls:<14} {cnt:>6}{marker}")
    print(f"  {'TOTAL':<14} {sum(overall_class_counts.values()):>6}")
 
    print("\nLegend (priority classes only):")
    print(f"  OK    >= {HEALTH_MIN} instances  (good for fine-tuning)")
    print(f"  WARN  >= {HEALTH_MIN // 2}  instances  (usable, may need augmentation)")
    print(f"  BAD   <  {HEALTH_MIN // 2}  instances  (too few — model will struggle)")
    print("\nDone.\n")
 
 
if __name__ == "__main__":
    main()