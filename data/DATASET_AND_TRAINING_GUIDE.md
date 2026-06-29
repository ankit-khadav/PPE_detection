# PPE Detection — Dataset, Weights, Labels & Training Guide

One reference for everything you need to (re)train the PPE detector: what the dataset is,
where the weights are, how the labels are defined, and how to train for high accuracy in the
office/warehouse environment. This supersedes the older per-topic notes.

---

## 1. What this model does

A **YOLOv8/YOLO11** object detector with a **6-class** compliance scheme. `Person` is *not* a
class — people are found separately by a COCO detector at runtime, and the backend
(`backend/src/postprocess.py`) associates each PPE box with the nearest person by box
containment. So the classes answer "is the PPE worn or not", not "where is a person".

| ID | Class | Meaning |
|----|-------|---------|
| 0 | Helmet    | hard hat correctly worn on the head |
| 1 | no_helmet | head with no helmet |
| 2 | Vest      | hi-vis/safety vest correctly worn |
| 3 | no_vest   | torso with no vest / not properly worn |
| 4 | Gloves    | hand(s) compliant — gloves worn |
| 5 | no_gloves | hand(s) non-compliant — bare, or gloves only held/in pocket |

Defined in `data.yaml` (`nc: 6`). The dataset mixes **web construction images** (varied
helmets/vests/gloves) with **self-generated office/warehouse images** (`image1417`–`image1730`)
that match the real deployment cameras and lighting.

---

## 2. Folder layout (relative to `PPE-Detection/`)

```
data/
  data.yaml                    6-class dataset config (edit `path:` on the train machine)
  data_weighted.yaml           auto-generated; train: points at the oversampled list
  train_weighted.txt           auto-generated; office images repeated for higher weight
  DATASET_AND_TRAINING_GUIDE.md  this file
  images/{train,val,test}/     .jpg/.jpeg images
  labels/{train,val,test}/     YOLO .txt labels (one per image)
  scripts/                     pipeline scripts (see §6)
  yolo11s.pt, yolo11m.pt       starting weights used by the fine-tune script
models/pretrained/             ppe_full.pt, best.pt, best1.pt, ppe_smoke.pt,
                               yolov8n/s/m.pt  (COCO + prior PPE weights)
backend/                       FastAPI inference service (+ backend/yolov8n.pt person model)
web/                           React dashboard
implementation.md              system architecture   |  UserStories.md  product requirements
```

---

## 3. Dataset size & class balance (current)

Images: **train 1361, val 190, test 179** (total 1730). Office-domain images are represented
in every split (train 229, val 47, test 38) so validation/test reflect the real environment.

Boxes per class:

| split | Helmet0 | no_helmet1 | Vest2 | no_vest3 | Gloves4 | no_gloves5 | total |
|-------|--------:|-----------:|------:|---------:|--------:|-----------:|------:|
| train | 1393 | 490 | 1334 | 722 | 1347 | 619 | 5905 |
| val   | 211  | 63  | 185  | 96  | 182  | 90  | 827  |
| test  | 203  | 54  | 195  | 73  | 200  | 85  | 810  |
| ALL   | 1807 | 607 | 1714 | 891 | 1729 | 794 | 7542 |

Validation status: 0 malformed label lines; every image has a label file; no person has a
class and its negation on the same box. (A handful of `imageNNN(1).txt` orphan label files
with no matching image exist in `labels/train/` — harmless; YOLO ignores them.)

---

## 4. Label format

One line per box in `labels/<split>/<image>.txt`:

```
<class_id> <x_center> <y_center> <width> <height>
```

All values normalized 0–1 to image width/height. A **background image** (no PPE/person of
interest) is a valid negative — give it an **empty** `.txt` file.

---

## 5. Labeling conventions

### 5.1 Helmet (0/1) and Vest (2/3)
Box the head for helmet status and the torso for vest status. A hard hat actually **on the
head** → `Helmet`; a bare head → `no_helmet`. A vest **worn** → `Vest`; a torso without one →
`no_vest`. A helmet/vest that is merely **held or carried** is *not* worn → label the head/torso
as the "no_" class and do **not** box the held object as `Helmet`/`Vest`.

### 5.2 Gloves (4/5) — the per-person rule
Gloves are the hardest class (small, low-res, subtle), so the rule is strict and **per person**:

> **A person is `Gloves` (4) only if every visible hand is properly gloved. If any visible hand
> is bare — or gloves are merely held / dangling / in a pocket — that person is `no_gloves` (5),
> and ALL of that person's hand boxes are labeled `no_gloves`.**

| Situation (per person) | Label for that person's hand boxes |
|------------------------|-----------------------------------|
| Both hands visible, both gloved | `Gloves` (4) |
| Both hands visible, only one gloved | `no_gloves` (5) — both boxes |
| Both hands visible, neither gloved | `no_gloves` (5) |
| Only one hand visible, gloved | `Gloves` (4) |
| Only one hand visible, bare | `no_gloves` (5) |
| Gloves held / dangling / in pocket (not worn) | `no_gloves` (5) |
| No hand visible | no box |

What gets a box: one **tight** box per **visible** hand (wrist to fingertips, include the glove
cuff). Do not include the forearm, a held tool, or the vest behind the hand. If a hand is
occluded/out of frame, don't invent a box for it.

Edge cases: a **yellow vest behind the hands** is not a glove — judge the hand itself, not nearby
fabric. **Holding gloves** = bare hand = `no_gloves`. On **motion blur**, label only if you can
still tell glove vs skin; otherwise leave the box off. In **multi-person** scenes, group hands by
person first, then apply the rule per person — one person can be `Gloves` while another is
`no_gloves`. Never let `Gloves` and `no_gloves` coexist on the **same** person.

### 5.3 How the current labels were produced
Hands were located with **COCO person detection (`yolov8m.pt`) + MediaPipe Pose** wrist/hand
landmarks (the dedicated hand model was unreliable on small/distant subjects); head and torso
boxes were derived from the same pose landmarks for the office no_helmet/no_vest labels. Every
office image was then **classified by visual review** of zoomed hand-crop montages. Web images
already carried per-hand boxes and were re-checked against the per-person rule (no changes
needed). The office batch (`image1631`–`image1730`) are office workers — bare heads and ordinary
shirts — so each got `no_helmet` + `no_vest` plus gloves/no_gloves; pure glove-on-table /
background shots were left as empty negatives.

---

## 6. Pipeline scripts (`data/scripts/`)

```
00_person_scaffold.py     pre-place COCO Person boxes as a hand-labeling head start
01_prepare_train_list.py  build train_weighted.txt + data_weighted.yaml (oversamples office
                          images, range 1417–1730, OVERSAMPLE=5 — tune 3–8 at top of file)
02_finetune.py            fine-tune (default weights yolo11s.pt, data=data_weighted.yaml)
03_autolabel.py           auto-label images that have no label yet (active-learning loop)
04_verify_labels.py       validate label files + render boxes for visual review (--draw)
05_autolabel_hybrid.py    hybrid auto-label variant
```

---

## 7. Training for high accuracy (especially gloves)

1. **Set `path:` in `data.yaml`** to this `data/` folder on the training machine.
2. **Train at high resolution.** Hands/helmets are small in office shots — use `imgsz=832` or
   `960`+ if memory allows. This is the single biggest lever for small-object recall.
3. **Oversample the office images** (already built into `01_prepare_train_list.py`) so the model
   adapts to your cameras/lighting; raise `OVERSAMPLE` if office recall lags.
4. **Augment for your environment:** brightness/HSV jitter (mixed warehouse + green-door
   lighting), mild scale/translation, motion blur; keep horizontal flip; avoid heavy rotation.
5. **Train long enough.** A 5-epoch smoke run underfits gloves — use ~80–100 epochs with
   `patience` (early stopping).
6. **Validate on office data.** val/test now include office images, so the reported metrics
   reflect the real deployment, not just easier web images.
7. **Tune per-class confidence at inference.** If gloves precision is low, raise the gloves
   threshold; if recall is low, lower it. The backend already separates worn vs not-worn logic.
8. **Iterate (active learning).** Use `03_autolabel.py` on any remaining unlabeled images, then
   `04_verify_labels.py --draw` to review and correct; fold corrections back in and retrain.

### Suggested commands (run from inside `data/`)
```bash
python scripts/01_prepare_train_list.py
python scripts/02_finetune.py --device 0 --epochs 100 --imgsz 832 --batch 16
# review / iterate:
python scripts/04_verify_labels.py --draw 1417 1730 --out review_vis
```

Best weights land in `runs/detect/<name>/weights/best.pt`. Point the backend at that file to
deploy. Note: CPU training is very slow — use a GPU (`--device 0`) or Apple MPS.

---

## 8. Known coverage gap
The remaining opportunity is the ~300 older **web** images that have no hand boxes. If gloves
recall is still short after training, annotating those (same per-person rule) is the next step.
A label backup from before the latest edits is kept in
`data/data_labels_backup_pre1730_20260623_113412/` in case you need to roll back.
