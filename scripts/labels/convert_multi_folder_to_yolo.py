# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

# -*- coding: utf-8 -*-
from pathlib import Path
from PIL import Image

# === 你的資料根目錄（底下會遞迴找 labels）===
ROOT = Path("/home/r/Desktop/要訓練跟測試的")

# 類別名 → 類別ID（依你的 dataset.yaml）
CLASS_TO_ID = {
    "Bear": 21, "bear": 21, "BEAR": 21,
    "Butterfly": 80,
    "Horse": 17,
    "Sheep": 18,
    "Zebra": 22,
    "Giraffe": 23,
    "Elephant": 20, 
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
LABEL_DIR_NAMES = {"Label", "Labels", "label", "labels"}  # 只處理這些資料夾名

def is_yolo_format_line(line: str) -> bool:
    """判斷一行是否為 YOLO 格式：<int> <float> <float> <float> <float>（且四值在 0~1）"""
    parts = line.strip().split()
    if len(parts) < 5:
        return False
    try:
        int(parts[0])
        nums = list(map(float, parts[1:5]))
        return all(0.0 <= v <= 1.0 for v in nums)
    except Exception:
        return False

def find_image_for_label(label_path: Path) -> Path | None:
    """依 label 檔名尋找影像，會在同類別資料夾與常見子資料夾 Image/Images 嘗試。"""
    stem = label_path.stem
    cls_dir = label_path.parent.parent  # e.g. .../Bear/Label -> .../Bear

    # 先組合一批候選路徑
    candidates: list[Path] = []
    for ext in IMG_EXTS:
        candidates.append(cls_dir / f"{stem}{ext}")             # 同層
        candidates.append(cls_dir / "Image" / f"{stem}{ext}")   # /Image
        candidates.append(cls_dir / "Images" / f"{stem}{ext}")  # /Images
        candidates.append(cls_dir / "image" / f"{stem}{ext}")   # /image
        candidates.append(cls_dir / "images" / f"{stem}{ext}")  # /images

    # 先檢查候選
    for p in candidates:
        if p.exists():
            return p

    # 最後手段：在該類別資料夾底下遞迴搜尋
    for ext in IMG_EXTS:
        found = list(cls_dir.rglob(f"{stem}{ext}"))
        if found:
            return found[0]
    return None

def convert_one_label(label_path: Path, backup_root: Path, dry_run: bool = False) -> bool:
    """把單一標註檔從像素座標轉為 YOLO 格式並備份原檔。"""
    txt = label_path.read_text(encoding="utf-8").strip()
    if not txt:
        print(f"[WARN] empty label: {label_path}")
        return False

    # 已是 YOLO 格式就跳過
    if is_yolo_format_line(txt.splitlines()[0]):
        # print(f"[SKIP] already YOLO: {label_path}")
        return False

    img_path = find_image_for_label(label_path)
    if img_path is None:
        print(f"[WARN] image not found for label: {label_path}")
        return False

    try:
        with Image.open(img_path) as im:
            W, H = im.size
    except Exception as e:
        print(f"[WARN] open image failed: {img_path} :: {e}")
        return False

    yolo_lines: list[str] = []
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            print(f"[WARN] bad line (len<5): {label_path} :: {line}")
            continue

        cls_name = parts[0]
        if cls_name not in CLASS_TO_ID:
            print(f"[WARN] unknown class '{cls_name}' in {label_path} :: {line}")
            continue

        try:
            x1, y1, x2, y2 = map(float, parts[1:5])
        except Exception as e:
            print(f"[WARN] parse coords failed: {label_path} :: {line} :: {e}")
            continue

        # 夾住邊界並排序
        x1 = max(0.0, min(x1, W)); x2 = max(0.0, min(x2, W))
        y1 = max(0.0, min(y1, H)); y2 = max(0.0, min(y2, H))
        if x2 < x1: x1, x2 = x2, x1
        if y2 < y1: y1, y2 = y2, y1

        # 轉 YOLO (cx, cy, w, h)
        cx = ((x1 + x2) / 2.0) / W
        cy = ((y1 + y2) / 2.0) / H
        w  = (x2 - x1) / W
        h  = (y2 - y1) / H

        # 避免 0 並夾住 [0,1]
        w = max(1e-6, min(w, 1.0))
        h = max(1e-6, min(h, 1.0))
        cx = max(0.0, min(cx, 1.0))
        cy = max(0.0, min(cy, 1.0))

        cls_id = CLASS_TO_ID[cls_name]
        yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    if not yolo_lines:
        print(f"[WARN] no valid boxes after conversion: {label_path}")
        return False

    # 備份原始 txt（保留相對路徑層級）
    backup_path = backup_root / label_path.relative_to(ROOT)
    backup_path.parent.mkdir(parents=True, exist_ok=True)
    backup_path.write_text(txt + "\n", encoding="utf-8")

    # 覆寫為 YOLO
    if not dry_run:
        label_path.write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

    print(f"[OK] converted: {label_path}  (img={img_path.name}, size={W}x{H})")
    return True

def main():
    backup_root = ROOT.parent / f"{ROOT.name}_orig_backup"
    backup_root.mkdir(parents=True, exist_ok=True)

    # 收集 labels
    label_files = [p for p in ROOT.rglob("*.txt") if p.parent.name in LABEL_DIR_NAMES]
    print(f"Found {len(label_files)} label files under {ROOT}.")

    converted = 0
    for lp in sorted(label_files):
        if convert_one_label(lp, backup_root, dry_run=False):
            converted += 1

    print(f"\n✅ All done. processed={len(label_files)}, converted={converted}, backup_dir={backup_root}")

if __name__ == "__main__":
    main()
