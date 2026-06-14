# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from pathlib import Path
from PIL import Image

# === 換成你資料集的「絕對路徑」 ===
IMG_DIR = Path("/home/r/Pictures/dataset/images/test/Bear")
LBL_DIR = Path("/home/r/Pictures/dataset/labels/test/Bear")

CLASS_TO_ID = {
    "Bear": 21,
    "bear": 21,
    "BEAR": 21,        # 如有其他大小寫或別名可繼續加
}

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

BACKUP_DIR = LBL_DIR.parent / (LBL_DIR.name + "_orig_backup")
BACKUP_DIR.mkdir(parents=True, exist_ok=True)

def is_yolo_format_line(line: str) -> bool:
    parts = line.strip().split()
    if len(parts) < 5:
        return False
    try:
        int(parts[0])
        float(parts[1]); float(parts[2]); float(parts[3]); float(parts[4])
        return True
    except:
        return False

def convert_file(stem: str):
    # 找對應圖片
    img_path = None
    for ext in IMG_EXTS:
        p = IMG_DIR / f"{stem}{ext}"
        if p.exists():
            img_path = p
            break
    if img_path is None:
        print(f"[WARN] image not found for label: {stem}")
        return False

    lbl_path = LBL_DIR / f"{stem}.txt"
    if not lbl_path.exists():
        print(f"[WARN] label file missing: {lbl_path}")
        return False

    txt = lbl_path.read_text().strip()
    if not txt:
        print(f"[WARN] empty label: {lbl_path}")
        return False

    # 已是 YOLO 格式就略過
    first_line = txt.splitlines()[0]
    if is_yolo_format_line(first_line):
        # print(f"[SKIP] already YOLO: {lbl_path}")
        return False

    with Image.open(img_path) as im:
        W, H = im.size

    yolo_lines = []
    for line in txt.splitlines():
        parts = line.strip().split()
        if len(parts) < 5:
            print(f"[WARN] bad line (len<5): {lbl_path} :: {line}")
            continue

        cls_name = parts[0]
        try:
            x1, y1, x2, y2 = map(float, parts[1:5])
        except Exception as e:
            print(f"[WARN] parse coords failed: {lbl_path} :: {line} :: {e}")
            continue

        if cls_name not in CLASS_TO_ID:
            print(f"[WARN] unknown class '{cls_name}' in {lbl_path} (line: {line})")
            continue

        # clamp & 轉換
        x1 = max(0.0, min(x1, W)); x2 = max(0.0, min(x2, W))
        y1 = max(0.0, min(y1, H)); y2 = max(0.0, min(y2, H))
        if x2 < x1: x1, x2 = x2, x1
        if y2 < y1: y1, y2 = y2, y1

        cx = ((x1 + x2) / 2.0) / W
        cy = ((y1 + y2) / 2.0) / H
        w  = (x2 - x1) / W
        h  = (y2 - y1) / H

        cx = max(0.0, min(cx, 1.0))
        cy = max(0.0, min(cy, 1.0))
        w  = max(1e-6, min(w, 1.0))
        h  = max(1e-6, min(h, 1.0))

        cls_id = CLASS_TO_ID[cls_name]
        yolo_lines.append(f"{cls_id} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    if not yolo_lines:
        print(f"[WARN] no valid boxes after conversion: {lbl_path}")
        return False

    # 備份舊檔後覆寫
    (BACKUP_DIR / f"{stem}.txt").write_text(txt + "\n")
    lbl_path.write_text("\n".join(yolo_lines) + "\n")
    print(f"[OK] converted: {lbl_path}")
    return True

# === 主程式：統計一下 ===
converted = 0
processed = 0
for p in sorted(LBL_DIR.glob("*.txt")):
    processed += 1
    if convert_file(p.stem):
        converted += 1

print(f"Done. processed={processed}, converted={converted}, backup_dir={BACKUP_DIR}")
