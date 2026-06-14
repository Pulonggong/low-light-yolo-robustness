# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from pathlib import Path
from PIL import Image, ImageDraw

# === 修改成你的資料夾 ===
IMG_DIR = Path("/home/r/Pictures/dataset/images/test/Bear")
LBL_DIR = Path("/home/r/Pictures/dataset/labels/test/Bear_orig_backup")
OUT_DIR = LBL_DIR / "preview_pixel_bbox"
OUT_DIR.mkdir(exist_ok=True)

# 支援副檔名
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def find_image(stem):
    for ext in IMG_EXTS:
        p = IMG_DIR / f"{stem}{ext}"
        if p.exists():
            return p
    return None

for txt_path in sorted(LBL_DIR.glob("*.txt")):
    img_path = find_image(txt_path.stem)
    if not img_path:
        print(f"[skip] no image for {txt_path.name}")
        continue
    
    with Image.open(img_path) as im:
        draw = ImageDraw.Draw(im)
        W, H = im.size
        
        for line in txt_path.read_text().splitlines():
            parts = line.strip().split()
            if len(parts) < 5: continue
            cls, x1, y1, x2, y2 = parts[:5]
            try:
                x1, y1, x2, y2 = map(float, (x1, y1, x2, y2))
            except: 
                continue
            # 繪製矩形與文字
            draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
            draw.text((x1 + 3, y1 + 3), cls, fill="yellow")
        
        out_path = OUT_DIR / f"{txt_path.stem}_preview.jpg"
        im.save(out_path)
        print(f"[ok] {out_path}")

print("✅ 完成，可到資料夾查看:", OUT_DIR)

