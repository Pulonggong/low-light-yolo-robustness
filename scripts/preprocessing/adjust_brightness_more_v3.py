# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

import os
from PIL import Image, ImageEnhance
from pathlib import Path
import numpy as np
import shutil

# ========= 設定區 =========
SOURCE_IMAGES_ROOT = Path("/home/r/Desktop/切割/images")
SOURCE_LABELS_ROOT = Path("/home/r/Desktop/切割/labels")
OUTPUT_IMAGES_ROOT = Path("/home/r/Pictures/dataset/images")
OUTPUT_LABELS_ROOT = Path("/home/r/Pictures/dataset/labels")

SPLITS = ["train", "val", "test"]  # 你有 train/val/test 就這樣寫
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

PROFILES = [
    {"name": "normal", "suffix": "__normal", "type": "normal"},
    {"name": "low1",   "suffix": "__low",    "type": "low", "brightness": 0.7, "gamma": 1.5},
    {"name": "low2",   "suffix": "__low2",   "type": "low", "brightness": 0.5, "gamma": 1.8},
]

ALLOW_TEST_WITHOUT_LABELS = True
# ==========================


def make_low_image(img: Image.Image, brightness: float, gamma: float) -> Image.Image:
    # 先整體變暗（brightness < 1 會變暗）
    img = ImageEnhance.Brightness(img).enhance(brightness)

    # 再做 gamma（gamma > 1 會讓暗部更暗，形成低光感）
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.power(arr, gamma)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS


def build_label_map(labels_split_dir: Path):
    """
    掃描 labels/<split> 底下所有 txt（含子資料夾），建立 stem->path 對照。
    若同 stem 出現多次，會印警告並保留第一個。
    """
    label_map = {}
    if not labels_split_dir.exists():
        return label_map

    for lp in labels_split_dir.rglob("*.txt"):
        stem = lp.stem
        if stem in label_map:
            print(f"⚠️ labels 重複 stem：{stem} -> 保留 {label_map[stem]}，忽略 {lp}")
            continue
        label_map[stem] = lp
    return label_map


def safe_base_from_rel(rel_noext: Path) -> str:
    """
    用相對路徑當 base，避免不同資料夾同名檔案互相覆蓋。
    例如：
      train/0001.jpg -> "0001"
      train/Bear/0001.jpg -> "Bear__0001"
      train/a/b/0001.jpg -> "a__b__0001"
    """
    s = str(rel_noext).replace(os.sep, "__")
    # 避免奇怪字元
    s = s.replace(" ", "_")
    return s


def main():
    print(">>> RUNNING FILE:", __file__)

    total_imgs = 0
    ok_imgs = 0
    fail_imgs = 0
    missing_labels = 0
    written = {p["name"]: 0 for p in PROFILES}

    for split in SPLITS:
        split_src = SOURCE_IMAGES_ROOT / split
        if not split_src.exists():
            print(f"⚠️ 跳過：{split_src} 不存在")
            continue

        labels_split_dir = SOURCE_LABELS_ROOT / split
        label_map = build_label_map(labels_split_dir)

        out_img_dir = OUTPUT_IMAGES_ROOT / split
        out_lbl_dir = OUTPUT_LABELS_ROOT / split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        # 直接掃 split 底下所有影像（不管有沒有 class 子資料夾都行）
        img_list = [p for p in split_src.rglob("*") if is_image(p)]
        if len(img_list) == 0:
            print(f"⚠️ {split_src} 底下找不到任何圖片（支援：{sorted(IMG_EXTS)}）")
            continue

        print(f"📌 Split={split} 找到圖片：{len(img_list)} 張；labels 可用：{len(label_map)} 個 stem")

        for img_path in sorted(img_list):
            total_imgs += 1

            # 用相對路徑做 base，避免同名覆蓋
            rel = img_path.relative_to(split_src)
            rel_noext = rel.with_suffix("")   # e.g. Bear/0001
            base = safe_base_from_rel(rel_noext)  # e.g. Bear__0001

            try:
                with Image.open(img_path) as im:
                    im = im.convert("RGB")

                    for prof in PROFILES:
                        new_stem = f"{base}{prof['suffix']}"
                        out_img_path = out_img_dir / f"{new_stem}{img_path.suffix.lower()}"
                        out_lbl_path = out_lbl_dir / f"{new_stem}.txt"

                        # 存圖
                        if prof["type"] == "normal":
                            im.save(out_img_path)
                        else:
                            low = make_low_image(im, prof["brightness"], prof["gamma"])
                            low.save(out_img_path)

                        written[prof["name"]] += 1

                        # 複製 label（用「原圖 stem」找 label）
                        lbl_src = label_map.get(img_path.stem, None)
                        if lbl_src and lbl_src.exists():
                            shutil.copyfile(lbl_src, out_lbl_path)
                        else:
                            missing_labels += 1
                            if not (ALLOW_TEST_WITHOUT_LABELS and split == "test"):
                                print(f"⚠️ 找不到標註：split={split} img={img_path}（stem={img_path.stem}）")

                ok_imgs += 1

            except Exception as e:
                fail_imgs += 1
                print(f"❌ 影像處理失敗: {img_path} -> {e}")
                continue

        print(f"✅ Split 完成：{split}")

    print("-" * 60)
    print(f"來源影像總數（原圖）：{total_imgs}")
    print(f"成功處理原圖：{ok_imgs}")
    print(f"失敗原圖：{fail_imgs}")
    print(f"缺標註原圖數：{missing_labels}")
    print("各版本輸出張數：")
    for k, v in written.items():
        print(f"  - {k}: {v}")

    print("\n✅ 輸出資料夾：")
    print(f"  images: {OUTPUT_IMAGES_ROOT}")
    print(f"  labels: {OUTPUT_LABELS_ROOT}")
    print("（輸出格式：images/{split}/*.jpg + labels/{split}/*.txt）")


if __name__ == "__main__":
    main()
