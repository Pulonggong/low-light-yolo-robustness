# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from PIL import Image, ImageEnhance
from pathlib import Path
import numpy as np
import shutil

# ========= 設定區（依你的路徑改）=========
SOURCE_ROOT = Path("/home/r/Desktop/要訓練跟測試的")   # 來源（含 train / test）
OUTPUT_IMAGES_ROOT = Path("/home/r/Pictures/dataset/images")  # 影像輸出根
OUTPUT_LABELS_ROOT = Path("/home/r/Pictures/dataset/labels")  # 標註輸出根

SPLITS = ["train", "test"]      # 需要也可加 "val"
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}

BRIGHTNESS_FACTOR = 0.5         # 亮度係數（<1 變暗）
GAMMA = 1.8                     # Gamma（>1 暗部更暗）
SUFFIX = "__low"                # 輸出檔名後綴（副檔名前）

# 額外控制
ALLOW_TEST_WITHOUT_LABELS = True    # test 沒標註就不噴滿警告
PRINT_MATCH = False                 # True 會印出每次標註命中的來源（偵錯）
# ========================================


def make_low_image(img):
    img = ImageEnhance.Brightness(img).enhance(BRIGHTNESS_FACTOR)
    arr = np.asarray(img, dtype=np.float32) / 255.0
    arr = np.power(arr, GAMMA)
    arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(arr)


def build_label_index(class_dir: Path) -> dict[str, Path]:
    """
    遞迴掃描 class_dir 底下所有 .txt，建立 {stem: Path} 索引。
    若同 stem 出現多次，取路徑較淺的那個；忽略 classes.txt。
    """
    index: dict[str, Path] = {}
    for p in sorted(class_dir.rglob("*.txt"), key=lambda x: len(x.parts)):
        if p.name.lower() == "classes.txt":
            continue
        index.setdefault(p.stem, p)
    return index


def find_label_by_stem(index: dict[str, Path], stem: str) -> Path | None:
    """
    先用原 stem 找，找不到再試去掉 __low/__high 等變體。
    如有需要可在此加上前綴/後綴規則。
    """
    if stem in index:
        return index[stem]
    if stem.endswith("__low") and stem[:-5] in index:
        return index[stem[:-5]]
    if stem.endswith("__high") and stem[:-6] in index:
        return index[stem[:-6]]
    return None


def main():
    print(">>> RUNNING FILE:", __file__)
    total_imgs = done_imgs = missing_labels = 0

    for split in SPLITS:
        split_src = SOURCE_ROOT / split
        if not split_src.exists():
            print(f"⚠️ 跳過：{split_src} 不存在")
            continue

        out_img_dir = OUTPUT_IMAGES_ROOT / split
        out_lbl_dir = OUTPUT_LABELS_ROOT / split
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        # 逐類別資料夾
        for class_dir in sorted([p for p in split_src.iterdir() if p.is_dir()]):
            cls_name = class_dir.name

            # 為該類別建立一次標註索引（遞迴抓所有 .txt）
            label_index = build_label_index(class_dir)

            # 遞迴抓影像
            for img_path in class_dir.rglob("*"):
                if not img_path.is_file():
                    continue
                if img_path.suffix.lower() not in IMG_EXTS:
                    continue

                total_imgs += 1
                stem = img_path.stem
                new_stem = f"{cls_name}__{stem}{SUFFIX}"
                out_img_path = out_img_dir / f"{new_stem}{img_path.suffix}"
                out_lbl_path = out_lbl_dir / f"{new_stem}.txt"

                # 影像處理
                try:
                    with Image.open(img_path) as im:
                        im = im.convert("RGB")
                        low = make_low_image(im)
                        low.save(out_img_path)
                    done_imgs += 1
                except Exception as e:
                    print(f"❌ 影像處理失敗: {img_path} -> {e}")
                    continue

                # 用索引找標註
                lbl_src = find_label_by_stem(label_index, stem)
                if lbl_src is not None and lbl_src.exists():
                    if PRINT_MATCH:
                        print(f"✅ 標註命中：{cls_name}/{stem}.txt  <-  {lbl_src}")
                    try:
                        shutil.copyfile(lbl_src, out_lbl_path)
                    except Exception as e:
                        print(f"❌ 標註複製失敗: {lbl_src} -> {e}")
                else:
                    missing_labels += 1
                    # 減少 test 無標註的噪音
                    if not (ALLOW_TEST_WITHOUT_LABELS and split.lower() == "test"):
                        print(f"⚠️ 找不到標註：{cls_name}/{stem}.txt（已在 {class_dir} 底下遞迴搜尋 *.txt）")

        print(f"✅ Split 完成：{split} | 輸出影像目錄：{out_img_dir} | 輸出標註目錄：{out_lbl_dir}")

    print("-" * 60)
    print(f"總計影像：{total_imgs}，成功輸出：{done_imgs}，缺標註：{missing_labels}")
    print(f"參數：brightness x{BRIGHTNESS_FACTOR}，gamma={GAMMA}，後綴={SUFFIX}")


if __name__ == "__main__":
    main()
