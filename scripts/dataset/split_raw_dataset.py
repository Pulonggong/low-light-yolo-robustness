# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from pathlib import Path
import random
import shutil

# ===============================
# 【1】你需要改的設定區
# ===============================

SRC_ROOT = Path("/home/r/Desktop/要訓練跟測試的")
OUT_ROOT = Path("/home/r/Desktop/切割")

CLASSES = ["Bear", "Horse", "Sheep", "Zebra", "Elephant", "Giraffe"]
RATIOS = (0.8, 0.1, 0.1)   # train / val / test
SEED = 42

MODE = "copy"   # copy / move
DRY_RUN = False

IMG_EXTS = {".jpg", ".jpeg", ".png"}

# ===============================
# 【2】工具函式
# ===============================

def ensure_dir(p: Path):
    p.mkdir(parents=True, exist_ok=True)

def transfer(src: Path, dst: Path):
    ensure_dir(dst.parent)
    if dst.exists():
        return
    if MODE == "copy":
        shutil.copy2(src, dst)
    elif MODE == "move":
        shutil.move(str(src), str(dst))
    else:
        raise ValueError("MODE must be 'copy' or 'move'")

def split_list(items, ratios):
    r_train, r_val, r_test = ratios
    random.shuffle(items)

    n = len(items)
    n_train = int(n * r_train)
    n_val   = int(n * r_val)

    train = items[:n_train]
    val   = items[n_train:n_train + n_val]
    test  = items[n_train + n_val:]

    return train, val, test

# ===============================
# 【3】主程式
# ===============================

def main():
    random.seed(SEED)

    print("🔹 收集原始圖片（train + test 合併）")

    per_class = {}
    for cls in CLASSES:
        imgs = []
        imgs += list((SRC_ROOT / "train" / cls).glob("*.jpg"))
        imgs += list((SRC_ROOT / "test"  / cls).glob("*.jpg"))
        per_class[cls] = imgs
        print(f"{cls:>8}: {len(imgs)} images")

    print("\n🔹 開始依類別做 8/1/1 切割")

    split_map = {"train": [], "val": [], "test": []}

    for cls, imgs in per_class.items():
        train, val, test = split_list(imgs, RATIOS)
        split_map["train"] += train
        split_map["val"]   += val
        split_map["test"]  += test
        print(f"{cls:>8} → train:{len(train)} val:{len(val)} test:{len(test)}")

    print("\n🔹 總數量")
    for k in split_map:
        print(f"{k:>5}: {len(split_map[k])}")

    if DRY_RUN:
        print("\n⚠️ DRY_RUN=True，目前不會搬任何檔案")
        return

    print("\n📦 開始搬檔案（images + labels）")

    for split, imgs in split_map.items():
        for img in imgs:
            cls = img.parent.name  # Bear / Horse ...

            # ✅ 不保留 class：檔名加前綴避免撞名
            out_img_name = f"{cls}__{img.name}"
            out_lbl_name = f"{cls}__{img.stem}.txt"

            dst_img = OUT_ROOT / "images" / split / out_img_name
            dst_lbl = OUT_ROOT / "labels" / split / out_lbl_name

            # 搬圖片
            transfer(img, dst_img)

            # ✅ label 在每個 class 裡的 Label/ 資料夾
            src_lbl = img.parent / "Label" / f"{img.stem}.txt"

            if src_lbl.exists():
                transfer(src_lbl, dst_lbl)
            else:
                print(f"⚠️ Label missing: {src_lbl}")

    print("\n✅ 切割完成！")

if __name__ == "__main__":
    main()
