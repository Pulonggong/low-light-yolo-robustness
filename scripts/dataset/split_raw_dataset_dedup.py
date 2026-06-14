# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from pathlib import Path
import random
import shutil
import hashlib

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

def is_image(p: Path) -> bool:
    return p.is_file() and p.suffix.lower() in IMG_EXTS

def sha256_file(p: Path, chunk_size: int = 1024 * 1024) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        while True:
            b = f.read(chunk_size)
            if not b:
                break
            h.update(b)
    return h.hexdigest()

def collect_images(cls: str):
    """收集 train+test 的圖片（支援多副檔名）"""
    imgs = []
    for split in ["train", "test"]:
        d = SRC_ROOT / split / cls
        if not d.exists():
            continue
        for p in d.iterdir():
            if is_image(p):
                imgs.append(p)
    return imgs

def dedup_by_hash(imgs):
    """
    用內容 hash 去重：
    - 同 hash 只保留一個 path
    - 優先保留來源在 .../train/... 的那個（比較符合直覺）
    """
    kept = {}
    dup_count = 0

    for p in imgs:
        hh = sha256_file(p)
        if hh not in kept:
            kept[hh] = p
        else:
            # 優先保留 train 的那個
            old = kept[hh]
            if "/train/" in str(p) and "/train/" not in str(old):
                kept[hh] = p
            dup_count += 1

    return list(kept.values()), dup_count

# ===============================
# 【3】主程式
# ===============================

def main():
    random.seed(SEED)

    print("🔹 收集原始圖片（train + test 合併）並以 hash 去重")

    per_class = {}
    for cls in CLASSES:
        imgs = collect_images(cls)
        before = len(imgs)
        imgs, dup = dedup_by_hash(imgs)
        after = len(imgs)

        per_class[cls] = imgs
        print(f"{cls:>8}: {before} collected → {after} unique  (removed duplicates: {dup})")

    print("\n🔹 開始依類別做 8/1/1 切割（互斥）")

    split_map = {"train": [], "val": [], "test": []}

    for cls, imgs in per_class.items():
        train, val, test = split_list(imgs, RATIOS)
        split_map["train"] += train
        split_map["val"]   += val
        split_map["test"]  += test
        print(f"{cls:>8} → train:{len(train)} val:{len(val)} test:{len(test)}")

    print("\n🔹 總數量（去重後）")
    for k in split_map:
        print(f"{k:>5}: {len(split_map[k])}")

    if DRY_RUN:
        print("\n⚠️ DRY_RUN=True，目前不會搬任何檔案")
        return

    print("\n📦 開始搬檔案（images + labels）")

    for split, imgs in split_map.items():
        for img in imgs:
            cls = img.parent.name  # Bear / Horse ...

            out_img_name = f"{cls}__{img.name}"
            out_lbl_name = f"{cls}__{img.stem}.txt"

            dst_img = OUT_ROOT / "images" / split / out_img_name
            dst_lbl = OUT_ROOT / "labels" / split / out_lbl_name

            transfer(img, dst_img)

            # label: <class>/Label/<stem>.txt
            src_lbl = img.parent / "Label" / f"{img.stem}.txt"
            if src_lbl.exists():
                transfer(src_lbl, dst_lbl)
            else:
                print(f"⚠️ Label missing: {src_lbl}")

    print("\n✅ 切割完成！")

if __name__ == "__main__":
    main()
