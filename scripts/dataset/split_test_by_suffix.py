# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

import os
import shutil

BASE = "/home/r/Pictures/dataset"   # 改成你的 dataset 路徑

#IMG_SRC = "/home/r/Desktop/train的暫時移動區/有前處理/V2/test"

IMG_SRC = os.path.join(BASE, "images/test")
LBL_SRC = os.path.join(BASE, "labels/test")

SETS = {
    "test_normal": lambda n: "__low" not in n,
    "test_low":    lambda n: "__low.jpg" in n or "__low.png" in n,
    "test_low2":   lambda n: "__low2.jpg" in n or "__low2.png" in n,
}

def ensure(path):
    os.makedirs(path, exist_ok=True)

for split, rule in SETS.items():
    img_dst = os.path.join(BASE, f"images/{split}")
    lbl_dst = os.path.join(BASE, f"labels/{split}")
    ensure(img_dst)
    ensure(lbl_dst)

for fname in os.listdir(IMG_SRC):
    if not fname.lower().endswith((".jpg", ".png", ".jpeg")):
        continue

    for split, rule in SETS.items():
        if rule(fname):
            # image
            shutil.copy(
                os.path.join(IMG_SRC, fname),
                os.path.join(BASE, f"images/{split}", fname)
            )

            # label
            label_name = os.path.splitext(fname)[0] + ".txt"
            lbl_src = os.path.join(LBL_SRC, label_name)
            lbl_dst = os.path.join(BASE, f"labels/{split}", label_name)

            if os.path.exists(lbl_src):
                shutil.copy(lbl_src, lbl_dst)
            else:
                print(f"[WARN] label not found: {label_name}")

            break

print("✅ Split test set completed")
