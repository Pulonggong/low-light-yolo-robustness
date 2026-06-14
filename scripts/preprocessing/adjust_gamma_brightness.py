# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from PIL import Image, ImageEnhance
from pathlib import Path
import numpy as np

# === 設定區 ===
input_folder = Path("/home/r/Pictures/dataset/images/test/Bear")         # 原始圖片資料夾
output_folder = Path("/home/r/Pictures/dataset/images/test/Bear_dark")   # 輸出資料夾
brightness_factor = 0.5   # 越小越暗，1.0 = 不變
gamma = 1.8               # >1 會讓暗部更暗，通常 1.6~2.2 模擬低照度效果不錯

# === 建立輸出資料夾 ===
output_folder.mkdir(parents=True, exist_ok=True)

# === 開始批次處理 ===
for img_path in input_folder.glob("*.*"):
    if img_path.suffix.lower() not in [".jpg", ".jpeg", ".png"]:
        continue

    # 開啟圖片
    img = Image.open(img_path).convert("RGB")

    # --- Step 1: 調整亮度 ---
    enhancer = ImageEnhance.Brightness(img)
    img_bright = enhancer.enhance(brightness_factor)

    # --- Step 2: Gamma 校正 ---
    img_np = np.asarray(img_bright, dtype=np.float32) / 255.0      # 轉 numpy 陣列並正規化
    img_gamma = np.power(img_np, gamma)                            # 套用 gamma 變換
    img_gamma = np.clip(img_gamma * 255.0, 0, 255).astype(np.uint8) # 還原 0~255
    img_final = Image.fromarray(img_gamma)

    # 儲存結果
    save_path = output_folder / img_path.name
    img_final.save(save_path)

print(f"✅ 所有圖片已調整亮度 x{brightness_factor} 並套用 γ={gamma} 存入：{output_folder}")
