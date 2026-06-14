# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

import os
import cv2
import numpy as np
from tqdm import tqdm




# =========================
# 參數設定區
# =========================

# 判斷「夜間」的亮度閾值（0~255）


# NAFNet-lite 相關參數
DENOISE_STRENGTH = 2        # 去噪強度（越高越強，5~15 較合理）
CLAHE_CLIPLIMIT = 1.0       # 對比度限制（避免過爆）
CLAHE_TILEGRID = (16, 16)     # CLAHE tile 大小

# GSAD-lite 相關參數
DAY_GAMMA = 0.85             # <1 代表提亮（0.6~0.8 比較像白天）
DAY_BRIGHT_ALPHA = 1.05      # 對比（1.0~1.3）
DAY_BRIGHT_BETA = 5        # 整體亮度偏移（-30~+30）
DAY_SAT_SCALE = 1.0         # 飽和度（1.0~1.3）

# 支援的圖片副檔名
IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


# =========================
# 工具函式
# =========================

def is_image_file(filename: str) -> bool:
    ext = os.path.splitext(filename)[1].lower()
    return ext in IMG_EXTS


def to_gray(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def compute_mean_luminance(img: np.ndarray) -> float:
    gray = to_gray(img)
    return float(gray.mean())


# =========================
# (1) illumination clustering：判斷是否夜間
# =========================

def compute_dark_percentile(img, q=20):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[..., 2]
    return float(np.percentile(v, q))

def is_low_light(img, threshold=35, q=20):
    p = compute_dark_percentile(img, q=q)
    return p < threshold


# =========================
# (2) NAFNet-lite：低光修復（去噪 + CLAHE + 可選銳化）
# =========================

def nafnet_lite_enhance(img: np.ndarray) -> np.ndarray:
    denoised = cv2.fastNlMeansDenoisingColored(
        img, None,
        h=DENOISE_STRENGTH,
        hColor=DENOISE_STRENGTH,
        templateWindowSize=7,
        searchWindowSize=21
    )

    lab = cv2.cvtColor(denoised, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)

    clahe = cv2.createCLAHE(clipLimit=CLAHE_CLIPLIMIT, tileGridSize=CLAHE_TILEGRID)
    l_clahe = clahe.apply(l)

    enhanced = cv2.cvtColor(cv2.merge((l_clahe, a, b)), cv2.COLOR_LAB2BGR)

    # --- 可選：很輕微銳化（不想要就直接 return enhanced）
    blurred = cv2.GaussianBlur(enhanced, (0, 0), sigmaX=1.0)
    sharp = cv2.addWeighted(enhanced, 1.1, blurred, -0.1, 0)

    return sharp


# =========================
# (3) GSAD-lite：Night → Day 重照明
# =========================

def apply_gamma(img: np.ndarray, gamma: float) -> np.ndarray:
    """
    gamma < 1 → 提亮； gamma > 1 → 壓暗
    （標準 gamma 寫法）
    """
    # 建立查表：input_norm^gamma * 255
    table = np.array([(i / 255.0) ** gamma * 255.0 for i in range(256)], dtype="uint8")
    return cv2.LUT(img, table)


def gsad_lite_night2day(img: np.ndarray) -> np.ndarray:
    """
    簡化版 GSAD：
    1. gamma 提亮
    2. 調整對比與亮度（alpha, beta）
    3. 增加一點飽和度（讓畫面比較“日間感”）
    """

    # 1) gamma 提亮
    gamma_corrected = apply_gamma(img, DAY_GAMMA)

    # 2) 對比 + 亮度
    bright = cv2.convertScaleAbs(gamma_corrected, alpha=DAY_BRIGHT_ALPHA, beta=DAY_BRIGHT_BETA)

    # 3) 增加飽和度
    hsv = cv2.cvtColor(bright, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    s = np.clip(s.astype(np.float32) * DAY_SAT_SCALE, 0, 255).astype(np.uint8)
    hsv_day = cv2.merge((h, s, v))
    day_img = cv2.cvtColor(hsv_day, cv2.COLOR_HSV2BGR)

    return day_img


# =========================
# 整體前處理 pipeline
# =========================

def preprocess_image(img: np.ndarray) -> np.ndarray:
    # 0. 防呆
    if img is None:
        return None

    # 1. 低光判斷（控制點）
    if is_low_light(img, threshold=35, q=20):
        # 2. 低光才做處理
        enhanced = nafnet_lite_enhance(img)
        day_style = gsad_lite_night2day(enhanced)
        return day_style
    else:
        # 3. 非低光 → 原圖
        return img


# =========================
# 批次處理整個資料夾
# =========================

def ensure_dir(path: str):
    if not os.path.exists(path):
        os.makedirs(path)


def process_folder(input_dir: str, output_dir: str):
    """
    對 input_dir 裡所有圖片做前處理，輸出到 output_dir。
    子資料夾結構會被一併保留。
    """
    input_dir = os.path.abspath(input_dir)
    output_dir = os.path.abspath(output_dir)

    img_paths = []
    for root, _, files in os.walk(input_dir):
        for f in files:
            if is_image_file(f):
                img_paths.append(os.path.join(root, f))

    print(f"找到 {len(img_paths)} 張圖片，開始前處理...")

    for in_path in tqdm(img_paths):
        # 計算對應輸出路徑
        rel_path = os.path.relpath(in_path, input_dir)
        out_path = os.path.join(output_dir, rel_path)

        out_dir = os.path.dirname(out_path)
        ensure_dir(out_dir)

        img = cv2.imread(in_path)
        if img is None:
            print(f"[警告] 無法讀取圖片：{in_path}")
            continue

        img_out = preprocess_image(img)
        if img_out is None:
            print(f"[警告] 前處理失敗：{in_path}")
            continue

        cv2.imwrite(out_path, img_out)

    print("前處理完成 ✅")


# =========================
# 主程式入口
# =========================

if __name__ == "__main__":
    # 這裡改成你的路徑
    INPUT_DIR = "/home/r/Desktop/intput"   # TODO: 換成你原始圖資料夾
    OUTPUT_DIR = "/home/r/Desktop/output" # TODO: 換成你要輸出的資料夾

    process_folder(INPUT_DIR, OUTPUT_DIR)