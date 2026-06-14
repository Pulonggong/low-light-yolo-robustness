# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from ultralytics import YOLO
from pathlib import Path
import csv, datetime, os

# ========= 基本設定 =========

# 要驗證的模型清單
model_paths = [
    #"/home/r/Desktop/訓練完的結果/V1加低光圖片/weights/best.pt",      # baseline
    #"/home/r/Desktop/訓練完的結果/V3加低光圖片加模組與容量改小加調參/weights/best.pt",  # 注意力模組版
    "yolov8n.pt", 
    #"/home/r/Desktop/訓練完的結果/4_1baseline加前處理/V1baseline沒前處理忘記改資料集參數是4_0/weights/best.pt",
    #"/home/r/Desktop/訓練完的結果/4_1baseline加前處理/V2接近optimizer的hyp_baseline加低光沒錢處理/weights/best.pt",
    #"/home/r/Desktop/訓練完的結果/V4加低光圖片加模組加調參跟改大小/weights/best.pt", 
    #"/home/r/Desktop/訓練完的結果/3加低光圖片CA單模組/V4加低光圖片CA激進調參/weights/best.pt", 
    #"/home/r/Desktop/訓練完的結果/3加低光圖片CA單模組/V5加低光圖片CA激進調參epoch55/weights/best.pt", 
    #"/home/r/Desktop/訓練完的結果/3加低光圖片CA單模組/V6加低光圖片CA激進調參epoch43/weights/best.pt", 
    #"/home/r/Desktop/訓練完的結果/3加低光圖片CA單模組/V7基本對齊baseline設定/weights/best.pt", 
    #"/home/r/Desktop/訓練完的結果/4加前處理/V1單模組/weights/best.pt",
    #"/home/r/Desktop/訓練完的結果/4加前處理/V1前處理單模組/weights/best.pt",
]

data_path = [
    "/home/r/Pictures/dataset/dataset.yaml",
    

]

# YOLO 自動輸出的總根目錄（圖、曲線、confusion matrix 會放這）
project_root = "/home/r/Pictures/runs/detect"   # 你可以改成 /home/r/Pictures/runs 之類的

os.makedirs(project_root, exist_ok=True)

# ========= 針對每個模型依序做 test =========

for model_path in model_paths:
    # 從路徑抓一個好認的名字（資料夾名或檔名）
    mp = Path(model_path)
    # 例如 exp_low11 或 best 之類，如果上層資料夾叫 exp_xxx，優先用那個
    model_name = mp.parent.parent.name if mp.parent.parent.name else mp.stem

    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

    # TXT / CSV 輸出位置（在桌面，每個模型各一組）
    txt_out = Path(f"/home/r/Desktop/{model_name}_test_result_{ts}.txt")
    csv_out = Path(f"/home/r/Desktop/{model_name}_test_per_class_{ts}.csv")

    print(f"\n=== 開始測試模型: {model_name} ===")
    print(f"模型路徑: {model_path}")

    # 建立 YOLO 模型
    model = YOLO(str(model_path))

    # === 驗證 (test split) ===
    metrics = model.val(
        data=data_path,
        split="test",
        imgsz=640,
        device=0,
        project=project_root,                # 強制 YOLO 把 runs 放到這裡
        name=f"{model_name}_test_{ts}",     # 子資料夾名稱
        exist_ok=True
    )

    print("YOLO val 圖片/曲線輸出目錄:", metrics.save_dir)

    # === 總指標寫到 TXT ===
    try:
        rd = metrics.results_dict()
    except TypeError:
        rd = metrics.results_dict  # 某些版本是屬性

    with open(txt_out, "w", encoding="utf-8") as f:
        f.write(f"=== YOLOv8 測試結果 ({model_name}, test split) ===\n")
        for k, v in rd.items():
            f.write(f"{k}: {v}\n")
        f.write("\n=== Speed (ms per image) ===\n")
        for k, v in metrics.speed.items():
            f.write(f"{k}: {v}\n")

    print(f"✅ 總指標已輸出：{txt_out}")

    # === 各類別成績寫到 CSV ===
    per_class = metrics.summary()  # list[dict]，含 P/R/mAP50/mAP50-95 等

    if per_class:
        keys = list(per_class[0].keys())
        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in per_class:
                w.writerow(row)
        print(f"✅ 各類別成績已輸出：{csv_out}")
    else:
        print("⚠️ 本次驗證沒有 per-class 統計（可能因為沒有標註或 split 不含資料）")

print("\n🎉 所有模型測試完成！")
