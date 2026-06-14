# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from ultralytics import YOLO
from pathlib import Path
import csv, datetime

# === 模型路徑（可放多個） ===
model_paths = [
    "/home/r/Pictures/runs/exp_low11/weights/best.pt",        # baseline
    "/home/r/Pictures/runs/exp_low_attn2/weights/best.pt",    # 注意力模組版
]

data_path  = "/home/r/Pictures/dataset/dataset.yaml"
ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

for model_path in model_paths:
    tag = Path(model_path).parent.parent.name  # 自動取 exp_low11 / exp_low_attn2
    txt_out = Path(f"/home/r/Desktop/{tag}_test_result_{ts}.txt")
    csv_out = Path(f"/home/r/Desktop/{tag}_test_per_class_{ts}.csv")

    print(f"\n🚀 開始測試：{tag}\n")

    # === 驗證 ===
    model = YOLO(model_path)
    metrics = model.val(data=data_path, split="test", imgsz=640, device=0)

    # === 總指標寫到 TXT ===
    try:
        rd = metrics.results_dict()
    except TypeError:
        rd = metrics.results_dict

    with open(txt_out, "w", encoding="utf-8") as f:
        f.write(f"=== YOLOv8 測試結果 ({tag}, test split) ===\n")
        for k, v in rd.items():
            f.write(f"{k}: {v}\n")
        f.write("\n=== Speed (ms per image) ===\n")
        for k, v in metrics.speed.items():
            f.write(f"{k}: {v}\n")
    print(f"✅ 總指標已輸出：{txt_out}")

    # === 各類別成績寫到 CSV ===
    per_class = metrics.summary()
    if per_class:
        keys = list(per_class[0].keys())
        with open(csv_out, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for row in per_class:
                w.writerow(row)
        print(f"✅ 各類別成績已輸出：{csv_out}")
    else:
        print("⚠️ 沒有 per-class 統計（可能是 test split 沒資料）")
