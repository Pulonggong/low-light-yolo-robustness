# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from pathlib import Path
import yaml
import pandas as pd

models = [
    {
        "name": "M0_yolov8n_pretrained",
        "path": "yolov8n.pt",
        "suite": "raw",
    },
    {
        "name": "M1_low_light_retrained_raw_eval",
        "path": "/home/r/Desktop/訓練完的結果/9調整過資料集比例加低光圖片再訓練接近接近optimizer的hyp/接近optimizer的hyp_baseline調整資料集比例/weights/best.pt",
        "suite": "raw",
    },
    {
        "name": "M1_low_light_retrained_dce_eval",
        "path": "/home/r/Desktop/訓練完的結果/9調整過資料集比例加低光圖片再訓練接近接近optimizer的hyp/接近optimizer的hyp_baseline調整資料集比例/weights/best.pt",
        "suite": "dce",
    },
    {
        "name": "M2_dce_data_trained",
        "path": "/home/r/Desktop/訓練完的結果/10比起9新增了DCE處理過得圖片訓練/接近optimizer的hyp_baseline調整資料集比例多了DCE/weights/best.pt",
        "suite": "dce",
    },
    {
        "name": "M3_coordatt_dce_trained",
        "path": "/home/r/Desktop/訓練完的結果/11比起10新增了CA/V2新增CA_更晚早停/weights/best.pt",
        "suite": "dce",
    },
]

rows = []

for item in models:
    pt_path = Path(item["path"]).expanduser()

    # yolov8n.pt 是官方預訓練權重，不是你自己的訓練資料夾
    if pt_path.name == "yolov8n.pt":
        rows.append({
            "Model": item["name"],
            "Suite": item["suite"],
            "Image size": "N/A",
            "Batch size": "N/A",
            "Epochs setting": "N/A",
            "Actual epochs": "N/A",
            "Optimizer": "N/A",
            "Learning rate": "N/A",
            "Weight decay": "N/A",
            "Note": "Official pretrained weight; training setting not generated in local run.",
        })
        continue

    # best.pt -> weights -> run directory
    run_dir = pt_path.parent.parent
    args_path = run_dir / "args.yaml"
    results_path = run_dir / "results.csv"

    if not args_path.exists():
        rows.append({
            "Model": item["name"],
            "Suite": item["suite"],
            "Image size": "Not found",
            "Batch size": "Not found",
            "Epochs setting": "Not found",
            "Actual epochs": "Not found",
            "Optimizer": "Not found",
            "Learning rate": "Not found",
            "Weight decay": "Not found",
            "Note": f"args.yaml not found in {run_dir}",
        })
        continue

    with open(args_path, "r", encoding="utf-8") as f:
        args = yaml.safe_load(f)

    actual_epochs = "Unknown"
    if results_path.exists():
        try:
            df = pd.read_csv(results_path)
            actual_epochs = len(df)
        except Exception:
            actual_epochs = "Failed to read results.csv"

    rows.append({
        "Model": item["name"],
        "Suite": item["suite"],
        "Image size": args.get("imgsz", "N/A"),
        "Batch size": args.get("batch", "N/A"),
        "Epochs setting": args.get("epochs", "N/A"),
        "Actual epochs": actual_epochs,
        "Optimizer": args.get("optimizer", "N/A"),
        "Learning rate": args.get("lr0", "N/A"),
        "Weight decay": args.get("weight_decay", "N/A"),
        "Note": str(run_dir),
    })

df = pd.DataFrame(rows)

print(df.to_string(index=False))

df.to_csv("training_settings_summary.csv", index=False, encoding="utf-8-sig")
print("\nSaved to training_settings_summary.csv")