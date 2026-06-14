# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from ultralytics import YOLO
from pathlib import Path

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

print("=" * 100)
print(f"{'Name':35s} {'Suite':8s} {'Params':15s} {'Params(M)':10s} {'Path'}")
print("=" * 100)

for item in models:
    name = item["name"]
    path = item["path"]
    suite = item["suite"]

    try:
        model = YOLO(path)
        total_params = sum(p.numel() for p in model.model.parameters())
        trainable_params = sum(p.numel() for p in model.model.parameters() if p.requires_grad)

        print(
            f"{name:35s} "
            f"{suite:8s} "
            f"{total_params:15,d} "
            f"{total_params / 1e6:10.3f} "
            f"{path}"
        )

        # 如果你想看 Ultralytics 自己的 summary，也可以開這行
        # model.info(verbose=True)

    except Exception as e:
        print(f"[ERROR] {name} failed to load.")
        print(f"Path: {path}")
        print(f"Reason: {e}")
        print("-" * 100)