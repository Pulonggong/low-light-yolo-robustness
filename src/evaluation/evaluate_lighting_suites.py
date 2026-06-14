# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

from ultralytics import YOLO
from pathlib import Path
import datetime, os
import pandas as pd
import matplotlib.pyplot as plt

# ========= 基本設定 =========

models = [
    {"path": "yolov8n.pt", "suite": "raw"},
    {"path": "/home/r/Desktop/訓練完的結果/9調整過資料集比例加低光圖片再訓練接近接近optimizer的hyp/接近optimizer的hyp_baseline調整資料集比例/weights/best.pt", "suite": "raw"},
    {"path": "/home/r/Desktop/訓練完的結果/9調整過資料集比例加低光圖片再訓練接近接近optimizer的hyp/接近optimizer的hyp_baseline調整資料集比例/weights/best.pt", "suite": "dce"},
    {"path": "/home/r/Desktop/訓練完的結果/10比起9新增了DCE處理過得圖片訓練/接近optimizer的hyp_baseline調整資料集比例多了DCE/weights/best.pt", "suite": "dce"},
    #{"path": "/home/r/Desktop/訓練完的結果/11比起10新增了CA/V1新增CA/weights/best.pt", "suite": "dce"},
    {"path": "/home/r/Desktop/訓練完的結果/11比起10新增了CA/V2新增CA_更晚早停/weights/best.pt", "suite": "dce"},
    #{"path": "/home/r/Desktop/訓練完的結果/1加低光圖片/V1加低光圖片/weights/best.pt", "suite": "dce"},
    #{"path": "yolov8n.pt", "suite": "dce"},   
    #{"path": "/home/r/Desktop/訓練完的結果/4_2baseline沒前處理有低光圖片/V1接近optimizer_auto的hyp_baseline加低光沒前處理/weights/best.pt", "suite": "raw"},
    #{"path": "/home/r/Desktop/訓練完的結果/4_3baseline有前處理有低光圖片/接近optimizer的hyp_baseline加低光有錢處理/weights/best.pt", "suite": "pp"},
]

data_suites = {
    "raw": [
        ("/home/r/Pictures/dataset/yaml/test_nor_low_low2/test_normal.yaml", "normal"),
        ("/home/r/Pictures/dataset/yaml/test_nor_low_low2/test_low.yaml", "low"),
        ("/home/r/Pictures/dataset/yaml/test_nor_low_low2/test_low2.yaml", "low2"),
    ],
    "pp": [
        ("/home/r/Pictures/dataset/yaml/V1preproc_nor_low1_low2/test_pp_normal.yaml", "normal"),
        ("/home/r/Pictures/dataset/yaml/V1preproc_nor_low1_low2/test_pp_low.yaml", "low"),
        ("/home/r/Pictures/dataset/yaml/V1preproc_nor_low1_low2/test_pp_low2.yaml", "low2"),
    ],
    "dce": [
    ("/home/r/Pictures/dataset/yaml/normal_low1_low2_DCE/test_DCE_normal.yaml", "normal"),
    ("/home/r/Pictures/dataset/yaml/normal_low1_low2_DCE/test_DCE_low.yaml", "low"),
    ("/home/r/Pictures/dataset/yaml/normal_low1_low2_DCE/test_DCE_low2.yaml", "low2"),
    ],
}

project_root = "/home/r/Pictures/runs/detect"
os.makedirs(project_root, exist_ok=True)
ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

# ========= 收集容器 =========
rows_overall = []
rows_class = []

# ========= 逐模型、逐亮度測 =========
for m in models:
    model_path = m["path"]
    suite = m["suite"]
    data_paths = data_suites[suite]   # ✅ suite 決定 raw / pp

    mp = Path(model_path)
    # .../<exp_name>/weights/best.pt -> exp_name
    if mp.parent.name == "weights":
        model_name = mp.parent.parent.name
    else:
        model_name = mp.stem

    # ✅ 避免 raw/pp 同名模型混在一起
    model_tag = f"{model_name}__{suite}"

    print(f"\n=== 載入模型: {model_tag} ===")
    model = YOLO(str(model_path))

    for data_yaml, brightness in data_paths:
        print(f"--- 測試 brightness={brightness} | data={data_yaml}")

        metrics = model.val(
            data=data_yaml,
            split="test",
            imgsz=640,
            #conf=0.001, 
            #iou=0.5, # NMS IOU
            device=0,
            project=project_root,
            name=f"{model_tag}_{brightness}_{ts}",
            exist_ok=True
        )

        # ===== 1) Overall metrics =====
        try:
            rd = metrics.results_dict()
        except TypeError:
            rd = metrics.results_dict

        row = {
            "timestamp": ts,
            "model": model_tag,
            "model_base": model_name,
            "suite": suite,
            "brightness": brightness,
            **rd
        }
        for k, v in metrics.speed.items():
            row[f"speed_{k}"] = v
        rows_overall.append(row)

        # ===== 2) Per-class metrics =====
        per_class = metrics.summary()
        for d in per_class:
            rows_class.append({
                "timestamp": ts,
                "model": model_tag,
                "model_base": model_name,
                "suite": suite,
                "brightness": brightness,
                **d
            })

print("\n✅ 所有 val 完成，開始整理報表與畫圖...")

# ========= 匯出總表 =========
df_overall = pd.DataFrame(rows_overall)
out_overall_csv = f"/home/r/Desktop/robust_overall_{ts}.csv"
df_overall.to_csv(out_overall_csv, index=False, encoding="utf-8-sig")

# ========= 匯出各類別表 =========
df_class = pd.DataFrame(rows_class)
out_class_csv = f"/home/r/Desktop/robust_per_class_{ts}.csv"
df_class.to_csv(out_class_csv, index=False, encoding="utf-8-sig")

print("✅ 總表:", out_overall_csv)
print("✅ 各類別表:", out_class_csv)

# ========= 畫圖：總指標 vs 亮度 =========
metric_keys = [
    "metrics/precision(B)",
    "metrics/recall(B)",
    "metrics/mAP50(B)",
    "metrics/mAP50-95(B)",
]

brightness_order = {"normal": 0, "low": 1, "low2": 2}
df_overall["brightness_order"] = df_overall["brightness"].map(brightness_order)
df_overall = df_overall.sort_values(["model", "brightness_order"])

for mk in metric_keys:
    if mk not in df_overall.columns:
        print(f"⚠️ 找不到欄位 {mk}，略過")
        continue

    plt.figure()
    for model_name, g in df_overall.groupby("model"):
        g = g.sort_values("brightness_order")
        plt.plot(g["brightness"], g[mk], marker="o", label=model_name)

    plt.title(mk)
    plt.xlabel("brightness split")
    plt.ylabel(mk)
    plt.legend()
    out_png = f"/home/r/Desktop/plot_{mk.replace('/','_').replace('(','').replace(')','')}_{ts}.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    print("✅ 圖:", out_png)

# ========= Robustness 退化幅度圖（相對 normal 掉多少） =========
base = df_overall[df_overall["brightness"] == "normal"][["model"] + metric_keys].set_index("model")

for mk in metric_keys:
    if mk not in df_overall.columns:
        continue

    df_drop = df_overall[df_overall["brightness"] != "normal"][["model", "brightness", mk]].copy()
    df_drop["drop_vs_normal"] = df_drop.apply(lambda r: r[mk] - base.loc[r["model"], mk], axis=1)

    plt.figure()
    for model_name, g in df_drop.groupby("model"):
        g = g.sort_values("brightness")
        plt.plot(g["brightness"], g["drop_vs_normal"], marker="o", label=model_name)

    plt.title(f"Drop vs normal: {mk}")
    plt.xlabel("brightness split")
    plt.ylabel("drop (low - normal)")
    plt.axhline(0)
    plt.legend()
    out_png = f"/home/r/Desktop/drop_{mk.replace('/','_').replace('(','').replace(')','')}_{ts}.png"
    plt.savefig(out_png, dpi=200, bbox_inches="tight")
    plt.close()
    print("✅ 退化圖:", out_png)

print("\n🎉 報表與圖全部輸出完成！")