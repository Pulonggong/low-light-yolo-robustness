#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.


from ultralytics import YOLO
from pathlib import Path
import argparse, textwrap




DEFAULTS = dict(
    #model="ultralytics/cfg/models/v8/yolov8n.yaml",
    #model="ultralytics/cfg/models/v8/yolov8n_simam_ca.yaml",                                # ← attn 版
    model="ultralytics/cfg/models/v8/yolov8n_coordatt.yaml",

    #data="/home/r/Pictures/dataset/train.yaml",
    data="/home/r/Pictures/dataset/train_DCE.yaml",

    #hyp="/home/r/Pictures/dataset/hyp.yaml",
    hyp="/home/r/Pictures/dataset/hyp_sleep.yaml",
    imgsz=640, 
    epochs=1500, 
    batch=32,
    device="0", project="/home/r/Pictures/runs",
    #name="exp_low_attn", 
    name="新增CA_更晚早停",
    workers=8, 
    seed=0,
)

ATTN_NAMES = ("SimAM", "CoordAtt", "SimSPPF")

def parse_args():
    p = argparse.ArgumentParser(
        description="Train YOLOv8 (attn variant by default)",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              # 預訓練暖啟 (建議)
              python train_yolo.py --mode finetune --epochs 150
              # 從零開始
              python train_yolo.py --mode scratch
              # 續訓
              python train_yolo.py --mode resume --name exp_low_attn
        """)
    )
    p.add_argument("--mode", default="finetune", choices=["finetune","resume","scratch"])
    p.add_argument("--model", default=DEFAULTS["model"], help=".yaml(建議) 或 .pt")
    p.add_argument("--data",  default=DEFAULTS["data"])
    p.add_argument("--hyp",   default=DEFAULTS["hyp"])
    p.add_argument("--imgsz", type=int, default=DEFAULTS["imgsz"])
    p.add_argument("--epochs", type=int, default=DEFAULTS["epochs"])
    p.add_argument("--batch",  type=int, default=DEFAULTS["batch"])
    p.add_argument("--device", default=str(DEFAULTS["device"]))
    p.add_argument("--project", default=DEFAULTS["project"])
    p.add_argument("--name",    default=DEFAULTS["name"])
    p.add_argument("--workers", type=int, default=DEFAULTS["workers"])
    p.add_argument("--seed",    type=int, default=DEFAULTS["seed"])
    return p.parse_args()

def print_attn_modules(model: YOLO):
    found = [(n, m.__class__.__name__) for n, m in model.model.named_modules()
             if m.__class__.__name__ in ATTN_NAMES]
    if not found:
        print("🔍 未偵測到 SimAM/CoordAtt/SimSPPF（請確認 YAML）")
    else:
        print("🔍 偵測到的注意力模組：")
        for n, cls in found:
            print(f"   - {n} ({cls})")

def main():
    args = parse_args()

    # === 續訓處理 ===
    if args.mode == "resume":
        model_path = Path(args.project)/"detect"/args.name/"weights"/"last.pt"
        if not model_path.exists():
            print(f"⚠️ 找不到續訓模型：{model_path}")
            return
        init_path = str(model_path)
        extra = {}  # resume 交給 Ultralytics
    else:
        init_path = args.model
        # finetune: YAML -> pretrained=True（會做相容層暖啟）; scratch: YAML -> pretrained=False
        extra = {}
        if init_path.endswith(".yaml"):
            extra["pretrained"] = (args.mode == "finetune")
        else:
            # 若給 .pt，finetune 可；scratch 時仍強制不載入預訓練
            extra["pretrained"] = (args.mode == "finetune")

    print(">>> Mode   :", args.mode)
    print(">>> Model  :", init_path)
    print(">>> Data   :", args.data)
    print(">>> Hyp    :", args.hyp)
    print(">>> imgsz/batch/epochs:", args.imgsz, args.batch, args.epochs)
    print(">>> Device :", args.device)
    print(">>> OutDir :", f"{args.project}/detect/{args.name}")

    model = YOLO(init_path)
    print_attn_modules(model)  # ← 開訓前確認真的有掛到注意力模組

    results = model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,  # 👈 強制指定 batch=8，不啟動 AutoBatch,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        seed=args.seed,
        cfg=args.hyp,
        resume=(args.mode=="resume"),
        **extra
    )

    save_dir = Path(getattr(results, "save_dir", model.trainer.save_dir))
    print("\n=================  訓 練 結 果  =================")
    print(f"Run dir  : {save_dir}")
    print(f"best.pt  : {save_dir/'weights'/'best.pt'}")
    print(f"last.pt  : {save_dir/'weights'/'last.pt'}")
    print(f"args.yaml: {save_dir/'args.yaml'}")
    print("================================================\n")

if __name__ == "__main__":
    main()
