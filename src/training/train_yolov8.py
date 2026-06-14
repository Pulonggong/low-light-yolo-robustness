#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.


"""
YOLOv8 一鍵訓練腳本（支援三種模式）
mode 選項：
  - finetune : 使用官方預訓練權重 (yolov8n.pt)
  - resume   : 從上次訓練的 best.pt/last.pt 繼續
  - scratch  : 從頭訓練 (yolov8n.yaml)
"""

from ultralytics import YOLO
from pathlib import Path
import argparse, os, sys, textwrap

# ---------- 你的常用預設（改這裡就好） ----------
DEFAULTS = dict(
    model="yolov8n.pt",  # 微調預設
    data="/home/r/Pictures/dataset/dataset.yaml",
    hyp="/home/r/Pictures/dataset/hyp.yaml",
    imgsz=640,
    epochs=100,
    batch=32,
    device=0,
    project="/home/r/Pictures/runs",
    name="exp_low",
    workers=8,
    seed=0,
)
# ------------------------------------------------


def parse_args():
    p = argparse.ArgumentParser(
        description="Train YOLOv8 with dataset/hyp settings.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog=textwrap.dedent("""\
            Examples:
              python train_yolo.py --mode finetune
              python train_yolo.py --mode resume --name exp_low
              python train_yolo.py --mode scratch --epochs 200
        """)
    )
    p.add_argument("--mode", default="finetune", choices=["finetune", "resume", "scratch"],
                   help="選擇訓練模式：finetune(預訓練)、resume(續訓練)、scratch(從零)")
    p.add_argument("--model", default=DEFAULTS["model"])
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


def main():
    args = parse_args()

    print(">>> Mode   :", args.mode)
    print(">>> Model  :", args.model)
    print(">>> Data   :", args.data)
    print(">>> Hyp    :", args.hyp)
    print(">>> imgsz/batch/epochs:", args.imgsz, args.batch, args.epochs)
    print(">>> Device :", args.device)
    print(">>> OutDir :", f"{args.project}/detect/{args.name}")

    # === 模式切換 ===
    if args.mode == "finetune":
        model_path = args.model  # e.g. yolov8n.pt
    elif args.mode == "scratch":
        model_path = args.model.replace(".pt", ".yaml")  # e.g. yolov8n.yaml
    elif args.mode == "resume":
        model_path = Path(args.project) / "detect" / args.name / "weights" / "last.pt"
        if not model_path.exists():
            print(f"⚠️ 找不到續訓模型：{model_path}")
            return
    else:
        raise ValueError(f"Unknown mode: {args.mode}")

    model = YOLO(str(model_path))

    # === 開始訓練 ===
    results = model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=4,
        device=args.device,
        project=args.project,
        name=args.name,
        workers=args.workers,
        seed=args.seed,
        cfg=args.hyp,
        resume=(args.mode == "resume"),
    )

    # === 輸出結果 ===
    save_dir = Path(getattr(results, "save_dir", model.trainer.save_dir))
    best = save_dir / "weights" / "best.pt"
    last = save_dir / "weights" / "last.pt"
    args_yaml = save_dir / "args.yaml"

    print("\n=================  訓 練 結 果  =================")
    print(f"Run dir  : {save_dir}")
    print(f"best.pt  : {best}{' ✅' if best.exists() else ''}")
    print(f"last.pt  : {last}{' ✅' if last.exists() else ''}")
    print(f"args.yaml: {args_yaml}{' ✅' if args_yaml.exists() else ''}")
    print("================================================\n")


if __name__ == "__main__":
    main()
