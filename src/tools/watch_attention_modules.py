#!/usr/bin/env python3
# -*- coding: utf-8 -*-

# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.


from ultralytics import YOLO
import torch
import argparse
from collections import defaultdict

ATTN_NAMES = ("SimAM", "CoordAtt", "SimSPPF")  # 要監看的模組類名


def parse_args():
    p = argparse.ArgumentParser("Watch attention modules during YOLOv8 training")
    p.add_argument("--model", required=True, help="模型 YAML 或 .pt")
    p.add_argument("--data",  required=True, help="dataset.yaml")
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--batch",  type=int, default=-1)
    p.add_argument("--device", default="0")
    p.add_argument("--project", default=None)
    p.add_argument("--name", default="exp_attn_watch")
    p.add_argument("--print_first_n", type=int, default=3, help="每層前幾次 forward 要印")
    return p.parse_args()


def make_callbacks(model, print_first_n=3):
    hooks = []
    call_counts = defaultdict(int)

    # 先找出所有注意力模組的名稱，後面用來彙整與過濾參數
    attn_module_names = [n for n, m in model.model.named_modules()
                         if m.__class__.__name__ in ATTN_NAMES]
    attn_prefixes = tuple(n + "." for n in attn_module_names)

    def fw_hook(name):
        def _hook(_m, _inp, out):
            call_counts[name] += 1
            if call_counts[name] <= print_first_n:
                t = out if isinstance(out, torch.Tensor) else out[0]
                # 以防 AMP / half 精度，轉成 float 做統計
                with torch.no_grad():
                    t_f = t.float()
                    mean = float(torch.nan_to_num(t_f.mean()).item())
                    std  = float(torch.nan_to_num(t_f.std()).item())
                    print(f"[FWD] {name:<16s} shape={tuple(t.shape)} mean={mean:.4f} std={std:.4f}")
        return _hook

    # ===== Ultralytics callbacks =====
    def on_train_start(trainer):
        print(">> Registering forward hooks on attention modules...")
        for name, m in model.model.named_modules():
            if m.__class__.__name__ in ATTN_NAMES:
                h = m.register_forward_hook(fw_hook(name))
                hooks.append(h)
                print(f"   - hook: {name} ({m.__class__.__name__})")
        # 🚫 不要在這裡做任何 predict()/val()/dummy forward
        # 以免破壞訓練的計算圖或狀態

    def on_fit_epoch_end(trainer):
        print("\n=== Epoch end: attention summary ===")
        # 檢查注意力相關參數是否拿到梯度
        for pname, p in model.model.named_parameters():
            if pname.startswith(attn_prefixes):
                print(f"[GRAD] {pname:<60s} requires_grad={p.requires_grad} has_grad={p.grad is not None}")
        # 各層 forward 次數
        for n in attn_module_names:
            print(f"[CALL] {n:<60s} forward_calls={call_counts[n]}")
            call_counts[n] = 0  # 下一個 epoch 重新累計
        print("====================================\n")

    def on_train_end(trainer):
        for h in hooks:
            h.remove()
        print(">> Hooks removed. Done.")

    # 綁到模型（v8.3.x 正確用法）
    model.add_callback("on_train_start", on_train_start)
    model.add_callback("on_fit_epoch_end", on_fit_epoch_end)
    model.add_callback("on_train_end", on_train_end)


def main():
    args = parse_args()
    model = YOLO(args.model)

    # 註冊 callbacks（不要把 callbacks= 傳進 train）
    make_callbacks(model, print_first_n=args.print_first_n)

    # 正常開訓
    model.train(
        data=args.data,
        imgsz=args.imgsz,
        epochs=args.epochs,
        batch=args.batch,
        device=args.device,
        project=args.project,
        name=args.name,
        # 建議先穩定一點再開 AMP / 大 batch
        # amp=False, workers=4
    )


if __name__ == "__main__":
    main()
