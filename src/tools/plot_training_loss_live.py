# NOTE: This file was reorganized from the original thesis working folder.
# Some local paths may still need to be updated before execution.

import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import clear_output
import time

path = "/home/r/Pictures/runs/exp_low10/results.csv"

while True:
    try:
        df = pd.read_csv(path)
        clear_output(wait=True)
        plt.figure(figsize=(8,5))
        plt.plot(df["epoch"], df["box_loss"], label="box_loss")
        plt.plot(df["epoch"], df["cls_loss"], label="cls_loss")
        plt.plot(df["epoch"], df["dfl_loss"], label="dfl_loss")
        plt.xlabel("epoch")
        plt.ylabel("loss")
        plt.legend()
        plt.title("YOLOv8 Training Loss Curve")
        plt.show()
        time.sleep(5)
    except Exception as e:
        print("Waiting for data...", e)
        time.sleep(5)
