# Reproducibility Notes

This repository is a cleaned portfolio version of thesis research scripts. The original scripts were developed in a local environment and contain some absolute paths.

## Before Running

1. Prepare a YOLO-format dataset with `images/` and `labels/` folders.
2. Update dataset paths in the scripts or pass paths through command-line arguments where supported.
3. Download official YOLO weights such as `yolov8n.pt` from Ultralytics. Model weights are intentionally excluded from this repository.
4. Put only selected result figures/tables in `results/` and sample images in `assets/`.

## Recommended Cleanup Before Public GitHub Upload

- Replace hardcoded `/home/r/...` paths with argparse parameters.
- Add a small sample dataset or sample images if copyright/privacy permits.
- Add result charts such as mAP comparison, robustness curve, and FPS comparison.
- Add screenshots of detection results under normal vs low-light conditions.
- Avoid uploading full datasets, trained weights, or local run folders.

## Attention-Module Experiments

The custom modules are included in `src/models/attention_modules.py`, and model YAML files are included under `configs/`.

If using Ultralytics YOLO with custom modules, additional registration inside the Ultralytics package may be required. The original working folder contained a modified `tasks.py` backup, but a full vendor source file was not included in this cleaned portfolio version. For a public repo, it is better to document the required patch or provide a minimal diff instead of committing a full copy of vendor code.
