# Low-Light YOLO Object Detection Robustness Evaluation

This repository contains research scripts from a master's thesis project on **YOLO-based object detection under low-light and backlight conditions**.

The project focuses on building a computer-vision evaluation pipeline for dataset preparation, low-light image preprocessing, YOLO training, attention-module experiments, and model performance evaluation.

## Project Positioning

This is not only a YOLO training repository. The core idea is to evaluate object-detection robustness under different illumination conditions.

The workflow includes:

1. Preparing and splitting image datasets
2. Converting pixel-coordinate annotations to YOLO format
3. Generating or enhancing low-light images
4. Training YOLO baseline and attention-enhanced variants
5. Evaluating models across raw, low-light, and enhanced image suites
6. Summarizing training settings and performance results

## Repository Structure

```text
configs/                  Training summaries and YOLO model config files
scripts/
  dataset/                Dataset splitting utilities
  preprocessing/          Low-light and brightness adjustment scripts
  labels/                 Annotation conversion and visualization scripts
src/
  models/                 Custom attention modules
  training/               YOLO training scripts
  evaluation/             Model evaluation scripts
  tools/                  Utility scripts for checking models and plotting losses
docs/                     Reproducibility and Ultralytics patch notes
assets/                   Place selected sample figures or screenshots here
results/                  Place selected result tables or charts here
weights/                  Placeholder only; model weights are not committed
```

## Main Components

### Dataset Preparation

- `scripts/dataset/split_raw_dataset.py`
- `scripts/dataset/split_raw_dataset_dedup.py`
- `scripts/dataset/split_test_by_suffix.py`

These scripts prepare train/validation/test splits and handle duplicate images when needed.

### Label Conversion

- `scripts/labels/convert_single_folder_to_yolo.py`
- `scripts/labels/convert_multi_folder_to_yolo.py`
- `scripts/labels/draw_boxes_from_pixel_coords.py`

These scripts convert pixel-coordinate bounding boxes into YOLO-format labels and visualize bounding boxes for checking annotation quality.

### Low-Light Preprocessing

- `scripts/preprocessing/lowlight_preprocess.py`
- `scripts/preprocessing/adjust_gamma_brightness.py`
- `scripts/preprocessing/adjust_brightness_more_v2.py`
- `scripts/preprocessing/adjust_brightness_more_v3.py`

These scripts generate or enhance low-light image variants using brightness/gamma adjustment, CLAHE, denoising, and HSV-based luminance processing.

### Training and Attention Experiments

- `src/training/train_yolov8.py`
- `src/training/train_attention_yolov8.py`
- `src/models/attention_modules.py`
- `configs/yolov8n_coordatt.yaml`
- `configs/yolov8n_simam_ca.yaml`

The attention experiments include custom modules such as `SimAM`, `CoordAtt`, and `SimSPPF`.

### Evaluation and Analysis

- `src/evaluation/evaluate_model.py`
- `src/evaluation/evaluate_lighting_suites.py`
- `src/evaluation/evaluate_attention_models.py`
- `src/tools/check_model_params.py`
- `src/tools/plot_training_loss_live.py`

These scripts evaluate YOLO models, compare model variants, inspect parameter counts, and summarize training settings.

## Installation

```bash
pip install -r requirements.txt
```

The scripts were originally developed on Linux with Ultralytics YOLO, PyTorch, OpenCV, Pandas, and Matplotlib.

## Usage Notes

The original research scripts used local absolute paths such as `/home/r/...`. Before running them, update dataset, weight, and output paths in the script or replace them with command-line arguments.

Example training command:

```bash
python src/training/train_yolov8.py \
  --mode finetune \
  --model yolov8n.pt \
  --data /path/to/dataset.yaml \
  --hyp /path/to/hyp.yaml \
  --epochs 100 \
  --batch 4 \
  --device 0
```

## Skills Demonstrated

- Python scripting
- YOLO object detection
- Dataset preprocessing
- YOLO-format annotation conversion
- Low-light image preprocessing
- Model training and evaluation
- Attention-module experimentation
- Robustness analysis under different illumination conditions
- Experimental design and result organization

## Resume Summary

> Built a YOLO-based low-light object detection robustness evaluation pipeline, including dataset preprocessing, annotation conversion, low-light image generation, baseline/attention-model training, and mAP/FPS-based performance analysis under different illumination conditions.

## Notes

This repository is a cleaned portfolio version of thesis research scripts. Some scripts may still require local path updates and dataset-specific configuration before direct execution. Model weights, full datasets, and local training outputs are intentionally excluded.
