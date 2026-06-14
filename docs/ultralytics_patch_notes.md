# Ultralytics Patch Notes

The original working folder included a modified copy of `ultralytics/nn/tasks.py` and custom attention modules. For a cleaner public GitHub portfolio, this repo keeps:

- `src/models/attention_modules.py`
- `configs/yolov8n_coordatt.yaml`
- `configs/yolov8n_simam_ca.yaml`

It does **not** include the full modified Ultralytics `tasks.py` vendor file. If a fully runnable custom-module setup is needed, document the minimal changes required to register `SimAM`, `CoordAtt`, and `SimSPPF` in the installed Ultralytics package, or provide a small diff/patch file.
