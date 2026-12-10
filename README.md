# Weed Instance Segmentation

**Course:** CSE 438 – Image Processing

## Overview
This project explores weed instance segmentation using Ultralytics YOLO segmentation models. It includes supervised training with YOLOv8n, YOLOv11n, and YOLOv12n, alongside semi-supervised approaches using Mean Teacher, FixMatch-style pseudo-labeling, and MixMatch-style training.

## Notebooks
- `weed-instance-segmentation-yolov8.ipynb` — Supervised YOLOv8n segmentation
- `weed-instance-segmentation-yolov11.ipynb` — Supervised YOLOv11n segmentation
- `weed-instance-segmentation-yolov12.ipynb` — Supervised YOLOv12n segmentation
- `weed-instance-segmentation-mean-teacher-yolov12.ipynb` — Teacher–student training with pseudo-labels
- `weed-instance-segmentation-fix-match-yolov12.ipynb` — Pseudo-labeling with weak and strong augmentations
- `weed-instance-segmentation-mix-match-yolov12.ipynb` — MixMatch-style semi-supervised training

## Dataset
The notebooks use a Roboflow weed-detection dataset in YOLO format, with training and validation splits and an optional test split. The dataset configuration is provided through `data.yaml`. Update the paths in the notebooks to match your environment.

## Requirements
Python, Jupyter Notebook, Ultralytics, PyTorch, Roboflow, OpenCV, NumPy, Matplotlib, PyYAML, and Albumentations for the FixMatch notebook.

```bash
pip install ultralytics roboflow opencv-python numpy matplotlib pyyaml albumentations
```

A CUDA-enabled GPU is recommended for training.

## How to Run
1. Clone or download this repository.
2. Open the notebook for the model or method you want to run.
3. Configure dataset access and verify the dataset path and `data.yaml`.
4. Execute the notebook cells in order.
5. Review training curves, evaluation metrics, and prediction visualizations.

## Evaluation and Outputs
The notebooks use Ultralytics validation tools and may report precision, recall, bounding-box mAP, segmentation-mask mAP, and related plots. Training checkpoints (including `best.pt`), logs, and visualizations are saved to the configured run directories when generated.

## Notes
- Results depend on the dataset, configuration, random seed, and environment.
- Check each notebook for its specific training parameters.
- Never publish API keys. Revoke or rotate any exposed Roboflow key and use a private secret or environment variable instead.

**Academic Project:** CSE 438 – Image Processing
