## Results Overview

This folder collects artifacts produced by training and evaluation.

### Subfolders and typical contents

- `Custom CNN`

  - `classification_report.png`: precision/recall/F1/support summary
  - `confusion_matrix.png`: confusion matrix visualization
  - `roc_curve.png`: ROC curve(s)
  - `training_graph.png`: training/validation loss and accuracy over epochs

- `Google Vitz`

  - `output.png` and related screenshots: qualitative outputs and/or metric snapshots

- `Google Vitz Fine-Tuned`

  - screenshots of results for the fine-tuned ViT model

- `MobileNetV2`

  - `classification report.png`, `confusion matrix.png`, `roc graph.png`: evaluation artifacts

- `MobileNetV2 Fine-Tuned 10 Epochs`

  - `Classification Report.png`, `mobilenet_confusion_matrixs.png`, `roc graph.png`, `training graph.png`

- `MobileNetV2 Fine-Tuned 15 Epochs`

  - `best_model_15_epoch.h5`: best checkpoint
  - `classification_report.png`, `mobilenet_confusion_matrixs.png`, `ROC15Epochs.png`, `training_graph.png`

- `MobileNetV2 Fine-Tuned 50 Epochs`

  - `best_model_50_epoch.h5`: best checkpoint
  - `classification_report.png`, `confusion_matrix.png`, `traning_graph.png`

- `EfficientNetB0 Fine-Tuned 15 Epochs`

  - `best_model.h5`: best checkpoint for the EfficientNetB0 run
  - `Classification Report.png`, `confusion_matrix.png`, `ROC15Epochs.png`, `training graph.png`: evaluation plots plus training history

### Notes

- File names may vary slightly depending on the notebook configuration.
- Model checkpoints (`.h5` or SavedModel) can be loaded back into the corresponding training/evaluation notebooks.
