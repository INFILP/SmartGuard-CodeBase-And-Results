## Evaluation Notebooks

This folder contains notebooks to evaluate trained models and generate standard metrics and plots.

### Notebooks

- `EvalModel.ipynb`: Generic evaluation workflow (load a trained model, run predictions, compute metrics, and plot confusion matrix and ROC).
- `EvalModelGoogleVit.ipynb`: Evaluation tailored for a Google ViT-based model.
- `EvalModelMobileNetV2.ipynb`: Evaluation tailored for a MobileNetV2-based model.

### Typical inputs

- Path to a trained model (weights or saved model).
- Path to a test set, typically `BinaryDataset/Test/{NotSuspicious, Suspicious}`.

### Typical outputs

- Classification report (precision/recall/F1/support).
- Confusion matrix plot.
- ROC curve plot (per-class and/or micro/macro).
- Optional sample predictions or screenshot(s) of qualitative results.

### How to run

1. Open the notebook.
2. Review the first setup cell; install any listed packages.
3. Set paths to the saved model and dataset.
4. Run all cells to generate metrics and plots.
