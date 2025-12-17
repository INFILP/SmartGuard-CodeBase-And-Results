# SmartGuard

This is a collection of experiments done for SmartGuard using modern deep learning models, including Google ViT, MobileNetV2, EfficientNetB0, and a custom CNN. This repository contains training and evaluation notebooks, dataset utilities, and experiment results (metrics, plots, and saved weights).

## Repository structure

- `Code/`
  - `Dataset Related Code Files/`
    - Utilities for dataset preparation (e.g., preserving original train/test splits)
    - `split_extra_dataset_preserve_test_train.py`
    - `README.md`
  - `Evaluation Code Files/`
    - Notebooks to evaluate trained models (classification reports, confusion matrices, ROC curves)
    - `EvalModel.ipynb`, `EvalModelGoogleVit.ipynb`, `EvalModelMobileNetV2.ipynb`, `EvalModelEfficientNetB0.ipynb`
    - `README.md`
  - `Traning Code Files/`
    - Training notebooks and Python dependencies
    - `smart-home-google-vit.ipynb`, `TFTrain.ipynb`, `TFTrainCustomModel.ipynb`, `TFTrainEfficientNetB0.ipynb`
    - `requirements.txt`
- `Results/`
  - Consolidated outputs for each experiment (training curves, confusion matrices, ROC curves)
  - Includes subfolders for Custom CNN, Google Vitz (base and fine-tuned), MobileNetV2 (base plus fine-tuned runs at 10/15/50 epochs, with saved weights), and EfficientNetB0 (fine-tuned 15 epochs with metrics and `best_model.h5`)

## Getting started

1. Create and activate a virtual environment (Python 3.9+ recommended):

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r "Code/Traning Code Files/requirements.txt"
```

2. Launch notebooks and update dataset paths as needed:

```bash
jupyter notebook
```

Open the training/evaluation notebooks under `Code/` and adjust any local paths.

## Datasets

- Use `Code/Dataset Related Code Files/split_extra_dataset_preserve_test_train.py` to add/split extra data while preserving the original train/test split.
- Datasets are not included. Point notebooks/scripts to your local dataset directory.

## Results

- Visualizations and saved models are under `Results/` with subfolders per model/experiment.
- Some experiments include saved weights (e.g., `best_model_15_epoch.h5`, `best_model_50_epoch.h5`).

## Notes

- The folder name `Traning Code Files` is kept as‑is to match existing paths.
- Models covered: Google ViT, MobileNetV2, EfficientNetB0, and a Custom CNN. See notebooks for hyperparameters and settings.

## Contributing

Contributions are welcome. Please open an issue or pull request for improvements.

## License

This project is licensed under the MIT License. See the `LICENSE` file for details.
