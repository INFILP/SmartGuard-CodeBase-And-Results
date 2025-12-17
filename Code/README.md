## Code Overview

This folder contains scripts and notebooks for preparing the dataset, training models, and evaluating results for the Smart Home project.

### Structure

- `Dataset Related Code Files`: dataset utilities, including the dataset split script
- `Traning Code Files`: notebooks to train baseline, custom CNN, Google ViT, and EfficientNetB0 models
- `Evaluation Code Files`: notebooks to evaluate trained models and produce reports/plots (ViT, MobileNetV2, EfficientNetB0, etc.)

### Quickstart

1. Prepare raw images/videos as class folders under `Dataset Related Code Files/ExtraDataset`.
2. Split into Train/Test using the split script (see below).
3. Train a model (Custom CNN, Google ViT, MobileNetV2, EfficientNetB0, etc.) using a notebook from `Traning Code Files`.
4. Evaluate using the matching notebook from `Evaluation Code Files`.
5. Find artifacts under `Results/`.

### Dataset source

- Source: [UCF Crime with Fence Climbing on Kaggle](https://www.kaggle.com/datasets/ibrahimarif31/ucf-crime-with-fence-climbing)
- Download (Kaggle CLI):

```bash
kaggle datasets download -d ibrahimarif31/ucf-crime-with-fence-climbing \
  -p "Code/Dataset Related Code Files/ExtraDataset" --unzip
```

After download, ensure the extracted class folders (or `Train/` and `Test/`) reside under `Code/Dataset Related Code Files/ExtraDataset`.

### Dataset split utility

Script: `Dataset Related Code Files/split_extra_dataset_preserve_test_train.py`

Assumptions and outputs:

- The script expects `ExtraDataset/` next to the script, optionally with nested `Train/` and `Test/` class folders.
- It writes a binary dataset to `BinaryDataset/Train|Test/{Suspicious, NotSuspicious}` next to the script.

Common usage examples:

```bash
# 1) Preserve existing Train/Test as-is (default)
python3 "Dataset Related Code Files/split_extra_dataset_preserve_test_train.py"

# 2) Enforce overall 80:20 by trimming TEST only
python3 "Dataset Related Code Files/split_extra_dataset_preserve_test_train.py" --enforce-ratio

# 3) Enforce overall 80:20 by trimming TRAIN only
python3 "Dataset Related Code Files/split_extra_dataset_preserve_test_train.py" --enforce-ratio-train-trim

# 4) If no nested Train/Test exists, create a fresh split with ratio
python3 "Dataset Related Code Files/split_extra_dataset_preserve_test_train.py" --train-ratio 0.8

# Dry-run or copy only Test
python3 "Dataset Related Code Files/split_extra_dataset_preserve_test_train.py" --dry-run
python3 "Dataset Related Code Files/split_extra_dataset_preserve_test_train.py" --only-test
```

For detailed options and notes, see the subfolder README:

- `Dataset Related Code Files/README.md`

### Training notebooks

Located in: `Traning Code Files`

Includes notebooks to train different architectures (baseline TensorFlow/Keras models, a custom CNN, Google ViT, and EfficientNetB0 fine-tuning). Each notebook (e.g., `smart-home-google-vit.ipynb`, `TFTrainCustomModel.ipynb`, `TFTrainEfficientNetB0.ipynb`) lists dependencies and expected paths in its setup section.

See details: `Traning Code Files/README.md`

### Evaluation notebooks

Located in: `Evaluation Code Files`

Includes notebooks to compute classification reports, confusion matrices, ROC curves, and sample predictions for trained models (e.g., `EvalModelGoogleVit.ipynb`, `EvalModelMobileNetV2.ipynb`, `EvalModelEfficientNetB0.ipynb`).

See details: `Evaluation Code Files/README.md`
