## Dataset Utilities

### Split ExtraDataset while preserving Train/Test

File: `split_extra_dataset_preserve_test_train.py`

What it does:

- Detects whether `ExtraDataset/` already contains nested `Train/` and `Test/` folders.
- Builds a binary dataset at `BinaryDataset/Train|Test/{Suspicious, NotSuspicious}`.
- Maps class folders named like `Normal_Videos` to the `NotSuspicious` category; all others become `Suspicious`.
- Copies files with flattened, collision-safe names that are prefixed by the source class.
- Deterministic operations via a fixed random seed.

Expected layout (relative to this README):

```
ExtraDataset/
  Train/ or class folders...
  Test/  or class folders...

BinaryDataset/
  Train/
    NotSuspicious/
    Suspicious/
  Test/
    NotSuspicious/
    Suspicious/
```

### Dataset source and download

- Source: [UCF Crime with Fence Climbing on Kaggle](https://www.kaggle.com/datasets/ibrahimarif31/ucf-crime-with-fence-climbing)
- Using Kaggle CLI (downloads relative to this folder):

```bash
kaggle datasets download -d ibrahimarif31/ucf-crime-with-fence-climbing \
  -p "ExtraDataset" --unzip
```

Key modes and examples:

```bash
# Preserve existing Train/Test as-is (default)
python3 split_extra_dataset_preserve_test_train.py

# Enforce overall 80:20 by trimming TEST only (keep all Train)
python3 split_extra_dataset_preserve_test_train.py --enforce-ratio

# Enforce overall 80:20 by trimming TRAIN only (keep all Test)
python3 split_extra_dataset_preserve_test_train.py --enforce-ratio-train-trim

# No nested Train/Test → fresh split with ratio (default 0.8)
python3 split_extra_dataset_preserve_test_train.py --train-ratio 0.8

# Preview actions without copying
python3 split_extra_dataset_preserve_test_train.py --dry-run

# Copy only Test into output; do not touch Train
python3 split_extra_dataset_preserve_test_train.py --only-test
```

Notes and tips:

- Place `ExtraDataset/` next to this script. Outputs are created next to this script.
- When working from frames of the same video, consider group-aware splitting to avoid leakage across Train/Test.
- Filenames are sanitized and made unique automatically.
