## Training Notebooks

This folder contains notebooks to train baseline/custom CNNs and a Google ViT-based model.

### Notebooks

- `TFTrain.ipynb`: Baseline TensorFlow/Keras training flow.
- `TFTrainCustomModel.ipynb`: Custom CNN training flow with adjustable architecture/hyperparameters.
- `smart-home-google-vit.ipynb`: Training flow using a Google ViT-based architecture.

### Expected inputs

- Paths to training/validation data, typically `BinaryDataset/Train` and `BinaryDataset/Test` produced by the split script.
- Optional model and training hyperparameters defined in the notebooks.

### Expected outputs

- Trained model checkpoints or exported weights.
- Training curves (loss/accuracy) and logs.

### How to run

1. Open a notebook and install any dependencies listed in the setup cell(s).
2. Update dataset paths to point to your prepared `BinaryDataset`.
3. Adjust hyperparameters as needed.
4. Run all cells to train and save the model artifacts.
