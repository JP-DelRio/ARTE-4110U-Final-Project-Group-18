# DeepBeak: bird species identification from audio

ARTE 4110U Deep Learning Architecture and Algorithms, Fall 2026, Group 18
Juan Pablo Del Rio, Jonathan Leaper, Washma Zubair

DeepBeak listens to a short bird recording and predicts which of 30 species it is.
Each recording is turned into a mel spectrogram, and two models are compared on it:

- **SmallCNN (baseline):** a four-block convolutional network trained from scratch.
- **ResNet18 (proposed):** an ImageNet-pretrained ResNet18, fine-tuned on the spectrograms.

## Results

Test set, 468 recordings, 30 species. Numbers come from `outputs/deepbeak/test_comparison.csv`.

| Model | Condition | Accuracy | Macro-F1 | Macro recall |
| --- | --- | --- | --- | --- |
| SmallCNN | Clean | 0.457 | 0.406 | 0.404 |
| SmallCNN | 10 dB SNR | 0.562 | 0.524 | 0.522 |
| SmallCNN | 5 dB SNR | 0.538 | 0.486 | 0.491 |
| SmallCNN | 0 dB SNR | 0.485 | 0.433 | 0.442 |
| ResNet18 | Clean | 0.720 | 0.694 | 0.689 |
| ResNet18 | 10 dB SNR | 0.748 | 0.725 | 0.726 |
| ResNet18 | 5 dB SNR | 0.726 | 0.704 | 0.699 |
| ResNet18 | 0 dB SNR | 0.699 | 0.674 | 0.669 |

Best validation macro-F1: SmallCNN 0.424 (epoch 32), ResNet18 0.667 (epoch 15).

## What is in this repository

| Path | What it is |
| --- | --- |
| `DeepBeak.ipynb` | The full pipeline: data download, subset and splits, training, validation, testing |
| `predict.py` | Inference on one audio file from the saved weights, with no retraining |
| `plot_per_species_recall.py` | Draws the per-species recall chart from the saved result files |
| `outputs/deepbeak/` | Saved weights, split files, training logs, result tables and figures |
| `requirements.txt` | Python libraries for pip |
| `pyproject.toml`, `uv.lock` | The same environment for uv |
| `CONTRIBUTIONS.md` | Who did what |
| `pytorch/` | The course starter examples this repository was created from. Not part of DeepBeak |

## 1. Set up the environment

Python 3.13 is the tested version (see `.python-version`).

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

With uv on Linux, `uv sync` builds the same environment from `uv.lock`.

Google Colab also works. PyTorch is already installed there, so only two libraries are needed:

```bash
pip install librosa soundfile
```

## 2. Get the data

The dataset is BirdCLEF 2023 from Kaggle. It is not stored in this repository.

1. Create a Kaggle account.
2. Open the BirdCLEF 2023 competition page on Kaggle and accept the competition rules.
3. Run Section 4 of `DeepBeak.ipynb`. It signs in with `kagglehub` and downloads the data.

Sections 5 to 7 of the notebook then build the subset and the splits:

- 30 species, chosen from genera that have several species with at least 40 recordings each
- at most 150 recordings per species, 2,974 recordings in total
- a 70/15/15 split made separately inside each species, with random seed 4110
- no audio file appears in more than one split

The exact splits used for the reported results are saved as `train_split.csv`,
`validation_split.csv` and `test_split.csv` in `outputs/deepbeak/`. Use the `filename`
column to identify recordings. The `audio_path` column holds paths from the computer
the models were trained on.

## 3. Train the baseline (SmallCNN)

Open `DeepBeak.ipynb` and run Sections 1 to 12 in order.

| Setting | Value |
| --- | --- |
| Input | 5-second clip, 32 kHz mono, 96-bin log-mel spectrogram |
| Optimizer | AdamW, learning rate 0.003, weight decay 0.0001 |
| Batch size | 16 |
| Epochs | up to 40, early stopping after 6 epochs without improvement |
| Dropout | 0.05 after conv blocks 2 to 4, 0.2 before the linear layer |
| Augmentation | white noise added to each training clip at 5 to 20 dB SNR |
| Model selection | the epoch with the best validation macro-F1 is saved |

This writes `small_cnn_best.pt`, `small_cnn_history.csv` and
`small_cnn_learning_curve.png` to `outputs/deepbeak/`.

## 4. Train the proposed model (ResNet18)

Run Section 13 of the notebook. The first run downloads the ImageNet weights through
torchvision, so it needs internet access.

The settings are the same as the baseline except for the learning rate (0.0001) and the
dropout (0.4 before the final layer). All layers are fine-tuned.

This writes `resnet18_best.pt`, `resnet18_history.csv` and
`resnet18_learning_curve.png` to `outputs/deepbeak/`.

## 5. Validate and test

Run Sections 14 to 18 of the notebook.

| Section | What it does | Files written to `outputs/deepbeak/` |
| --- | --- | --- |
| 14 | Compares the best validation epoch of each model | `validation_comparison.csv` |
| 15, 16 | Tests both models on clean audio and at 10, 5 and 0 dB SNR | `test_comparison.csv`, `noise_accuracy.png`, `noise_macro_f1.png` |
| 17 | Confusion matrices and per-species recall on clean test audio | `*_confusion_matrix.png`, `*_per_species_recall.csv` |
| 18 | Counts how many errors stay inside the correct genus | `within_genus_comparison.csv` |

Then draw the per-species recall chart:

```bash
python plot_per_species_recall.py
```

This writes `outputs/deepbeak/per_species_recall.png`.

## 6. Run inference without retraining

The trained weights are in `outputs/deepbeak/`: `resnet18_best.pt` (45 MB) and
`small_cnn_best.pt` (0.3 MB). `predict.py` loads them directly.

```bash
python predict.py path/to/recording.ogg
python predict.py path/to/recording.ogg --model small_cnn --top 3
```

Example with a European Bee-eater recording from the test split:

```bash
wget -O bee_eater.mp3 https://xeno-canto.org/358253/download
python predict.py bee_eater.mp3
```

```text
Model: resnet18   File: bee_eater.mp3
1. European Bee-eater           99.7%
2. White-browed Robin-Chat      0.1%
3. Black-crowned Tchagra        0.1%
```

The model always answers with one of its 30 species, so a recording of any other bird
still gets a label.

## Reproducibility notes

- The random seed 4110 is set for Python, NumPy and PyTorch at the top of the notebook.
- `outputs/deepbeak/experiment_config.json` records the species, split and audio settings.
- `small_cnn_history.csv` and `resnet18_history.csv` are the per-epoch training logs.
- Both models were trained on CPU.
- The noise added to training clips is random, so a fresh training run can give slightly
  different numbers from the ones above.

## References and acknowledgements

- BirdCLEF 2023 competition data, Kaggle.
- K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," CVPR 2016.
  The ResNet18 model and its ImageNet weights come from torchvision.
- The course's PyTorch starter repository, kept in `pytorch/`.
- Generative AI: Claude (Anthropic) guided with drafting this README as per the rubrics, `plot_per_species_recall.py`
  and `predict.py` were marked and critiqued with AI. The team ran and checked them and used it for feedback.
