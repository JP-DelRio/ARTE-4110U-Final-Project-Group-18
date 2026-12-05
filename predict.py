"""Run DeepBeak on one audio file, using the saved model weights.

No training and no dataset download are needed. The script loads the weights
saved in outputs/deepbeak/ and prints the most likely species.

Run from the repository root:
    python predict.py path/to/recording.ogg
    python predict.py path/to/recording.ogg --model small_cnn --top 3

The settings and the model definitions below are copied from DeepBeak.ipynb,
so a prediction here is processed exactly like the test data in the notebook.
"""
import argparse
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models

RESULTS = Path("outputs/deepbeak")

# Audio settings (same values as the notebook).
SAMPLE_RATE = 32000
CLIP_SECONDS = 5
N_MELS = 96
N_FFT = 1024
HOP_LENGTH = 320


def crop_audio(waveform):
    """Keep the middle 5 seconds. Pad with silence if the clip is shorter."""
    target_length = SAMPLE_RATE * CLIP_SECONDS
    if len(waveform) < target_length:
        return np.pad(waveform, (0, target_length - len(waveform))).astype(np.float32)
    start = (len(waveform) - target_length) // 2
    return waveform[start:start + target_length].astype(np.float32)


def to_log_mel(waveform):
    """Turn the waveform into a normalized log-mel spectrogram (the model input)."""
    mel = librosa.feature.melspectrogram(
        y=waveform, sr=SAMPLE_RATE, n_fft=N_FFT, hop_length=HOP_LENGTH, n_mels=N_MELS
    )
    log_mel = librosa.power_to_db(mel, ref=np.max)
    log_mel = (log_mel - log_mel.mean()) / (log_mel.std() + 1e-6)
    return torch.tensor(log_mel, dtype=torch.float32).unsqueeze(0)


class SmallCNN(nn.Module):
    """Baseline: four small convolution blocks trained from scratch."""

    def __init__(self, num_classes, conv_dropout=0.05, fc_dropout=0.2):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.BatchNorm2d(16), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.ReLU(), nn.MaxPool2d(2),
            nn.Dropout2d(conv_dropout),
            nn.Conv2d(32, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(), nn.MaxPool2d(2),
            nn.Dropout2d(conv_dropout),
            nn.Conv2d(64, 96, 3, padding=1), nn.BatchNorm2d(96), nn.ReLU(),
            nn.Dropout2d(conv_dropout),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(), nn.Dropout(fc_dropout), nn.Linear(96, num_classes)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ResNet18Audio(nn.Module):
    """Proposed model: ResNet18 with a new 30-class output layer."""

    def __init__(self, num_classes, dropout=0.4):
        super().__init__()
        # weights=None: the fine-tuned weights are loaded from our own file,
        # so the ImageNet download is not needed here.
        self.network = models.resnet18(weights=None)
        self.network.fc = nn.Sequential(
            nn.Dropout(dropout), nn.Linear(self.network.fc.in_features, num_classes)
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def forward(self, x):
        x = x.repeat(1, 3, 1, 1)  # one channel -> three channels
        x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = (x - self.mean) / self.std
        return self.network(x)


MODELS = {
    "resnet18": (ResNet18Audio, "resnet18_best.pt"),
    "small_cnn": (SmallCNN, "small_cnn_best.pt"),
}


def main():
    parser = argparse.ArgumentParser(description="Predict the bird species in one audio file.")
    parser.add_argument("audio", help="path to an audio file (.ogg, .wav, .mp3)")
    parser.add_argument("--model", choices=list(MODELS), default="resnet18")
    parser.add_argument("--top", type=int, default=5, help="how many guesses to show")
    args = parser.parse_args()

    # The row order of selected_species.csv is the class order used in training.
    species = pd.read_csv(RESULTS / "selected_species.csv")["species_name"].tolist()

    model_class, weights_file = MODELS[args.model]
    model = model_class(len(species))
    model.load_state_dict(torch.load(RESULTS / weights_file, map_location="cpu"))
    model.eval()  # switches dropout off

    waveform, _ = librosa.load(args.audio, sr=SAMPLE_RATE, mono=True)
    x = to_log_mel(crop_audio(waveform)).unsqueeze(0)
    with torch.no_grad():
        probabilities = torch.softmax(model(x), dim=1)[0].numpy()

    print(f"Model: {args.model}   File: {args.audio}")
    for rank, index in enumerate(np.argsort(probabilities)[::-1][:args.top], start=1):
        print(f"{rank}. {species[index]:28s} {probabilities[index]:.1%}")


if __name__ == "__main__":
    main()
