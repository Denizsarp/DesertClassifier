"""CNN architecture and inference helpers (matches Desert101CNN notebook)."""

from __future__ import annotations

import os
from pathlib import Path

import torch
from torch import nn
from torchvision import transforms

# ImageFolder sorts folder names alphabetically
CLASS_NAMES = ["baklava", "cannoli", "cup_cakes", "donuts"]

DISPLAY_LABELS = {
    "baklava": "Baklava",
    "cannoli": "Cannoli",
    "cup_cakes": "Cupcake",
    "donuts": "Donut",
}


class DesertClassifier(nn.Module):
    def __init__(self, input_shape: int, hidden_units: int, output_shape: int):
        super().__init__()
        self.conv_block_1 = nn.Sequential(
            nn.Conv2d(
                in_channels=input_shape,
                out_channels=hidden_units,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_units,
                out_channels=hidden_units,
                kernel_size=3,
                stride=1,
                padding=1,
            ),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.conv_block_2 = nn.Sequential(
            nn.Conv2d(
                in_channels=hidden_units,
                out_channels=hidden_units,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),
            nn.Conv2d(
                in_channels=hidden_units,
                out_channels=hidden_units,
                kernel_size=3,
                padding=1,
            ),
            nn.BatchNorm2d(hidden_units),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.classifier_layer = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.4),
            nn.Linear(in_features=hidden_units * 16 * 16, out_features=output_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier_layer(self.conv_block_2(self.conv_block_1(x)))
        #x = self.conv_block_1(x)
        #x = self.conv_block_2(x)
        #x = self.classifier_layer(x)
        #return x


def build_model(num_classes: int = 4) -> DesertClassifier:
    return DesertClassifier(input_shape=3, hidden_units=64, output_shape=num_classes)


def default_weights_path() -> Path:
    root = Path(__file__).resolve().parent.parent
    env = os.environ.get("DESERT_MODEL_PATH")
    if env:
        return Path(env)
    return root / "weights" / "desert_model.pth"


def load_model(device: torch.device) -> DesertClassifier:
    path = default_weights_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"Model weights not found at {path}. "
            "Save with: torch.save(model_0.state_dict(), 'desert_model.pth') "
            "and place the file under ./weights/ or set DESERT_MODEL_PATH."
        )
    model = build_model(num_classes=len(CLASS_NAMES))
    try:
        state = torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        state = torch.load(path, map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model


def inference_transform():
    return transforms.Compose(
        [
            transforms.Resize(size=(64, 64)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )
