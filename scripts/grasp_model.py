"""Compact temporally stacked RGB classifier for the WidowX grasp signal."""
import torch
from torch import nn


class GraspModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.camera = nn.Sequential(
            nn.Conv2d(9, 16, 5, stride=2, padding=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(32, 48, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((6, 8)), nn.Flatten(),
        )
        self.head = nn.Sequential(
            nn.Linear(48 * 6 * 8 + 6, 64), nn.ReLU(), nn.Linear(64, 1),
        )

    def forward(self, rgb, commands):
        batch, frames, height, width, channels = rgb.shape
        pixels = rgb.permute(0, 1, 4, 2, 3).reshape(batch, frames * channels, height, width)
        features = self.camera(pixels.float() / 255)
        return self.head(torch.cat((features, commands), dim=1)).squeeze(1)
