import numpy as np
import torch
from torch import nn


class EEGFeatureExtractor(nn.Module):
    def __init__(self, input_size=(62, 5), d_model=64, n_heads=4, output_dim=128, device="cpu"):
        super().__init__()

        self.embed = nn.Linear(input_size[1], d_model)
        # self.pos_embed = nn.Parameter(torch.randn(1, input_size[0], d_model))
        self.pos_embed = PositionalEncoding(input_size[0], d_model, device)()

        self.encoder = nn.Sequential(
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model, n_heads, batch_first=True),
                1
            ),

            nn.Flatten(),
            nn.Linear(d_model * input_size[0], output_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        x = x.float()
        x = self.embed(x)
        x = x + self.pos_embed
        return self.encoder(x)

class EyeFeatureExtractor(nn.Module):
    def __init__(self, input_dim=31, hidden_dim=64, output_dim=128, device="cpu"):
        super().__init__()

        self.module = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, output_dim),
            nn.ReLU(),
        )

    def forward(self, x):
        x = x.float()
        return self.module(x)

class PositionalEncoding(nn.Module):
    def __init__(self, num_channels, d_model, device="cpu"):
        super(PositionalEncoding, self).__init__()

        self.d_model = d_model
        self.channels = num_channels
        self.device = device

    def get_angles(self, pos, i):
        angle_rates = 1 / np.power(10000, (2 * (i // 2)) / np.float32(self.d_model))
        return pos * angle_rates

    def forward(self):
        angle_rads = self.get_angles(
            np.arange(self.channels)[:, np.newaxis],np.arange(self.d_model)[np.newaxis, :])

        # 将 sin 应用于数组中的偶数索引（indices）；2i
        angle_rads[:, 0::2] = np.sin(angle_rads[:, 0::2])

        # 将 cos 应用于数组中的奇数索引；2i+1
        angle_rads[:, 1::2] = np.cos(angle_rads[:, 1::2])

        pos_encoding = angle_rads[np.newaxis, ...]

        return torch.tensor(pos_encoding, dtype=torch.float32, device=self.device)
