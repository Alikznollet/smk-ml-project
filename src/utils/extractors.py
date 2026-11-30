import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class MinimapCombinedExtractor(BaseFeaturesExtractor):
    """Lightweight regularized CNN for egocentric WRAM minimap + LayerNorm 1D RAM scalars."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        cnn_out_dim: int = 32,
        dropout: float = 0.15,
        map_noise_p: float = 0.03,
    ):
        ram_dim = int(observation_space["ram"].shape[0])
        super().__init__(observation_space, features_dim=cnn_out_dim + ram_dim)

        self.map_noise_p = float(map_noise_p)
        map_shape = observation_space["map"].shape  # (C, H, W) after VecTransposeImage + VecFrameStack
        c_in = int(map_shape[0])

        self.cnn = nn.Sequential(
            nn.Conv2d(c_in, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            sample = torch.zeros((1, *map_shape), dtype=torch.float32)
            flat_dim = self.cnn(sample).shape[1]

        self.cnn_head = nn.Sequential(
            nn.Linear(flat_dim, cnn_out_dim),
            nn.LayerNorm(cnn_out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.ram_norm = nn.LayerNorm(ram_dim)

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        map_tensor = observations["map"].float()
        if map_tensor.max() > 1.5:  # SB3 preprocess_obs already scales uint8 images to [0, 1]
            map_tensor = map_tensor / 255.0

        # Randomly flip a small fraction of grid cells during training to prevent template memorization
        if self.training and self.map_noise_p > 0.0:
            flip_mask = torch.rand_like(map_tensor) < self.map_noise_p
            map_tensor = torch.where(flip_mask, 1.0 - map_tensor, map_tensor)

        map_feat = self.cnn_head(self.cnn(map_tensor))
        ram_feat = self.ram_norm(observations["ram"].float())
        return torch.cat([map_feat, ram_feat], dim=1)
