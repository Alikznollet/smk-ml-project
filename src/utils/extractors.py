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

class BEVCombinedExtractor(BaseFeaturesExtractor):
    """Regularized stride-2 CNN for 32x32x6 BEV minimap + LayerNorm compact kart physics."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        cnn_out_dim: int = 48,
        dropout: float = 0.15,
        map_noise_p: float = 0.02,
        cutout_p: float = 0.25,
        route_drop_p: float = 0.0,
        first_stride: int = 2,
    ):
        ram_dim = int(observation_space["ram"].shape[0])
        super().__init__(observation_space, features_dim=cnn_out_dim + ram_dim)

        self.map_noise_p = float(map_noise_p)
        self.cutout_p = float(cutout_p)
        self.route_drop_p = float(route_drop_p)
        map_shape = observation_space["map"].shape  # (C_total, H, W)
        c_in = int(map_shape[0])

        self.cnn = nn.Sequential(
            nn.Conv2d(c_in, 24, kernel_size=3, stride=int(first_stride), padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat_dim = self.cnn(torch.zeros((1, *map_shape), dtype=torch.float32)).shape[1]

        self.cnn_head = nn.Sequential(
            nn.Linear(flat_dim, cnn_out_dim),
            nn.LayerNorm(cnn_out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.ram_norm = nn.LayerNorm(ram_dim)

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        m = observations["map"].float()
        if m.max() > 1.5:
            m = m / 255.0

        if self.training:
            if self.map_noise_p > 0.0:
                flip = torch.rand_like(m) < self.map_noise_p
                m = torch.where(flip, 1.0 - m, m)
            if self.cutout_p > 0.0 and torch.rand(1).item() < self.cutout_p:
                _, c, h, w = m.shape
                y0 = int(torch.randint(0, max(1, h - 4), (1,)).item())
                x0 = int(torch.randint(0, max(1, w - 4), (1,)).item())
                m = m.clone()
                for ch in range(c):
                    if ch % 6 in (0, 1):
                        m[:, ch, y0 : y0 + 4, x0 : x0 + 4] = 0.0

            if self.route_drop_p > 0.0:
                drop_mask = (torch.rand(m.shape[0], device=m.device) < self.route_drop_p)
                if drop_mask.any():
                    m = m.clone()
                    for ch in range(m.shape[1]):
                        if ch % 6 == 4:
                            m[drop_mask, ch] = 0.0

        return torch.cat([self.cnn_head(self.cnn(m)), self.ram_norm(observations["ram"].float())], dim=1)

class DualScaleBEVExtractor(BaseFeaturesExtractor):
    """Dual-branch CoordConv CNN (hi-res Near + wide-field Far) + LayerNorm 1D RAM."""

    def __init__(
        self,
        observation_space: gym.spaces.Dict,
        near_out_dim: int = 48,
        far_out_dim: int = 32,
        dropout: float = 0.15,
        map_noise_p: float = 0.015,
        cutout_p: float = 0.20,
        use_coord_conv: bool = True,
    ):
        ram_dim = int(observation_space["ram"].shape[0])
        super().__init__(observation_space, features_dim=near_out_dim + far_out_dim + ram_dim)

        self.map_noise_p = float(map_noise_p)
        self.cutout_p = float(cutout_p)
        self.use_coord_conv = bool(use_coord_conv)

        near_shape = observation_space["map_near"].shape  # (C_near, H, W)
        far_shape = observation_space["map_far"].shape    # (C_far, H, W)
        coord_c = 2 if self.use_coord_conv else 0

        # Precompute fixed [-1, 1] spatial coordinate grids for CoordConv
        h, w = int(near_shape[1]), int(near_shape[2])
        yy = torch.linspace(-1.0, 1.0, h).view(1, 1, h, 1).expand(1, 1, h, w)
        xx = torch.linspace(-1.0, 1.0, w).view(1, 1, 1, w).expand(1, 1, h, w)
        self.register_buffer("_coords", torch.cat([xx, yy], dim=1), persistent=False)

        # Near branch: first_stride=1 keeps 8x8 spatial precision for narrow tracks & 1-tile holes
        self.near_cnn = nn.Sequential(
            nn.Conv2d(int(near_shape[0]) + coord_c, 24, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(24, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        # Far branch: first_stride=2 gives wide receptive field over 42-tile corner & fork layouts
        self.far_cnn = nn.Sequential(
            nn.Conv2d(int(far_shape[0]) + coord_c, 16, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        with torch.no_grad():
            near_flat = self.near_cnn(torch.zeros((1, int(near_shape[0]) + coord_c, h, w))).shape[1]
            far_flat = self.far_cnn(torch.zeros((1, int(far_shape[0]) + coord_c, h, w))).shape[1]

        self.near_head = nn.Sequential(
            nn.Linear(near_flat, near_out_dim),
            nn.LayerNorm(near_out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.far_head = nn.Sequential(
            nn.Linear(far_flat, far_out_dim),
            nn.LayerNorm(far_out_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.ram_norm = nn.LayerNorm(ram_dim)

    def _augment_map(self, m: torch.Tensor, base_channels: int) -> torch.Tensor:
        if m.max() > 1.5:
            m = m / 255.0
        if self.training:
            if self.map_noise_p > 0.0:
                flip = torch.rand_like(m) < self.map_noise_p
                # Only flip binary terrain channels (0..3), keep forward mask & momentum clean
                m = m.clone()
                for ch in range(m.shape[1]):
                    if ch % base_channels < 4:
                        m[:, ch] = torch.where(flip[:, ch], 1.0 - m[:, ch], m[:, ch])
            if self.cutout_p > 0.0 and torch.rand(1).item() < self.cutout_p:
                _, c, h, w = m.shape
                y0 = int(torch.randint(0, max(1, h - 4), (1,)).item())
                x0 = int(torch.randint(0, max(1, w - 4), (1,)).item())
                m = m.clone()
                for ch in range(c):
                    if ch % base_channels in (0, 1):
                        m[:, ch, y0 : y0 + 4, x0 : x0 + 4] = 0.0
        if self.use_coord_conv:
            coords = self._coords.expand(m.shape[0], -1, -1, -1)
            m = torch.cat([m, coords], dim=1)
        return m

    def forward(self, observations: dict[str, torch.Tensor]) -> torch.Tensor:
        near = self._augment_map(observations["map_near"].float(), base_channels=6)
        far = self._augment_map(observations["map_far"].float(), base_channels=5)
        ram = self.ram_norm(observations["ram"].float())
        return torch.cat([self.near_head(self.near_cnn(near)), self.far_head(self.far_cnn(far)), ram], dim=1)
