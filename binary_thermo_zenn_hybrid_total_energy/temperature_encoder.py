from __future__ import annotations

import math

import torch
import torch.nn as nn


class FourierFeatures(nn.Module):
    def __init__(self, num_bands: int = 8, max_freq: float = 10.0):
        super().__init__()
        self.num_bands = int(num_bands)
        freqs = torch.linspace(1.0, float(max_freq), steps=self.num_bands)
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, 1).float()
        angles = x * self.freqs
        return torch.cat([torch.sin(angles), torch.cos(angles), x], dim=-1)


class TemperatureEncoder(nn.Module):
    """Encode Kelvin temperature as multiple environment tokens."""

    def __init__(
        self,
        d_model: int,
        *,
        fourier_bands: int = 8,
        fourier_max_freq: float = 10.0,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        t_min: float | None = None,
        t_max: float | None = None,
        include_kelvin_scale: bool = True,
        kelvin_scale: float = 4000.0,
        num_tokens: int = 4,
    ):
        super().__init__()
        self.include_kelvin_scale = bool(include_kelvin_scale)
        self.kelvin_scale = float(kelvin_scale)
        self.num_tokens = int(num_tokens)
        if self.num_tokens <= 0:
            raise ValueError("num_tokens must be positive.")
        self.fourier = FourierFeatures(fourier_bands, fourier_max_freq)

        if t_min is not None and t_max is not None:
            self.register_buffer("t_min", torch.tensor(float(t_min)))
            self.register_buffer("t_max", torch.tensor(float(t_max)))
        else:
            self.t_min = None
            self.t_max = None

        physical_dim = 3 if self.include_kelvin_scale else 0
        in_dim = 2 * fourier_bands + 1 + physical_dim
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, self.num_tokens * d_model),
        )
        self.token_type_embedding = nn.Parameter(torch.randn(self.num_tokens, d_model) * 0.02)
        self.output_norm = nn.LayerNorm(d_model)

    def normalize(self, T_kelvin: torch.Tensor) -> torch.Tensor:
        if self.t_min is None or self.t_max is None:
            raise ValueError("Pass T_norm to forward() or initialize TemperatureEncoder with t_min and t_max.")
        den = torch.clamp(self.t_max - self.t_min, min=1e-8)
        return (T_kelvin.reshape(-1, 1).float() - self.t_min) / den

    def forward(
        self,
        T_kelvin: torch.Tensor,
        T_norm: torch.Tensor | None = None,
    ) -> torch.Tensor:
        T_kelvin = T_kelvin.reshape(-1, 1).float()
        if T_norm is None:
            T_norm = self.normalize(T_kelvin)
        else:
            T_norm = T_norm.reshape(-1, 1).float()

        features = [self.fourier(T_norm)]
        if self.include_kelvin_scale:
            safe_t = torch.clamp(T_kelvin, min=1.0)
            log_den = max(math.log1p(self.kelvin_scale), 1e-8)
            features.extend(
                [
                    torch.clamp(T_kelvin / self.kelvin_scale, 0.0, 2.0),
                    torch.log1p(safe_t) / log_den,
                    torch.clamp(1000.0 / safe_t, 0.0, 10.0),
                ]
            )
        tokens = self.mlp(torch.cat(features, dim=-1)).reshape(T_kelvin.shape[0], self.num_tokens, -1)
        tokens = tokens + self.token_type_embedding.unsqueeze(0)
        return self.output_norm(tokens)
