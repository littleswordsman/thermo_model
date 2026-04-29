from __future__ import annotations

from pathlib import Path
from typing import Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PAD_TOKEN = "<PAD>"
UNK_TOKEN = "<UNK>"


def canonicalize_element_symbol(symbol: str) -> str:
    symbol = str(symbol).strip()
    if not symbol:
        return symbol
    if len(symbol) == 1:
        return symbol.upper()
    return symbol[0].upper() + symbol[1:].lower()


def load_magpie_embedding_table(
    path: str | Path,
    *,
    normalize: bool = True,
    add_special_tokens: bool = True,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Load Magpie features as an embedding table.

    Returned ids use:
      0: <PAD>
      1: <UNK>
      2..: elements from magpie_embeddings.csv
    """

    df = pd.read_csv(path)
    if df.empty:
        raise ValueError(f"Empty Magpie file: {path}")

    symbols = [canonicalize_element_symbol(x) for x in df.iloc[:, 0].tolist()]
    features = df.iloc[:, 1:].to_numpy(dtype=np.float32)

    if normalize:
        mean = features.mean(axis=0, keepdims=True)
        std = features.std(axis=0, keepdims=True)
        std = np.where(std > 1e-8, std, 1.0).astype(np.float32)
        features = (features - mean) / std

    emb_dim = int(features.shape[1])
    rows: list[np.ndarray] = []
    element_to_id: dict[str, int] = {}

    if add_special_tokens:
        rows.append(np.zeros((emb_dim,), dtype=np.float32))
        rows.append(np.random.normal(0.0, 0.02, size=(emb_dim,)).astype(np.float32))
        element_to_id[PAD_TOKEN] = 0
        element_to_id[UNK_TOKEN] = 1

    for symbol, vector in zip(symbols, features, strict=True):
        if symbol in element_to_id:
            continue
        element_to_id[symbol] = len(rows)
        rows.append(vector.astype(np.float32))

    table = torch.tensor(np.stack(rows, axis=0), dtype=torch.float32)
    return table, element_to_id


def encode_element_symbols(
    symbols: list[str],
    element_to_id: Mapping[str, int],
    *,
    unk_token: str = UNK_TOKEN,
) -> list[int]:
    unk_id = int(element_to_id[unk_token])
    return [int(element_to_id.get(canonicalize_element_symbol(s), unk_id)) for s in symbols]


class FourierFeatures(nn.Module):
    def __init__(self, num_bands: int = 8, max_freq: float = 10.0):
        super().__init__()
        self.num_bands = int(num_bands)
        freqs = torch.linspace(1.0, float(max_freq), steps=self.num_bands)
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 1:
            x = x.unsqueeze(-1)
        angles = x.unsqueeze(-1) * self.freqs
        sin_feat = torch.sin(angles)
        cos_feat = torch.cos(angles)
        return torch.cat([sin_feat, cos_feat, x.unsqueeze(-1)], dim=-1)


class ValueEncoder(nn.Module):
    """Encode element fractions in [0, 1]."""

    def __init__(
        self,
        d_model: int,
        fourier_bands: int = 8,
        fourier_max_freq: float = 10.0,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fourier = FourierFeatures(fourier_bands, fourier_max_freq)
        in_dim = 2 * fourier_bands + 1
        self.mlp = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )

    def forward(self, fractions: torch.Tensor) -> torch.Tensor:
        feat = self.fourier(fractions)
        return self.mlp(feat)


class CompositionEncoder(nn.Module):
    """Encode composition as fixed element slots plus composition summary tokens."""

    def __init__(
        self,
        num_elements: int,
        d_model: int,
        *,
        elem_emb_dim: int = 22,
        initial_element_embeddings: torch.Tensor | None = None,
        padding_idx: int = 0,
        freeze_initial_embeddings: bool = False,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        max_elements: int = 4,
        summary_tokens: int = 6,
    ):
        super().__init__()
        self.padding_idx = int(padding_idx)
        self.max_elements = int(max_elements)
        self.summary_tokens = int(summary_tokens)
        if self.max_elements <= 0:
            raise ValueError("max_elements must be positive.")
        if self.summary_tokens != 6:
            raise ValueError("CompositionEncoder currently expects summary_tokens=6.")

        if initial_element_embeddings is not None:
            if initial_element_embeddings.dim() != 2:
                raise ValueError("initial_element_embeddings must be [num_elements, elem_emb_dim].")
            num_elements = int(initial_element_embeddings.shape[0])
            elem_emb_dim = int(initial_element_embeddings.shape[1])
            self.elem_emb = nn.Embedding.from_pretrained(
                initial_element_embeddings.float(),
                freeze=freeze_initial_embeddings,
                padding_idx=padding_idx,
            )
        else:
            self.elem_emb = nn.Embedding(
                num_embeddings=num_elements,
                embedding_dim=elem_emb_dim,
                padding_idx=padding_idx,
            )

        self.element_projector = nn.Linear(elem_emb_dim, d_model)
        self.value_encoder = ValueEncoder(
            d_model=d_model,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.fusion = nn.Sequential(
            nn.Linear(3 * d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.pair_interaction = nn.Sequential(
            nn.Linear(3 * d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.fraction_summary = nn.Sequential(
            nn.Linear(6, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.attention_score = nn.Linear(d_model, 1)
        self.summary_refiner = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
        )
        self.summary_type_embedding = nn.Parameter(torch.randn(self.summary_tokens, d_model) * 0.02)
        self.output_norm = nn.LayerNorm(d_model)
        self.summary_norm = nn.LayerNorm(d_model)

    @classmethod
    def from_magpie_csv(
        cls,
        path: str | Path,
        d_model: int,
        *,
        normalize: bool = True,
        padding_idx: int = 0,
        freeze_initial_embeddings: bool = False,
        hidden_dim: int = 128,
        dropout: float = 0.0,
        max_elements: int = 4,
        summary_tokens: int = 6,
    ) -> tuple["CompositionEncoder", dict[str, int]]:
        table, element_to_id = load_magpie_embedding_table(path, normalize=normalize)
        encoder = cls(
            num_elements=table.shape[0],
            d_model=d_model,
            elem_emb_dim=table.shape[1],
            initial_element_embeddings=table,
            padding_idx=padding_idx,
            freeze_initial_embeddings=freeze_initial_embeddings,
            hidden_dim=hidden_dim,
            dropout=dropout,
            max_elements=max_elements,
            summary_tokens=summary_tokens,
        )
        return encoder, element_to_id

    def _pad_inputs(
        self,
        element_ids: torch.Tensor,
        fractions: torch.Tensor,
        mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if element_ids.shape[1] > self.max_elements:
            raise ValueError(f"composition has {element_ids.shape[1]} elements, exceeds max_elements={self.max_elements}.")

        if mask is None:
            mask = element_ids.long().ne(self.padding_idx)
        else:
            mask = mask.bool()

        if element_ids.shape[1] == self.max_elements:
            return element_ids.long(), fractions.float(), mask

        B, N = element_ids.shape
        pad_n = self.max_elements - N
        pad_ids = torch.full((B, pad_n), self.padding_idx, dtype=element_ids.dtype, device=element_ids.device)
        pad_fractions = torch.zeros((B, pad_n), dtype=fractions.dtype, device=fractions.device)
        pad_mask = torch.zeros((B, pad_n), dtype=torch.bool, device=element_ids.device)
        return (
            torch.cat([element_ids.long(), pad_ids.long()], dim=1),
            torch.cat([fractions.float(), pad_fractions.float()], dim=1),
            torch.cat([mask, pad_mask], dim=1),
        )

    def _summary_tokens(
        self,
        element_vec: torch.Tensor,
        fractions: torch.Tensor,
        mask: torch.Tensor,
        element_tokens: torch.Tensor,
    ) -> torch.Tensor:
        mask_f = mask.to(dtype=element_vec.dtype).unsqueeze(-1)
        frac = fractions.to(dtype=element_vec.dtype).unsqueeze(-1) * mask_f
        frac_sum = torch.clamp(frac.sum(dim=1), min=1e-8)
        count = torch.clamp(mask_f.sum(dim=1), min=1.0)

        weighted_mean = (element_vec * frac).sum(dim=1) / frac_sum
        unweighted_mean = (element_vec * mask_f).sum(dim=1) / count
        centered = element_vec - weighted_mean.unsqueeze(1)
        weighted_variance = (centered.pow(2) * frac).sum(dim=1) / frac_sum

        pair_num = torch.zeros_like(weighted_mean)
        pair_den = torch.zeros((element_vec.shape[0], 1), dtype=element_vec.dtype, device=element_vec.device)
        for left in range(self.max_elements):
            for right in range(left + 1, self.max_elements):
                pair_weight = frac[:, left, :] * frac[:, right, :]
                pair_base = torch.cat(
                    [
                        element_vec[:, left, :] * element_vec[:, right, :],
                        torch.abs(element_vec[:, left, :] - element_vec[:, right, :]),
                        element_vec[:, left, :] + element_vec[:, right, :],
                    ],
                    dim=-1,
                )
                pair_num = pair_num + pair_weight * self.pair_interaction(pair_base)
                pair_den = pair_den + pair_weight
        pair_interaction = pair_num / torch.clamp(pair_den, min=1e-8)

        frac_values = fractions.to(dtype=element_vec.dtype) * mask.to(dtype=element_vec.dtype)
        safe_frac = torch.clamp(frac_values, min=1e-8)
        active = mask.bool()
        max_frac = torch.where(active, frac_values, torch.full_like(frac_values, -1.0)).max(dim=1, keepdim=True).values
        min_frac = torch.where(active, frac_values, torch.full_like(frac_values, 2.0)).min(dim=1, keepdim=True).values
        max_frac = torch.clamp(max_frac, min=0.0)
        min_frac = torch.where(min_frac > 1.0, torch.zeros_like(min_frac), min_frac)
        entropy = -(frac_values * torch.log(safe_frac)).sum(dim=1, keepdim=True)
        sum_sq = frac_values.pow(2).sum(dim=1, keepdim=True)
        binary_mix = 1.0 - sum_sq
        fraction_features = torch.cat(
            [
                frac_values.sum(dim=1, keepdim=True),
                max_frac,
                min_frac,
                entropy,
                sum_sq,
                binary_mix,
            ],
            dim=1,
        )
        fraction_shape = self.fraction_summary(fraction_features)

        scores = self.attention_score(element_tokens).squeeze(-1)
        scores = scores.masked_fill(~mask.bool(), torch.finfo(scores.dtype).min)
        empty_rows = ~mask.bool().any(dim=1)
        if bool(empty_rows.any()):
            scores = scores.clone()
            scores[empty_rows, 0] = 0.0
        attention_weights = torch.softmax(scores, dim=1).unsqueeze(-1)
        attention_summary = (element_tokens * attention_weights).sum(dim=1)

        summaries = torch.stack(
            [
                weighted_mean,
                unweighted_mean,
                weighted_variance,
                pair_interaction,
                fraction_shape,
                attention_summary,
            ],
            dim=1,
        )
        summaries = self.summary_refiner(summaries + self.summary_type_embedding.unsqueeze(0))
        return self.summary_norm(summaries)

    def forward(
        self,
        element_ids: torch.Tensor,
        fractions: torch.Tensor,
        mask: torch.Tensor | None = None,
        *,
        return_padding_mask: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if fractions.dim() != 2:
            raise ValueError("fractions must be [B, N].")
        if element_ids.shape != fractions.shape:
            raise ValueError("element_ids and fractions must have the same [B, N] shape.")

        element_ids, fractions, mask = self._pad_inputs(element_ids, fractions, mask)
        element_vec = self.element_projector(self.elem_emb(element_ids))
        fraction_vec = self.value_encoder(fractions)
        weighted_element = element_vec * fractions.unsqueeze(-1)
        element_tokens = self.fusion(torch.cat([element_vec, fraction_vec, weighted_element], dim=-1))
        element_tokens = self.output_norm(element_tokens)
        element_tokens = element_tokens * mask.to(dtype=element_tokens.dtype).unsqueeze(-1)

        summary_tokens = self._summary_tokens(element_vec, fractions, mask, element_tokens)
        tokens = torch.cat([element_tokens, summary_tokens], dim=1)
        element_padding = ~mask.bool()
        summary_padding = torch.zeros(
            (element_padding.shape[0], self.summary_tokens),
            dtype=torch.bool,
            device=element_padding.device,
        )
        padding_mask = torch.cat([element_padding, summary_padding], dim=1)
        if return_padding_mask:
            return tokens, padding_mask
        return tokens
