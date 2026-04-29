#!/usr/bin/env python
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from composition_encoder import CompositionEncoder
from PhaseStructuredEncoder import PhaseStructuredEncoder
from temperature_encoder import TemperatureEncoder


R_GAS_CONSTANT = 8.31446261815324


class MultiOutputNet(nn.Module):
    def __init__(self, in_features: int, width: int, out_features: int, depth: int):
        super().__init__()
        if depth < 1:
            raise ValueError("depth must be >= 1.")
        layers: list[nn.Module] = [nn.Linear(in_features, width), nn.SiLU()]
        for _ in range(depth - 1):
            layers.extend([nn.Linear(width, width), nn.SiLU()])
        layers.append(nn.Linear(width, out_features, bias=False))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class ConfigQueryCrossAttentionLayer(nn.Module):
    def __init__(self, d_model: int, *, nhead: int, ff_dim: int, dropout: float):
        super().__init__()
        self.cross_attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm_attention = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, ff_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(ff_dim, d_model),
        )
        self.norm_ff = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        config_states: torch.Tensor,
        memory: torch.Tensor,
        memory_padding_mask: torch.Tensor,
    ) -> torch.Tensor:
        attended, _ = self.cross_attention(
            config_states,
            memory,
            memory,
            key_padding_mask=memory_padding_mask,
            need_weights=False,
        )
        config_states = self.norm_attention(config_states + self.dropout(attended))
        config_states = self.norm_ff(config_states + self.dropout(self.ff(config_states)))
        return config_states


class ConfigQueryZENNBackend(nn.Module):
    """Read the fused token sequence with learned queries for hidden mixing configurations."""

    def __init__(
        self,
        *,
        d_model: int,
        num_configs: int,
        width: int,
        depth: int,
        nhead: int,
        ff_dim: int,
        dropout: float,
        cross_attention_layers: int = 2,
    ):
        super().__init__()
        self.num_configs = int(num_configs)
        if self.num_configs <= 0:
            raise ValueError("num_configs must be positive.")
        if int(cross_attention_layers) <= 0:
            raise ValueError("cross_attention_layers must be positive.")
        self.config_queries = nn.Parameter(torch.randn(self.num_configs, d_model) * 0.02)
        self.layers = nn.ModuleList(
            [
                ConfigQueryCrossAttentionLayer(
                    d_model,
                    nhead=nhead,
                    ff_dim=ff_dim,
                    dropout=dropout,
                )
                for _ in range(int(cross_attention_layers))
            ]
        )
        self.output_norm = nn.LayerNorm(d_model)
        self.head = MultiOutputNet(d_model, width, 2, depth)

    def forward(self, memory: torch.Tensor, memory_padding_mask: torch.Tensor) -> torch.Tensor:
        batch_size = memory.shape[0]
        config_states = self.config_queries.unsqueeze(0).expand(batch_size, -1, -1)
        for layer in self.layers:
            config_states = layer(config_states, memory, memory_padding_mask)
        config_states = self.output_norm(config_states)
        return self.head(config_states)


class ContextRegressionHead(nn.Module):
    """Pool a token sequence into one regression row."""

    def __init__(self, d_model: int, width: int, out_features: int, depth: int, *, nhead: int, dropout: float):
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, d_model) * 0.02)
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.head = MultiOutputNet(d_model, width, out_features, depth)

    def forward(self, memory: torch.Tensor, memory_padding_mask: torch.Tensor) -> torch.Tensor:
        batch_size = memory.shape[0]
        query = self.query.expand(batch_size, -1, -1)
        pooled, _ = self.attention(
            query,
            memory,
            memory,
            key_padding_mask=memory_padding_mask,
            need_weights=False,
        )
        pooled = self.norm(self.dropout(pooled)).squeeze(1)
        return self.head(pooled)


class ThermoZENN(nn.Module):
    """Hybrid binary Thermo-ZENN with learned baseline and mixing branches."""

    def __init__(
        self,
        *,
        d_model: int,
        element_embedding_table: torch.Tensor,
        species_embedding_table: torch.Tensor,
        vacancy_idx: int,
        num_phase: int,
        num_pearson_letters: int,
        num_model_type: int,
        num_model_n_sublattices: int,
        num_configs: int,
        width: int,
        depth: int,
        mix_energy_scale: float = 1.0,
        baseline_energy_scale: float = 1.0,
        entropy_scale: float = 1.0,
        mix_scale_per_type: list[float] | None = None,
        baseline_scale_per_type: list[float] | None = None,
        entropy_scale_per_type: list[float] | None = None,
        num_phase_types: int = 3,
        gamma: float,
        nhead: int = 4,
        transformer_layers: int = 4,
        transformer_ff_dim: int = 256,
        dropout: float = 0.1,
        phase_field_layers: int = 2,
        max_space_group_len: int = 64,
        space_group_tokens: int = 8,
        sublattice_species_tokens: int = 4,
        temperature_tokens: int = 4,
        max_composition_elements: int = 4,
        composition_summary_tokens: int = 6,
        backend_cross_attention_layers: int = 2,
        frontend_amp: str = "none",
        mix_shape_mode: str = "parabolic",
        baseline_head_width: int | None = None,
        baseline_head_depth: int | None = None,
    ):
        super().__init__()
        # Per-phase-type scales (new): stored as buffers [num_phase_types, 1]
        if mix_scale_per_type is not None:
            self.register_buffer("mix_scale_per_type",
                torch.as_tensor(mix_scale_per_type, dtype=torch.float32).reshape(-1, 1))
            self.register_buffer("baseline_scale_per_type",
                torch.as_tensor(baseline_scale_per_type, dtype=torch.float32).reshape(-1, 1))
            self.register_buffer("entropy_scale_per_type",
                torch.as_tensor(entropy_scale_per_type, dtype=torch.float32).reshape(-1, 1))
        else:
            self.mix_scale_per_type = None
            self.baseline_scale_per_type = None
            self.entropy_scale_per_type = None

        # Fallback single-value scales (backward compatible)
        self.mix_energy_scale = float(mix_energy_scale)
        self.baseline_energy_scale = float(baseline_energy_scale)
        self.entropy_scale = float(entropy_scale)
        self.gamma = float(gamma)
        self.num_configs = int(num_configs)
        if frontend_amp not in {"none", "bf16"}:
            raise ValueError("frontend_amp must be 'none' or 'bf16'.")
        if mix_shape_mode not in {"parabolic", "none"}:
            raise ValueError("mix_shape_mode must be 'parabolic' or 'none'.")
        self.frontend_amp = frontend_amp
        self.mix_shape_mode = mix_shape_mode
        baseline_head_width = width if baseline_head_width is None else int(baseline_head_width)
        baseline_head_depth = depth if baseline_head_depth is None else int(baseline_head_depth)

        self.composition_encoder = CompositionEncoder(
            num_elements=element_embedding_table.shape[0],
            d_model=d_model,
            initial_element_embeddings=element_embedding_table,
            dropout=dropout,
            max_elements=max_composition_elements,
            summary_tokens=composition_summary_tokens,
        )
        self.temperature_encoder = TemperatureEncoder(d_model=d_model, dropout=dropout, num_tokens=temperature_tokens)
        self.phase_encoder = PhaseStructuredEncoder(
            d_model=d_model,
            element_embeddings=element_embedding_table,
            species_embeddings=species_embedding_table,
            vacancy_idx=vacancy_idx,
            num_phase=num_phase,
            num_pearson_letters=num_pearson_letters,
            num_model_type=num_model_type,
            num_model_n_sublattices=num_model_n_sublattices,
            max_space_group_len=max_space_group_len,
            space_group_tokens=space_group_tokens,
            sublattice_species_tokens=sublattice_species_tokens,
            field_fusion_layers=phase_field_layers,
            field_fusion_heads=nhead,
            field_fusion_ff_dim=transformer_ff_dim,
            dropout=dropout,
        )
        self.temperature_group_norm = nn.LayerNorm(d_model)
        self.composition_group_norm = nn.LayerNorm(d_model)
        self.phase_group_norm = nn.LayerNorm(d_model)
        self.group_type_embedding = nn.Embedding(3, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=transformer_ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.fusion_transformer = nn.TransformerEncoder(layer, num_layers=transformer_layers)
        self.context_norm = nn.LayerNorm(d_model)
        self.baseline_head = ContextRegressionHead(
            d_model=d_model,
            width=baseline_head_width,
            out_features=2,
            depth=baseline_head_depth,
            nhead=nhead,
            dropout=dropout,
        )
        self.mix_head = ConfigQueryZENNBackend(
            d_model=d_model,
            num_configs=num_configs,
            width=width,
            depth=depth,
            nhead=nhead,
            ff_dim=transformer_ff_dim,
            dropout=dropout,
            cross_attention_layers=backend_cross_attention_layers,
        )

    def _frontend_autocast(self, device: torch.device):
        enabled = device.type == "cuda" and self.frontend_amp == "bf16"
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=enabled)

    def _encode_phase_rows(
        self,
        phase_input: dict[str, torch.Tensor],
        phase_row_index: torch.Tensor | None,
    ) -> torch.Tensor:
        phase_tokens_item = self.phase_encoder(phase_input)
        if phase_row_index is None:
            return phase_tokens_item
        return phase_tokens_item.index_select(0, phase_row_index.reshape(-1).long())

    def _build_context(
        self,
        *,
        temperature_tokens: torch.Tensor,
        phase_tokens: torch.Tensor,
        composition_tokens: torch.Tensor | None = None,
        composition_padding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch_size = temperature_tokens.shape[0]
        temperature_tokens = self.temperature_group_norm(temperature_tokens)
        phase_tokens = self.phase_group_norm(phase_tokens)
        temperature_tokens = temperature_tokens + self.group_type_embedding.weight[0].view(1, 1, -1)
        phase_tokens = phase_tokens + self.group_type_embedding.weight[2].view(1, 1, -1)

        parts = [temperature_tokens]
        masks = [
            torch.zeros((batch_size, temperature_tokens.shape[1]), dtype=torch.bool, device=temperature_tokens.device)
        ]
        if composition_tokens is not None:
            composition_tokens = self.composition_group_norm(composition_tokens)
            composition_tokens = composition_tokens + self.group_type_embedding.weight[1].view(1, 1, -1)
            parts.append(composition_tokens)
            if composition_padding is None:
                composition_padding = torch.zeros(
                    (batch_size, composition_tokens.shape[1]),
                    dtype=torch.bool,
                    device=composition_tokens.device,
                )
            else:
                composition_padding = composition_padding.to(device=composition_tokens.device)
            masks.append(composition_padding)
        parts.append(phase_tokens)
        masks.append(torch.zeros((batch_size, phase_tokens.shape[1]), dtype=torch.bool, device=phase_tokens.device))

        tokens = torch.cat(parts, dim=1)
        padding_mask = torch.cat(masks, dim=1)
        encoded = self.fusion_transformer(tokens, src_key_padding_mask=padding_mask)
        return self.context_norm(encoded), padding_mask

    def encode_grid_context(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        composition_tokens, composition_padding = self.composition_encoder(
            batch["element_ids"],
            batch["fractions"],
            batch["composition_mask"],
            return_padding_mask=True,
        )
        temperature_tokens = self.temperature_encoder(batch["T_kelvin"], batch["T_norm"])
        phase_tokens = self._encode_phase_rows(batch["phase_item"], batch.get("phase_row_index"))
        return self._build_context(
            temperature_tokens=temperature_tokens,
            phase_tokens=phase_tokens,
            composition_tokens=composition_tokens,
            composition_padding=composition_padding,
        )

    def encode_baseline_context(self, batch: dict[str, Any]) -> tuple[torch.Tensor, torch.Tensor]:
        temperature_tokens = self.temperature_encoder(batch["baseline_T_kelvin"], batch["baseline_T_norm"])
        phase_tokens = self._encode_phase_rows(batch["baseline_phase_item"], batch.get("baseline_phase_row_index"))
        return self._build_context(
            temperature_tokens=temperature_tokens,
            phase_tokens=phase_tokens,
        )

    def forward(self, batch: dict[str, Any], return_configs: bool = False) -> dict[str, torch.Tensor]:
        device = batch["fractions"].device
        with self._frontend_autocast(device):
            baseline_encoded, baseline_padding = self.encode_baseline_context(batch)
            grid_encoded, grid_padding = self.encode_grid_context(batch)

        baseline_encoded = baseline_encoded.float()
        grid_encoded = grid_encoded.float()
        with torch.autocast(device_type=grid_encoded.device.type, enabled=False):
            # --- Baseline head with per-phase-type scaling ---
            baseline_out = self.baseline_head(baseline_encoded, baseline_padding).float()
            if self.baseline_scale_per_type is not None and "baseline_phase_type_ids" in batch:
                b_pt_ids = batch["baseline_phase_type_ids"].reshape(-1).long()
                baseline_scale_per_row = self.baseline_scale_per_type[b_pt_ids].reshape(-1, 1).to(
                    dtype=baseline_out.dtype, device=baseline_out.device)
            else:
                baseline_scale_per_row = self.baseline_energy_scale

            g_left_pred = baseline_scale_per_row * baseline_out[..., 0:1]
            g_right_pred = baseline_scale_per_row * baseline_out[..., 1:2]

            baseline_to_grid_index = batch["baseline_to_grid_index"].reshape(-1).long()
            x_abs = batch["x_abs"].reshape(-1, 1).to(dtype=baseline_out.dtype, device=baseline_out.device)
            g_left_grid = g_left_pred.index_select(0, baseline_to_grid_index)
            g_right_grid = g_right_pred.index_select(0, baseline_to_grid_index)
            g_base_pred = (1.0 - x_abs) * g_left_grid + x_abs * g_right_grid

            # --- Mixing head with per-phase-type scaling ---
            mix_out = self.mix_head(grid_encoded, grid_padding).float()
            if self.mix_scale_per_type is not None and "phase_type_ids_flat" in batch:
                m_pt_ids = batch["phase_type_ids_flat"].reshape(-1).long()
                mix_scale_per_row = self.mix_scale_per_type[m_pt_ids].reshape(-1, 1).to(
                    dtype=mix_out.dtype, device=mix_out.device)
                ent_scale_per_row = self.entropy_scale_per_type[m_pt_ids].reshape(-1, 1).to(
                    dtype=mix_out.dtype, device=mix_out.device)
            else:
                mix_scale_per_row = self.mix_energy_scale
                ent_scale_per_row = self.entropy_scale

            mix_e = mix_scale_per_row * mix_out[..., 0]
            mix_s = ent_scale_per_row * mix_out[..., 1].pow(2)
            t_kelvin_flat = batch["t_kelvin_flat"].reshape(-1, 1).to(dtype=mix_out.dtype, device=mix_out.device)
            g_k = mix_e - t_kelvin_flat * mix_s
            rt = torch.clamp(R_GAS_CONSTANT * t_kelvin_flat, min=1e-6)
            gamma_denom = max(self.gamma * R_GAS_CONSTANT, 1e-6)
            logits = -g_k / rt - (mix_s / gamma_denom).pow(2)
            mix_p_k = torch.softmax(logits, dim=1)
            mixing_entropy = R_GAS_CONSTANT * t_kelvin_flat * torch.sum(mix_p_k * torch.log(mix_p_k + 1e-12), dim=1, keepdim=True)
            g_mix_raw = torch.sum(mix_p_k * g_k, dim=1, keepdim=True) + mixing_entropy
            if self.mix_shape_mode == "parabolic":
                shape_factor = batch["mix_shape_factor"].reshape(-1, 1).to(dtype=g_mix_raw.dtype, device=g_mix_raw.device)
                g_mix_pred = shape_factor * g_mix_raw
            else:
                g_mix_pred = g_mix_raw
            g_total_pred = g_base_pred + g_mix_pred

        outputs = {
            "g_total_pred": g_total_pred,
            "g_base_pred": g_base_pred,
            "g_mix_pred": g_mix_pred,
            "g_left_pred": g_left_pred,
            "g_right_pred": g_right_pred,
            "mix_e": mix_e,
            "mix_s": mix_s,
            "mix_p_k": mix_p_k,
        }
        if return_configs:
            outputs["mix_g_k"] = g_k
        return outputs
