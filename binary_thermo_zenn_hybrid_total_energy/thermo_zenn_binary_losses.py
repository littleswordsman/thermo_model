#!/usr/bin/env python
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from thermo_zenn_binary_model import R_GAS_CONSTANT


def boltzmann_density_from_energy(g: torch.Tensor, t_kelvin: torch.Tensor, weights: torch.Tensor, alpha: float) -> torch.Tensor:
    tau = torch.clamp(alpha * R_GAS_CONSTANT * t_kelvin, min=1e-6)
    shifted = g - g.min(dim=1, keepdim=True).values
    log_num = -shifted / tau
    log_z = torch.logsumexp(log_num + torch.log(weights), dim=1, keepdim=True)
    return torch.exp(log_num - log_z)


def js_density_loss(p_target: torch.Tensor, p_model: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    eps = 1e-12
    p_target = torch.clamp(p_target, min=eps)
    p_model = torch.clamp(p_model, min=eps)
    mixture = 0.5 * (p_target + p_model)
    kl_target = torch.sum(weights * p_target * torch.log(p_target / mixture), dim=1)
    kl_model = torch.sum(weights * p_model * torch.log(p_model / mixture), dim=1)
    return torch.mean(0.5 * (kl_target + kl_model))


def scaled_huber_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    scale: torch.Tensor | float,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    if mask is not None:
        pred = pred[mask]
        target = target[mask]
        if isinstance(scale, torch.Tensor) and scale.numel() > 1:
            scale = scale[mask]
    if pred.numel() == 0:
        return torch.zeros((), dtype=target.dtype, device=target.device)
    if isinstance(scale, torch.Tensor) and scale.numel() > 1:
        scale_val = scale.clamp(min=1e-12)
    else:
        scale_val = max(float(scale), 1e-12)
    scaled = (pred - target) / scale_val
    return torch.nn.functional.smooth_l1_loss(scaled, torch.zeros_like(scaled), beta=1.0, reduction="mean")


def total_energy_loss(g_total_pred: torch.Tensor, g_total_target: torch.Tensor, energy_scale: torch.Tensor | float) -> torch.Tensor:
    return scaled_huber_loss(g_total_pred, g_total_target, energy_scale)


def mix_energy_loss(g_mix_pred: torch.Tensor, g_mix_ref: torch.Tensor, mix_scale: torch.Tensor | float) -> torch.Tensor:
    return scaled_huber_loss(g_mix_pred, g_mix_ref, mix_scale)


def baseline_curve_loss(g_base_pred: torch.Tensor, g_baseline_ref: torch.Tensor, energy_scale: torch.Tensor | float) -> torch.Tensor:
    return scaled_huber_loss(g_base_pred, g_baseline_ref, energy_scale)


def endpoint_pair_loss(
    g_left_pred: torch.Tensor,
    g_right_pred: torch.Tensor,
    g_left_ref: torch.Tensor,
    g_right_ref: torch.Tensor,
    energy_scale: torch.Tensor | float,
) -> torch.Tensor:
    pred = torch.cat([g_left_pred.reshape(-1, 1), g_right_pred.reshape(-1, 1)], dim=0)
    target = torch.cat([g_left_ref.reshape(-1, 1), g_right_ref.reshape(-1, 1)], dim=0)
    return scaled_huber_loss(pred, target, energy_scale)


def lower_hull_vertices_np(x: np.ndarray, g: np.ndarray) -> list[int]:
    hull: list[int] = []
    for idx in range(x.size):
        while len(hull) >= 2:
            i, j = hull[-2], hull[-1]
            s1 = (g[j] - g[i]) / max(x[j] - x[i], 1e-12)
            s2 = (g[idx] - g[j]) / max(x[idx] - x[j], 1e-12)
            if s2 <= s1:
                hull.pop()
            else:
                break
        hull.append(idx)
    return hull


def lower_hull_envelope_np(x_grid: np.ndarray, g_stack: np.ndarray) -> np.ndarray:
    _, n_t, n_x = g_stack.shape
    envelope = np.empty((n_t, n_x), dtype=np.float64)
    for ti in range(n_t):
        min_g = np.min(g_stack[:, ti, :], axis=0)
        hull = lower_hull_vertices_np(x_grid, min_g)
        if len(hull) == 1:
            envelope[ti, :] = min_g[hull[0]]
            continue
        for left, right in zip(hull[:-1], hull[1:]):
            slope = (min_g[right] - min_g[left]) / max(x_grid[right] - x_grid[left], 1e-12)
            envelope[ti, left : right + 1] = min_g[left] + slope * (x_grid[left : right + 1] - x_grid[left])
        if hull[0] > 0:
            envelope[ti, : hull[0]] = envelope[ti, hull[0]]
        if hull[-1] < n_x - 1:
            envelope[ti, hull[-1] + 1 :] = envelope[ti, hull[-1]]
    return envelope


def lower_hull_above_loss(g_pred: torch.Tensor, batch: dict, energy_scale: torch.Tensor | float, margin: float) -> torch.Tensor:
    target_hull = batch["target_hull"]
    violations = torch.relu(target_hull.unsqueeze(0) - g_pred + margin)
    scale_val = max(float(energy_scale), 1e-12) if not isinstance(energy_scale, torch.Tensor) else energy_scale.clamp(min=1e-12)
    return torch.mean((violations / scale_val).pow(2))


def load_boundary_constraints(path: Path | None) -> list[dict]:
    if path is None:
        return []
    if not path.exists():
        print(f"Warning: boundary file {path} does not exist; boundary loss disabled.")
        return []
    df = pd.read_csv(path)
    required = {"system", "temperature", "phase_left", "x_left", "phase_right", "x_right"}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"{path} is missing boundary columns: {sorted(missing)}")
    rows = []
    for _, row in df.dropna(subset=list(required)).iterrows():
        rows.append(
            {
                "system": str(row["system"]),
                "temperature": float(row["temperature"]),
                "phase_left": str(row["phase_left"]),
                "x_left": float(row["x_left"]),
                "phase_right": str(row["phase_right"]),
                "x_right": float(row["x_right"]),
            }
        )
    return rows


def _finite_slope(g_line: torch.Tensor, x_grid: torch.Tensor, idx: int) -> torch.Tensor:
    if idx <= 0:
        return (g_line[1] - g_line[0]) / torch.clamp(x_grid[1] - x_grid[0], min=1e-8)
    if idx >= g_line.numel() - 1:
        return (g_line[-1] - g_line[-2]) / torch.clamp(x_grid[-1] - x_grid[-2], min=1e-8)
    return (g_line[idx + 1] - g_line[idx - 1]) / torch.clamp(x_grid[idx + 1] - x_grid[idx - 1], min=1e-8)


def boundary_tangent_loss(
    g_pred: torch.Tensor,
    batch: dict,
    boundary_constraints: list[dict],
    energy_scale: torch.Tensor | float,
) -> torch.Tensor:
    matched = [row for row in boundary_constraints if row["system"] == batch["system"]]
    if not matched:
        return torch.zeros((), dtype=g_pred.dtype, device=g_pred.device)

    phase_index = {name: idx for idx, name in enumerate(batch["phase_names"])}
    losses = []
    x_np = batch["x_grid_np"]
    t_np = batch["t_grid_np"]
    for row in matched:
        if row["phase_left"] not in phase_index or row["phase_right"] not in phase_index:
            continue
        if abs(row["x_right"] - row["x_left"]) < 1e-12:
            continue
        ti = int(np.argmin(np.abs(t_np - row["temperature"])))
        li = phase_index[row["phase_left"]]
        ri = phase_index[row["phase_right"]]
        xi_l = int(np.argmin(np.abs(x_np - row["x_left"])))
        xi_r = int(np.argmin(np.abs(x_np - row["x_right"])))
        chord = (g_pred[ri, ti, xi_r] - g_pred[li, ti, xi_l]) / (row["x_right"] - row["x_left"])
        slope_l = _finite_slope(g_pred[li, ti], batch["x_grid"], xi_l)
        slope_r = _finite_slope(g_pred[ri, ti], batch["x_grid"], xi_r)
        losses.append((slope_l - chord).pow(2) + (slope_r - chord).pow(2))

    if not losses:
        return torch.zeros((), dtype=g_pred.dtype, device=g_pred.device)
    scale_val = max(float(energy_scale), 1e-12) if not isinstance(energy_scale, torch.Tensor) else energy_scale.clamp(min=1e-12)
    return torch.stack(losses).mean() / (scale_val ** 2)
