#!/usr/bin/env python
from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from thermo_zenn_binary_losses import lower_hull_envelope_np


PHASE_LONG_KEYS = {
    "pair_element_ids",
    "phase_id",
    "pearson_letters_id",
    "space_group_char_ids",
    "model_type_id",
    "model_n_sublattices_id",
    "sublattice_species_ids",
}
PHASE_BOOL_KEYS = {
    "pair_mask",
    "has_pearson_number",
    "space_group_mask",
    "has_space_group",
    "sublattice_species_mask",
    "has_sublattice",
    "has_sublattice_n",
}


def tensor(array: np.ndarray, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    return torch.as_tensor(array, dtype=dtype, device=device)


def optional_tensor(array: np.ndarray | None, dtype: torch.dtype, device: torch.device) -> torch.Tensor | None:
    if array is None:
        return None
    return tensor(np.asarray(array), dtype, device)


def _trapezoid_weights(x: np.ndarray) -> np.ndarray:
    if x.ndim != 1 or x.size < 2:
        return np.ones_like(x, dtype=np.float64)
    weights = np.empty_like(x, dtype=np.float64)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights


def phase_arrays_to_tensors(phase_chunks: dict[str, list[np.ndarray]], dtype: torch.dtype, device: torch.device) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for key, chunks in phase_chunks.items():
        arr = np.concatenate(chunks, axis=0)
        if key in PHASE_LONG_KEYS:
            out[key] = torch.as_tensor(arr, dtype=torch.long, device=device)
        elif key in PHASE_BOOL_KEYS:
            out[key] = torch.as_tensor(arr, dtype=torch.bool, device=device)
        else:
            out[key] = torch.as_tensor(arr, dtype=dtype, device=device)
    return out


def make_grid_batch(items: list[dict], dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    if not items:
        raise ValueError("items must not be empty.")
    phase_item_chunks: dict[str, list[np.ndarray]] = {key: [] for key in items[0]["encoded_phase"]}
    phase_row_index_chunks: list[np.ndarray] = []
    flat_item_index_chunks: list[np.ndarray] = []
    flat_temp_index_chunks: list[np.ndarray] = []
    flat_x_index_chunks: list[np.ndarray] = []

    for item_idx, item in enumerate(items):
        n_t = int(item["n_t"])
        n_x = int(item["n_x"])
        n_flat = n_t * n_x
        for key, value in item["encoded_phase"].items():
            phase_item_chunks[key].append(np.expand_dims(np.asarray(value), axis=0))
        phase_row_index_chunks.append(np.full((n_flat,), item_idx, dtype=np.int64))
        flat_item_index_chunks.append(np.full((n_flat,), item_idx, dtype=np.int64))
        flat_temp_index_chunks.append(np.repeat(np.arange(n_t, dtype=np.int64), n_x))
        flat_x_index_chunks.append(np.tile(np.arange(n_x, dtype=np.int64), n_t))

    t_kelvin_flat = tensor(np.concatenate([item["t_kelvin_flat"] for item in items], axis=0), dtype, device)
    t_norm_flat = tensor(np.concatenate([item["t_norm_flat"] for item in items], axis=0), dtype, device)

    # Per-phase-type IDs: tile each item's phase_type_id across its flat rows
    phase_type_ids_chunks: list[np.ndarray] = []
    for item in items:
        n_flat = int(item["n_t"] * item["n_x"])
        phase_type_ids_chunks.append(np.full((n_flat, 1), int(item.get("phase_type_id", 2)), dtype=np.int64))

    return {
        "items": items,
        "element_ids": torch.as_tensor(
            np.concatenate([item["element_ids_flat"] for item in items], axis=0),
            dtype=torch.long,
            device=device,
        ),
        "fractions": tensor(np.concatenate([item["fractions_flat"] for item in items], axis=0), dtype, device),
        "composition_mask": torch.as_tensor(
            np.concatenate([item["composition_mask_flat"] for item in items], axis=0),
            dtype=torch.bool,
            device=device,
        ),
        "T_kelvin": t_kelvin_flat,
        "T_norm": t_norm_flat,
        "x_norm": tensor(np.concatenate([item["x_norm_flat"] for item in items], axis=0), dtype, device),
        "x_abs": tensor(np.concatenate([item["x_abs_flat"] for item in items], axis=0), dtype, device),
        "x_min_flat": tensor(np.concatenate([item["x_min_flat"] for item in items], axis=0), dtype, device),
        "x_den_flat": tensor(np.concatenate([item["x_den_flat"] for item in items], axis=0), dtype, device),
        "t_kelvin_flat": t_kelvin_flat,
        "mix_shape_factor": tensor(np.concatenate([item["mix_shape_factor_flat"] for item in items], axis=0), dtype, device),
        "flat_item_index": torch.as_tensor(np.concatenate(flat_item_index_chunks, axis=0), dtype=torch.long, device=device),
        "flat_temp_index": torch.as_tensor(np.concatenate(flat_temp_index_chunks, axis=0), dtype=torch.long, device=device),
        "flat_x_index": torch.as_tensor(np.concatenate(flat_x_index_chunks, axis=0), dtype=torch.long, device=device),
        "phase_item": phase_arrays_to_tensors(phase_item_chunks, dtype, device),
        "phase_row_index": torch.as_tensor(np.concatenate(phase_row_index_chunks, axis=0), dtype=torch.long, device=device),
        "phase_type_ids_flat": torch.as_tensor(np.concatenate(phase_type_ids_chunks, axis=0), dtype=torch.long, device=device),
    }


def make_baseline_batch(items: list[dict], dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    if not items:
        raise ValueError("items must not be empty.")
    phase_item_chunks: dict[str, list[np.ndarray]] = {key: [] for key in items[0]["encoded_phase"]}
    phase_row_index_chunks: list[np.ndarray] = []
    baseline_item_index_chunks: list[np.ndarray] = []
    t_kelvin_chunks: list[np.ndarray] = []
    t_norm_chunks: list[np.ndarray] = []

    baseline_phase_type_ids_chunks: list[np.ndarray] = []

    for item_idx, item in enumerate(items):
        n_t = int(item["n_t"])
        for key, value in item["encoded_phase"].items():
            phase_item_chunks[key].append(np.expand_dims(np.asarray(value), axis=0))
        phase_row_index_chunks.append(np.full((n_t,), item_idx, dtype=np.int64))
        baseline_item_index_chunks.append(np.full((n_t,), item_idx, dtype=np.int64))
        t_kelvin_chunks.append(item["t_grid"][:, None].astype(np.float32))
        t_norm_chunks.append(item["t_norm_grid"][:, None].astype(np.float32))
        baseline_phase_type_ids_chunks.append(np.full((n_t, 1), int(item.get("phase_type_id", 2)), dtype=np.int64))

    return {
        "baseline_T_kelvin": tensor(np.concatenate(t_kelvin_chunks, axis=0), dtype, device),
        "baseline_T_norm": tensor(np.concatenate(t_norm_chunks, axis=0), dtype, device),
        "baseline_phase_item": phase_arrays_to_tensors(phase_item_chunks, dtype, device),
        "baseline_phase_row_index": torch.as_tensor(
            np.concatenate(phase_row_index_chunks, axis=0),
            dtype=torch.long,
            device=device,
        ),
        "baseline_item_index": torch.as_tensor(
            np.concatenate(baseline_item_index_chunks, axis=0),
            dtype=torch.long,
            device=device,
        ),
        "baseline_phase_type_ids": torch.as_tensor(
            np.concatenate(baseline_phase_type_ids_chunks, axis=0),
            dtype=torch.long,
            device=device,
        ),
    }


def make_precomputed_train_batch(items: list[dict], dtype: torch.dtype, device: torch.device) -> dict[str, Any]:
    grid_batch = make_grid_batch(items, dtype, device)
    baseline_batch = make_baseline_batch(items, dtype, device)
    batch = {**grid_batch, **baseline_batch}

    item_tensors = []
    baseline_to_grid_index_chunks: list[np.ndarray] = []
    baseline_row_start = 0
    for item in items:
        n_t = int(item["n_t"])
        n_x = int(item["n_x"])
        baseline_row_end = baseline_row_start + n_t
        baseline_to_grid_index_chunks.append(baseline_row_start + np.repeat(np.arange(n_t, dtype=np.int64), n_x))
        item_tensors.append(
            {
                "n_t": n_t,
                "n_x": n_x,
                "phase_type_id": int(item.get("phase_type_id", 2)),
                "g_total_target": tensor(item["g_grid"], dtype, device),
                "g_baseline_ref": optional_tensor(item["g_baseline_ref_grid"], dtype, device),
                "g_mix_ref": optional_tensor(item["g_mix_ref_grid"], dtype, device),
                "g_left_ref": optional_tensor(None if item["g_left_ref"] is None else item["g_left_ref"][:, None], dtype, device),
                "g_right_ref": optional_tensor(None if item["g_right_ref"] is None else item["g_right_ref"][:, None], dtype, device),
                "p_target": optional_tensor(item["p_target"], dtype, device),
                "weights": optional_tensor(None if item["weights"] is None else item["weights"][None, :], dtype, device),
                "t_kelvin_grid": tensor(item["t_grid"][:, None], dtype, device),
                "has_mix_supervision": bool(item["has_mix_supervision"]),
                "is_single_x_phase": bool(item["is_single_x_phase"]),
                "baseline_row_start": baseline_row_start,
                "baseline_row_end": baseline_row_end,
            }
        )
        baseline_row_start = baseline_row_end

    batch["item_tensors"] = item_tensors
    batch["baseline_to_grid_index"] = torch.as_tensor(
        np.concatenate(baseline_to_grid_index_chunks, axis=0),
        dtype=torch.long,
        device=device,
    )
    return batch


def _build_constraint_runtime_item(item: dict, x_common: np.ndarray, common_t_np: np.ndarray, t_min: float, t_max: float) -> dict:
    t_index = {float(t): i for i, t in enumerate(item["t_grid"])}
    selected_t_idx = [t_index[float(t)] for t in common_t_np]
    g_common = np.vstack([np.interp(x_common, item["x_grid"], item["g_grid"][ti]) for ti in selected_t_idx])
    if item.get("g_left_ref") is not None and item.get("g_right_ref") is not None:
        g_left_ref = np.asarray(item["g_left_ref"], dtype=np.float64)[selected_t_idx]
        g_right_ref = np.asarray(item["g_right_ref"], dtype=np.float64)[selected_t_idx]
    else:
        g_left_ref = g_common[:, 0].astype(np.float64)
        g_right_ref = g_common[:, -1].astype(np.float64)
    g_baseline_ref_grid = (1.0 - x_common[None, :]) * g_left_ref[:, None] + x_common[None, :] * g_right_ref[:, None]
    g_mix_ref_grid = g_common - g_baseline_ref_grid
    x_min = float(x_common.min())
    x_den = float(x_common.max() - x_common.min())
    x_norm = (x_common - x_min) / x_den if x_den > 0 else np.zeros_like(x_common)
    t_den = t_max - t_min
    t_norm = (common_t_np - t_min) / t_den if t_den > 0 else np.zeros_like(common_t_np)
    xx_abs, tt_norm = np.meshgrid(x_common, t_norm)
    xx_norm, _ = np.meshgrid(x_norm, t_norm)
    mix_shape = x_norm * (1.0 - x_norm) if x_den > 0 else np.ones_like(x_norm)
    mix_shape_grid, _ = np.meshgrid(mix_shape, t_norm)
    n_t = int(common_t_np.size)
    n_x = int(x_common.size)
    n_flat = n_t * n_x

    return {
        "system": item["system"],
        "phase": item["phase"],
        "phase_type": item.get("phase_type", "SOLID"),
        "phase_type_id": int(item.get("phase_type_id", 2)),
        "encoded_phase": item["encoded_phase"],
        "element_ids": item["element_ids"],
        "x_grid": x_common.copy(),
        "t_grid": common_t_np.copy(),
        "g_grid": g_common,
        "g_left_ref": g_left_ref.astype(np.float64),
        "g_right_ref": g_right_ref.astype(np.float64),
        "g_baseline_ref_grid": g_baseline_ref_grid,
        "g_mix_ref_grid": g_mix_ref_grid,
        "weights": _trapezoid_weights(x_common),
        "p_target": None,
        "n_t": n_t,
        "n_x": n_x,
        "is_single_x_phase": bool(n_x < 2 or x_den <= 0.0),
        "has_composition_span": bool(n_x >= 2 and x_den > 0.0),
        "has_mix_supervision": bool(n_x >= 2 and x_den > 0.0),
        "x_span": x_den,
        "x_norm_grid": x_norm.astype(np.float32),
        "t_norm_grid": t_norm.astype(np.float32),
        "x_norm_flat": xx_norm.reshape(-1, 1).astype(np.float32),
        "x_abs_flat": xx_abs.reshape(-1, 1).astype(np.float32),
        "x_min_flat": np.full((n_flat, 1), x_min, dtype=np.float32),
        "x_den_flat": np.full((n_flat, 1), x_den, dtype=np.float32),
        "t_norm_flat": tt_norm.reshape(-1, 1).astype(np.float32),
        "t_kelvin_flat": np.repeat(common_t_np[:, None], n_x, axis=1).reshape(-1, 1).astype(np.float32),
        "fractions_flat": np.concatenate([1.0 - xx_abs.reshape(-1, 1), xx_abs.reshape(-1, 1)], axis=1).astype(np.float32),
        "element_ids_flat": np.tile(item["element_ids"][None, :], (n_flat, 1)).astype(np.int64),
        "composition_mask_flat": np.ones((n_flat, 2), dtype=bool),
        "mix_shape_factor_flat": mix_shape_grid.reshape(-1, 1).astype(np.float32),
    }


def _constraint_eligible_items(items: list[dict]) -> list[dict]:
    eligible = []
    for item in items:
        if not bool(item.get("has_composition_span", False)):
            continue
        if int(item.get("n_x", 0)) < 2:
            continue
        eligible.append(item)
    return eligible


def build_constraint_batch(
    items: list[dict],
    t_min: float,
    t_max: float,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Any] | None:
    eligible_items = _constraint_eligible_items(items)
    if len(eligible_items) < 2:
        return None
    common_t = sorted(
        set(eligible_items[0]["t_grid"].tolist()).intersection(*[set(item["t_grid"].tolist()) for item in eligible_items[1:]])
    )
    if not common_t:
        return None
    common_t_np = np.asarray(common_t, dtype=np.float64)
    x_min = max(float(item["x_grid"].min()) for item in eligible_items)
    x_max = min(float(item["x_grid"].max()) for item in eligible_items)
    if not x_max > x_min:
        return None
    n_x = min(int(item["n_x"]) for item in eligible_items)
    if n_x < 2:
        return None
    x_common = np.linspace(x_min, x_max, n_x, dtype=np.float64)

    runtime_items = [_build_constraint_runtime_item(item, x_common, common_t_np, t_min, t_max) for item in eligible_items]
    target_g_np = np.stack([runtime_item["g_grid"] for runtime_item in runtime_items], axis=0)
    target_hull_np = lower_hull_envelope_np(x_common, target_g_np)
    eligible_item_ids = {id(item) for item in eligible_items}
    skipped_phase_names = [item["phase"] for item in items if id(item) not in eligible_item_ids]

    batch = make_precomputed_train_batch(runtime_items, dtype, device)
    batch.update(
        {
            "system": eligible_items[0]["system"],
            "phase_names": [item["phase"] for item in eligible_items],
            "skipped_phase_names": skipped_phase_names,
            "source_phase_count": len(items),
            "eligible_phase_count": len(eligible_items),
            "n_phase": len(eligible_items),
            "n_t": int(common_t_np.size),
            "n_x": int(x_common.size),
            "x_grid_np": x_common,
            "t_grid_np": common_t_np,
            "x_grid": tensor(x_common, dtype, device),
            "target_hull": tensor(target_hull_np, dtype, device),
        }
    )
    return batch


def predict_constraint_total_g(model, batch: dict[str, Any]) -> torch.Tensor:
    outputs = model(batch)
    g_total_flat = outputs["g_total_pred"]
    n_flat = batch["n_t"] * batch["n_x"]
    return g_total_flat.reshape(batch["n_phase"], n_flat).reshape(batch["n_phase"], batch["n_t"], batch["n_x"])


def grouped_systems(systems: list[str], systems_per_batch: int, rng: random.Random, shuffle: bool) -> list[list[str]]:
    systems = list(systems)
    if shuffle:
        rng.shuffle(systems)
    return [systems[i : i + systems_per_batch] for i in range(0, len(systems), systems_per_batch)]


def precompute_epoch_batches(
    groups: list[list[str]],
    by_system: dict[str, list[dict]],
    t_min: float,
    t_max: float,
    dtype: torch.dtype,
    device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any] | None]]:
    train_batches = []
    constraint_batches: dict[str, dict[str, Any] | None] = {}
    for group in groups:
        group_items = [item for system in group for item in by_system[system]]
        train_batches.append({"systems": group, "batch": make_precomputed_train_batch(group_items, dtype, device)})
        for system in group:
            if system not in constraint_batches:
                constraint_batches[system] = build_constraint_batch(by_system[system], t_min, t_max, dtype, device)
    return train_batches, constraint_batches
