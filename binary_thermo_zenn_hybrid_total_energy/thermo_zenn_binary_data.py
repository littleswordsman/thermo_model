#!/usr/bin/env python
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from composition_encoder import encode_element_symbols
from PhaseStructuredEncoder import (
    MISSING_TOKEN,
    build_calphad_species_embedding_table,
    build_categorical_vocab,
    collect_calphad_species,
    encode_phase_info_row,
)
from thermo_zenn_binary_model import R_GAS_CONSTANT


X_SPAN_TOL = 1e-12

# --- Phase type classification for per-phase-type scaling ---
PHASE_TYPE_LIQUID = "LIQUID"
PHASE_TYPE_GAS = "GAS"
PHASE_TYPE_SOLID = "SOLID"

PHASE_TYPE_TO_ID = {PHASE_TYPE_LIQUID: 0, PHASE_TYPE_GAS: 1, PHASE_TYPE_SOLID: 2}
PHASE_TYPE_NAMES = [PHASE_TYPE_LIQUID, PHASE_TYPE_GAS, PHASE_TYPE_SOLID]
NUM_PHASE_TYPES = 3


def classify_phase(phase_name: str) -> str:
    """Map a phase name to one of three coarse types: LIQUID, GAS, SOLID."""
    p = str(phase_name).strip().upper()
    if p == "LIQUID":
        return PHASE_TYPE_LIQUID
    if p == "GAS":
        return PHASE_TYPE_GAS
    return PHASE_TYPE_SOLID


def compute_per_phase_type_scales(
    datasets: list[dict],
    mean_t: float,
) -> dict[str, dict[str, float]]:
    """Compute total / mix / baseline / entropy scale per phase type.

    Returns dict like:
        {"LIQUID": {"total": ..., "mix": ..., "baseline": ..., "entropy": ...}, ...}
    """
    from train_thermo_zenn_binary import _safe_std  # local import to avoid circular

    scales: dict[str, dict[str, float]] = {}
    for pt_name in PHASE_TYPE_NAMES:
        items = [d for d in datasets if d.get("phase_type") == pt_name]
        if not items:
            continue

        total_scale = _safe_std([d["g_grid"] for d in items], fallback=1.0)
        mix_items = [d for d in items if d["has_mix_supervision"] and d.get("g_mix_ref_grid") is not None]
        mix_scale = _safe_std([d["g_mix_ref_grid"] for d in mix_items], fallback=total_scale)
        baseline_scale = _safe_std(
            [d["g_baseline_ref_grid"] for d in mix_items],
            fallback=total_scale,
        )
        entropy_scale = mix_scale / max(mean_t, 1.0)

        scales[pt_name] = {
            "total": total_scale,
            "mix": mix_scale,
            "baseline": baseline_scale,
            "entropy": entropy_scale,
        }

    # Ensure all three types have entries (fallback to global if missing)
    for pt_name in PHASE_TYPE_NAMES:
        if pt_name not in scales:
            if scales:
                # Use the first available type's scales as fallback
                fallback = next(iter(scales.values()))
                scales[pt_name] = dict(fallback)
            else:
                scales[pt_name] = {"total": 1.0, "mix": 1.0, "baseline": 1.0, "entropy": 1.0}

    return scales


def parse_pair_from_folder(folder_name: str) -> list[str]:
    elements = re.findall(r"[A-Z][a-z]?", folder_name)
    if len(elements) != 2:
        raise ValueError(f"Cannot parse binary pair folder name: {folder_name}")
    return elements


def _split_cli_values(values: list[str] | None) -> list[str]:
    if not values:
        return []
    tokens: list[str] = []
    for value in values:
        tokens.extend(token for token in re.split(r"[\s,]+", str(value).strip()) if token)
    return tokens


def _canonical_pair(elements: tuple[str, str] | list[str]) -> tuple[str, str]:
    if len(elements) != 2:
        raise ValueError(f"Expected a binary pair, got: {elements}")
    return tuple(sorted((str(elements[0]), str(elements[1]))))


def parse_include_elements(values: list[str] | None) -> set[str]:
    return set(_split_cli_values(values))


def parse_exclude_pairs(values: list[str] | None) -> set[tuple[str, str]]:
    pairs: set[tuple[str, str]] = set()
    for token in _split_cli_values(values):
        if "-" in token:
            parts = [part for part in token.split("-") if part]
        else:
            parts = parse_pair_from_folder(token)
        if len(parts) != 2:
            raise ValueError(f"Cannot parse excluded binary pair: {token}")
        pairs.add(_canonical_pair(parts))
    return pairs


def phase_from_file(path: Path) -> str:
    stem = path.stem
    if "_" not in stem:
        raise ValueError(f"Cannot parse phase name from file: {path}")
    return stem.split("_", 1)[1]


def trapezoid_weights(x: np.ndarray) -> np.ndarray:
    if x.ndim != 1 or x.size < 2:
        return np.ones_like(x, dtype=np.float64)
    weights = np.empty_like(x, dtype=np.float64)
    weights[0] = 0.5 * (x[1] - x[0])
    weights[-1] = 0.5 * (x[-1] - x[-2])
    weights[1:-1] = 0.5 * (x[2:] - x[:-2])
    return weights


def linspace_indices(size: int, count: int | None) -> np.ndarray:
    if count is None or count == 0 or count >= size:
        return np.arange(size, dtype=np.int64)
    if count < 2:
        raise ValueError("Requested point count must be >= 2.")
    return np.unique(np.rint(np.linspace(0, size - 1, count)).astype(np.int64))


def prepare_phase_dataframe(df: pd.DataFrame, x_col: str, t_col: str, g_col: str, source: Path) -> pd.DataFrame:
    df = df.dropna(subset=[x_col, t_col, g_col]).copy()
    if df.empty:
        return df
    duplicate = df.duplicated(subset=[t_col, x_col], keep=False)
    if bool(duplicate.any()):
        before = len(df)
        idx = df.groupby([t_col, x_col], sort=False)[g_col].idxmin()
        df = df.loc[idx].copy()
        print(f"preprocess {source}: removed {before - len(df)} duplicate rows by min {g_col}")
    df = df.sort_values([t_col, x_col], kind="mergesort").reset_index(drop=True)
    counts = df.groupby(t_col, sort=True).size()
    if counts.empty:
        raise ValueError(f"{source} has no valid rows.")
    if counts.nunique() != 1:
        print(
            f"preprocess {source}: irregular grid accepted; per-temperature count range "
            f"{int(counts.min())}..{int(counts.max())}; values will be interpolated onto a shared x grid"
        )
    return df


def build_phase_grids(
    df: pd.DataFrame,
    *,
    x_col: str,
    t_col: str,
    g_col: str,
    num_temp_points: int | None,
    num_x_points: int | None,
    source: Path,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grouped = [(float(t), group[[x_col, g_col]].to_numpy(np.float64)) for t, group in df.groupby(t_col, sort=True)]
    if not grouped:
        raise ValueError(f"{source} has no valid temperature groups.")

    t_idx = linspace_indices(len(grouped), num_temp_points)
    selected = [grouped[int(i)] for i in t_idx]
    t_grid = np.asarray([t for t, _ in selected], dtype=np.float64)

    min_count = int(min(values.shape[0] for _, values in selected))
    requested_x = num_x_points if num_x_points not in (None, 0) else min_count
    n_x = min(int(requested_x), min_count)
    if n_x < 1:
        raise ValueError(f"{source} has no usable composition points.")

    x_mins = np.asarray([values[:, 0].min() for _, values in selected], dtype=np.float64)
    x_maxs = np.asarray([values[:, 0].max() for _, values in selected], dtype=np.float64)
    overlap_min = float(np.max(x_mins))
    overlap_max = float(np.min(x_maxs))
    global_min = float(np.min(x_mins))
    global_max = float(np.max(x_maxs))
    if overlap_max > overlap_min:
        x_grid = np.linspace(overlap_min, overlap_max, n_x, dtype=np.float64)
    elif np.isclose(global_min, global_max):
        x_grid = np.asarray([0.5 * (global_min + global_max)], dtype=np.float64)
    else:
        print(
            f"preprocess {source}: no common x interval across selected temperatures; "
            f"using global x range with endpoint extension"
        )
        x_grid = np.linspace(global_min, global_max, n_x, dtype=np.float64)

    g_rows = []
    g_left = []
    g_right = []
    for _, values in selected:
        x_values = values[:, 0]
        g_values = values[:, 1]
        order = np.argsort(x_values, kind="mergesort")
        x_values = x_values[order]
        g_values = g_values[order]
        if np.any(np.diff(x_values) <= 0.0):
            raise ValueError(f"{source} x grid is not strictly increasing after duplicate removal.")
        g_rows.append(np.interp(x_grid, x_values, g_values))
        g_left.append(float(g_values[0]))
        g_right.append(float(g_values[-1]))

    return x_grid, t_grid, np.vstack(g_rows), np.asarray(g_left), np.asarray(g_right)


@dataclass(frozen=True)
class PhaseResources:
    phase_info: pd.DataFrame
    phase_lookup: dict[tuple[str, str], pd.Series]
    phase_vocab: dict[str, int]
    pearson_letters_vocab: dict[str, int]
    model_type_vocab: dict[str, int]
    model_n_sublattices_vocab: dict[str, int]
    species_to_id: dict[str, int]
    species_embedding_table: torch.Tensor
    vacancy_idx: int


@dataclass(frozen=True)
class DataRecord:
    path: Path
    pair: str
    pair_elements: tuple[str, str]
    phase: str
    phase_row: pd.Series | None
    encoded_phase: dict[str, Any]


def load_phase_resources(
    phase_info_path: Path,
    element_to_id: dict[str, int],
    element_embedding_table: torch.Tensor,
) -> PhaseResources:
    phase_info = pd.read_csv(phase_info_path)
    required = {
        "pair",
        "phase",
        "pearson_letters",
        "pearson_number",
        "space_group",
        "model_type",
        "model_n_sublattices",
        "model_sublattice_1",
        "model_sublattice_n_1",
        "model_sublattice_2",
        "model_sublattice_n_2",
        "model_sublattice_3",
        "model_sublattice_n_3",
        "model_sublattice_4",
        "model_sublattice_n_4",
        "model_sublattice_5",
        "model_sublattice_n_5",
    }
    missing = required.difference(phase_info.columns)
    if missing:
        raise ValueError(f"Missing phase-info columns: {sorted(missing)}")

    phase_lookup = {(str(row["pair"]), str(row["phase"])): row for _, row in phase_info.iterrows()}
    species_tokens = collect_calphad_species(phase_info)
    species_embedding_table, species_to_id, vacancy_idx = build_calphad_species_embedding_table(
        species_tokens,
        element_to_id,
        element_embedding_table,
    )
    return PhaseResources(
        phase_info=phase_info,
        phase_lookup=phase_lookup,
        phase_vocab=build_categorical_vocab(phase_info["phase"]),
        pearson_letters_vocab=build_categorical_vocab(phase_info["pearson_letters"]),
        model_type_vocab=build_categorical_vocab(phase_info["model_type"]),
        model_n_sublattices_vocab=build_categorical_vocab(phase_info["model_n_sublattices"].astype("Int64").astype(str)),
        species_to_id=species_to_id,
        species_embedding_table=species_embedding_table,
        vacancy_idx=vacancy_idx,
    )


def discover_records(
    data_root: Path,
    resources: PhaseResources,
    element_to_id: dict[str, int],
    *,
    max_space_group_len: int,
    max_species_per_sublattice: int,
    max_files: int = 0,
) -> list[DataRecord]:
    records: list[DataRecord] = []
    missing_phase_info: list[tuple[str, str, str]] = []
    files = sorted(data_root.glob("*/*.parquet"))
    if max_files:
        files = files[:max_files]

    for path in files:
        elements = tuple(parse_pair_from_folder(path.parent.name))
        pair = "-".join(elements)
        phase = phase_from_file(path)
        row = resources.phase_lookup.get((pair, phase))
        if row is None:
            missing_phase_info.append((pair, phase, str(path)))
        encoded_phase = encode_phase_info_row(
            row,
            pair_elements=list(elements),
            element_to_id=element_to_id,
            phase_vocab=resources.phase_vocab,
            pearson_letters_vocab=resources.pearson_letters_vocab,
            model_type_vocab=resources.model_type_vocab,
            model_n_sublattices_vocab=resources.model_n_sublattices_vocab,
            species_to_id=resources.species_to_id,
            max_space_group_len=max_space_group_len,
            max_species_per_sublattice=max_species_per_sublattice,
        )
        records.append(DataRecord(path, pair, elements, phase, row, encoded_phase))

    if missing_phase_info:
        print(f"warning: {len(missing_phase_info)} parquet files have no phase-info row; using missing tokens.")
        for pair, phase, path in missing_phase_info[:20]:
            print(f"  missing phase_info: {pair} {phase} {path}")
    if not records:
        raise RuntimeError(f"No parquet files found under {data_root}")
    return records


def filter_records_by_pair(
    records: list[DataRecord],
    max_train_pairs: int,
    include_elements_arg: list[str] | None = None,
    exclude_pairs_arg: list[str] | None = None,
) -> tuple[list[DataRecord], list[str], dict[str, Any]]:
    include_elements = parse_include_elements(include_elements_arg)
    exclude_pairs = parse_exclude_pairs(exclude_pairs_arg)
    excluded_pairs_present = sorted(
        {
            record.pair
            for record in records
            if _canonical_pair(record.pair_elements) in exclude_pairs
        }
    )
    if include_elements:
        records = [record for record in records if set(record.pair_elements).issubset(include_elements)]
    if exclude_pairs:
        records = [record for record in records if _canonical_pair(record.pair_elements) not in exclude_pairs]

    pairs = sorted({record.pair for record in records})
    if max_train_pairs:
        pairs = pairs[:max_train_pairs]
        allowed = set(pairs)
        records = [record for record in records if record.pair in allowed]
    metadata = {
        "include_elements": sorted(include_elements),
        "exclude_pairs": ["-".join(pair) for pair in sorted(exclude_pairs)],
        "excluded_pairs_present": excluded_pairs_present,
        "selected_pairs": pairs,
    }
    return records, pairs, metadata


def boltzmann_density_np(g: np.ndarray, t_kelvin: np.ndarray, weights: np.ndarray, alpha: float) -> np.ndarray:
    tau = np.maximum(alpha * R_GAS_CONSTANT * t_kelvin[:, None], 1e-6)
    shifted = g - np.min(g, axis=1, keepdims=True)
    log_num = -shifted / tau
    weighted = log_num + np.log(weights[None, :])
    max_weighted = np.max(weighted, axis=1, keepdims=True)
    log_z = np.log(np.sum(np.exp(weighted - max_weighted), axis=1, keepdims=True)) + max_weighted
    return np.exp(log_num - log_z)


def prepare_training_arrays(datasets: list[dict], t_min: float, t_max: float, alpha: float) -> None:
    t_den = t_max - t_min
    for item in datasets:
        x_min = float(item["x_grid"].min())
        x_den = float(item["x_grid"].max() - item["x_grid"].min())
        x_norm = (item["x_grid"] - x_min) / x_den if x_den > 0 else np.zeros_like(item["x_grid"])
        t_norm = (item["t_grid"] - t_min) / t_den if t_den > 0 else np.zeros_like(item["t_grid"])
        xx_abs, tt_norm = np.meshgrid(item["x_grid"], t_norm)
        xx_norm, _ = np.meshgrid(x_norm, t_norm)
        n_flat = int(item["n_t"] * item["n_x"])
        x_abs_flat = xx_abs.reshape(-1, 1).astype(np.float32)
        mix_shape = x_norm * (1.0 - x_norm) if item["has_composition_span"] else np.ones_like(x_norm)
        mix_shape_grid, _ = np.meshgrid(mix_shape, t_norm)

        item["x_span"] = x_den
        item["x_norm_grid"] = x_norm.astype(np.float32)
        item["t_norm_grid"] = t_norm.astype(np.float32)
        item["x_norm_flat"] = xx_norm.reshape(-1, 1).astype(np.float32)
        item["x_abs_flat"] = x_abs_flat
        item["x_min_flat"] = np.full((n_flat, 1), x_min, dtype=np.float32)
        item["x_den_flat"] = np.full((n_flat, 1), x_den, dtype=np.float32)
        item["t_norm_flat"] = tt_norm.reshape(-1, 1).astype(np.float32)
        item["t_kelvin_flat"] = np.repeat(item["t_grid"][:, None], item["n_x"], axis=1).reshape(-1, 1).astype(np.float32)
        item["fractions_flat"] = np.concatenate([1.0 - x_abs_flat, x_abs_flat], axis=1).astype(np.float32)
        item["element_ids_flat"] = np.tile(item["element_ids"][None, :], (n_flat, 1)).astype(np.int64)
        item["composition_mask_flat"] = np.ones((n_flat, 2), dtype=bool)
        item["mix_shape_factor_flat"] = mix_shape_grid.reshape(-1, 1).astype(np.float32)
        if item["has_mix_supervision"]:
            item["p_target"] = boltzmann_density_np(item["g_grid"], item["t_grid"], item["weights"], alpha).astype(np.float32)
        else:
            item["p_target"] = None


def load_datasets(args, resources: PhaseResources, element_to_id: dict[str, int]) -> tuple[list[dict], float, float, list[str]]:
    records = discover_records(
        args.data_root,
        resources,
        element_to_id,
        max_space_group_len=args.max_space_group_len,
        max_species_per_sublattice=args.max_species_per_sublattice,
        max_files=args.max_files,
    )
    records, train_pairs, selection_metadata = filter_records_by_pair(
        records,
        args.max_train_pairs,
        args.include_elements,
        args.exclude_pairs,
    )
    if not records:
        raise RuntimeError("No records selected for training.")

    datasets: list[dict] = []
    t_min = math.inf
    t_max = -math.inf
    for record in records:
        x_col = f"X_{record.pair_elements[1].upper()}"
        cols = [args.temperature_col, args.target_col, x_col]
        raw = pd.read_parquet(record.path, columns=cols).copy()
        raw["X_TARGET"] = raw[x_col].to_numpy(np.float64)
        try:
            df = prepare_phase_dataframe(
                raw[["X_TARGET", args.temperature_col, args.target_col]],
                "X_TARGET",
                args.temperature_col,
                args.target_col,
                record.path,
            )
        except ValueError as exc:
            print(f"warning: skip preprocessing-failed file {record.path}: {exc}")
            continue
        if df.empty:
            continue

        try:
            x_grid, t_grid, g_grid, g_left_raw, g_right_raw = build_phase_grids(
                df,
                x_col="X_TARGET",
                t_col=args.temperature_col,
                g_col=args.target_col,
                num_temp_points=args.num_temp_points,
                num_x_points=args.num_x_points,
                source=record.path,
            )
        except ValueError as exc:
            print(f"warning: skip unusable grid file {record.path}: {exc}")
            continue

        x_span = float(x_grid.max() - x_grid.min()) if x_grid.size else 0.0
        is_single_x_phase = bool(x_grid.size < 2 or x_span <= X_SPAN_TOL)
        has_composition_span = not is_single_x_phase
        has_mix_supervision = has_composition_span

        if has_mix_supervision:
            g_left_ref = g_left_raw.astype(np.float64)
            g_right_ref = g_right_raw.astype(np.float64)
            g_baseline_ref_grid = (1.0 - x_grid[None, :]) * g_left_ref[:, None] + x_grid[None, :] * g_right_ref[:, None]
            g_mix_ref_grid = g_grid - g_baseline_ref_grid
            weights = trapezoid_weights(x_grid)
        else:
            g_left_ref = None
            g_right_ref = None
            g_baseline_ref_grid = None
            g_mix_ref_grid = None
            weights = None

        datasets.append(
            {
                "system": record.pair,
                "phase": record.phase,
                "phase_key": record.phase,
                "phase_type": classify_phase(record.phase),
                "phase_type_id": PHASE_TYPE_TO_ID.get(classify_phase(record.phase), 2),
                "ele_A": record.pair_elements[0],
                "ele_B": record.pair_elements[1],
                "element_ids": np.asarray(encode_element_symbols(list(record.pair_elements), element_to_id), dtype=np.int64),
                "encoded_phase": record.encoded_phase,
                "x_grid": x_grid,
                "t_grid": t_grid,
                "g_grid": g_grid,
                "g_left_ref": g_left_ref,
                "g_right_ref": g_right_ref,
                "g_baseline_ref_grid": g_baseline_ref_grid,
                "g_mix_ref_grid": g_mix_ref_grid,
                "weights": weights,
                "n_t": int(t_grid.size),
                "n_x": int(x_grid.size),
                "is_single_x_phase": is_single_x_phase,
                "has_composition_span": has_composition_span,
                "has_mix_supervision": has_mix_supervision,
                "source": str(record.path),
            }
        )
        t_min = min(t_min, float(t_grid.min()))
        t_max = max(t_max, float(t_grid.max()))

    if not datasets:
        raise RuntimeError("No datasets loaded after preprocessing.")
    train_pairs = sorted({item["system"] for item in datasets})
    selection_metadata["selected_pairs"] = train_pairs
    for item in datasets:
        item["selection_metadata"] = selection_metadata
    prepare_training_arrays(datasets, t_min, t_max, args.alpha)
    return datasets, t_min, t_max, train_pairs


def write_vocab_files(output_dir: Path, resources: PhaseResources, element_to_id: dict[str, int]) -> None:
    vocab_payload = {
        "phase_vocab": resources.phase_vocab,
        "pearson_letters_vocab": resources.pearson_letters_vocab,
        "model_type_vocab": resources.model_type_vocab,
        "model_n_sublattices_vocab": resources.model_n_sublattices_vocab,
        "species_to_id": resources.species_to_id,
        "element_to_id": element_to_id,
        "missing_token": MISSING_TOKEN,
    }
    with (output_dir / "vocabs.json").open("w", encoding="utf-8") as handle:
        json.dump(vocab_payload, handle, indent=2, ensure_ascii=True)
