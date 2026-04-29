#!/usr/bin/env python
from __future__ import annotations

import argparse
import csv
import json
import math
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import pandas  # Pre-import before torch to avoid an environment-specific native crash in the local pytorch Conda env.
import torch
import torch.optim as optim

from composition_encoder import load_magpie_embedding_table
from thermo_zenn_binary_batches import (
    build_constraint_batch,
    grouped_systems,
    make_precomputed_train_batch,
    predict_constraint_total_g,
    precompute_epoch_batches,
)
from thermo_zenn_binary_data import (
    PHASE_TYPE_NAMES,
    PHASE_TYPE_TO_ID,
    compute_per_phase_type_scales,
    load_datasets,
    load_phase_resources,
    write_vocab_files,
)
from thermo_zenn_binary_losses import (
    baseline_curve_loss,
    boltzmann_density_from_energy,
    boundary_tangent_loss,
    endpoint_pair_loss,
    js_density_loss,
    load_boundary_constraints,
    lower_hull_above_loss,
    mix_energy_loss,
    total_energy_loss,
)
from thermo_zenn_binary_model import ThermoZENN


SCRIPT_VERSION = "binary_hybrid_total_energy_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train hybrid total-energy binary Thermo-ZENN.")
    parser.add_argument("--data-root", type=Path, default=Path("SinglePhase_Equilibrium_100comp_20K"))
    parser.add_argument("--phase-info", type=Path, default=Path("complete_metal_system_phase_info.csv"))
    parser.add_argument("--magpie-path", type=Path, default=Path("magpie_embeddings.csv"))
    parser.add_argument("--output-dir", type=Path, default=Path("thermo_zenn_binary_hybrid_outputs"))
    parser.add_argument("--temperature-col", "--t-col", dest="temperature_col", default="Temperature")
    parser.add_argument("--target-col", "--g-col", dest="target_col", default="GM")

    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--nhead", type=int, default=4)
    parser.add_argument("--transformer-layers", type=int, default=4)
    parser.add_argument("--transformer-ff-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--phase-field-layers", type=int, default=2)
    parser.add_argument("--max-space-group-len", type=int, default=64)
    parser.add_argument("--space-group-tokens", type=int, default=8)
    parser.add_argument("--sublattice-species-tokens", type=int, default=4)
    parser.add_argument("--max-species-per-sublattice", type=int, default=8)
    parser.add_argument("--temperature-tokens", type=int, default=4)
    parser.add_argument("--max-composition-elements", type=int, default=4)
    parser.add_argument("--composition-summary-tokens", type=int, default=6)
    parser.add_argument("--backend-cross-attention-layers", type=int, default=2)

    parser.add_argument("--num-configs", type=int, default=20)
    parser.add_argument("--num-x-points", type=int, default=100)
    parser.add_argument("--num-temp-points", type=int, default=85)
    parser.add_argument("--batch-mode", choices=["full", "random"], default="full")
    parser.add_argument("--systems-per-batch", type=int, default=3)
    parser.add_argument("--random-systems-per-epoch", type=int, default=0)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=3000)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--min-lr", type=float, default=0.0)
    parser.add_argument("--warmup-epochs", type=int, default=0)
    parser.add_argument("--alpha", type=float, default=10.0)
    parser.add_argument("--gamma", type=float, default=5.0)
    parser.add_argument("--lambda-total", type=float, default=1.0)
    parser.add_argument("--lambda-mix", type=float, default=0.1)
    parser.add_argument("--lambda-baseline", type=float, default=0.05)
    parser.add_argument("--lambda-endpoint", type=float, default=0.05)
    parser.add_argument("--lambda-js", type=float, default=1000.0)
    parser.add_argument("--lambda-hull", type=float, default=0.0)
    parser.add_argument("--hull-margin", type=float, default=0.0)
    parser.add_argument("--lambda-boundary", type=float, default=1.0)
    parser.add_argument("--boundary-path", type=Path, default=None)
    parser.add_argument("--mix-shape-mode", choices=["parabolic", "none"], default="parabolic")

    parser.add_argument("--dtype", default="float32", choices=["float32", "float64"])
    parser.add_argument("--amp", default="none", choices=["none", "bf16"])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--print-every", type=int, default=10)
    parser.add_argument("--save-every", type=int, default=1000)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument(
        "--max-forward-rows",
        type=int,
        default=60000,
        help=(
            "Maximum internal phase-attention rows per model forward. "
            "The trainer accounts for sublattice expansion so this can stay just below 65535."
        ),
    )
    parser.add_argument("--max-files", type=int, default=0)
    parser.add_argument("--max-train-pairs", type=int, default=0)
    parser.add_argument(
        "--include-elements",
        nargs="*",
        default=None,
        help="Restrict training to systems whose two elements are both in this list. Accepts spaces or comma-separated values.",
    )
    parser.add_argument(
        "--exclude-pairs",
        nargs="*",
        default=None,
        help="Exclude unordered binary pairs from training, e.g. Ti-Nb Nb-Zr Ti-Zr.",
    )
    parser.add_argument("--shuffle-systems", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--precompute-batches", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--resume-state", type=Path, default=None)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def choose_device(value: str) -> torch.device:
    if value == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(value)


def scheduled_lr(epoch: int, epochs: int, max_lr: float, min_lr: float, warmup_epochs: int) -> float:
    min_lr = max(float(min_lr), 0.0)
    max_lr = float(max_lr)
    warmup_epochs = max(int(warmup_epochs), 0)
    if warmup_epochs > 0 and epoch < warmup_epochs:
        return min_lr + (max_lr - min_lr) * float(epoch + 1) / float(warmup_epochs)
    if epochs <= warmup_epochs:
        return min_lr
    progress = float(epoch - warmup_epochs) / float(max(epochs - warmup_epochs, 1))
    progress = min(max(progress, 0.0), 1.0)
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def set_optimizer_lr(optimizer: optim.Optimizer, lr: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = lr


def append_metrics(path: Path, row: dict[str, Any]) -> None:
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(row))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def autocast_context(device: torch.device, amp: str):
    enabled = device.type == "cuda" and amp != "none"
    amp_dtype = torch.bfloat16 if amp == "bf16" else None
    if enabled:
        return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)
    return nullcontext()


def _forward_attention_rows(item: dict, nhead: int) -> int:
    n_rows = int(item["n_t"] * item["n_x"])
    return n_rows * max(int(nhead), 1)


def make_forward_chunks(items: list[dict], max_forward_rows: int, nhead: int) -> list[list[dict]]:
    max_forward_rows = max(int(max_forward_rows), 1)
    chunks: list[list[dict]] = []
    current: list[dict] = []
    current_rows = 0
    for item in items:
        n_rows = _forward_attention_rows(item, nhead)
        if current and current_rows + n_rows > max_forward_rows:
            chunks.append(current)
            current = []
            current_rows = 0
        current.append(item)
        current_rows += n_rows
    if current:
        chunks.append(current)
    return chunks


def _safe_std(arrays: list[np.ndarray], fallback: float = 1.0) -> float:
    if not arrays:
        return float(fallback)
    merged = np.concatenate([arr.reshape(-1) for arr in arrays if arr is not None and arr.size > 0], axis=0)
    if merged.size == 0:
        return float(fallback)
    value = float(np.std(merged))
    if not np.isfinite(value) or value <= 0.0:
        return float(fallback)
    return value


def _count_phase_types(datasets: list[dict]) -> tuple[int, int, int]:
    num_single_x = sum(1 for item in datasets if item["is_single_x_phase"])
    num_mix = sum(1 for item in datasets if item["has_mix_supervision"])
    return num_single_x, num_mix, len(datasets) - num_mix


def train(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    torch.set_float32_matmul_precision("high")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    device = choose_device(args.device)
    dtype = torch.float32 if args.dtype == "float32" else torch.float64
    args.output_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"script_version={SCRIPT_VERSION} "
        f"selection_args include_elements={args.include_elements or []} "
        f"exclude_pairs={args.exclude_pairs or []}"
    )

    element_embedding_table, element_to_id = load_magpie_embedding_table(args.magpie_path, normalize=True)
    resources = load_phase_resources(args.phase_info, element_to_id, element_embedding_table)
    datasets, t_min, t_max, train_pairs = load_datasets(args, resources, element_to_id)
    by_system: dict[str, list[dict]] = {}
    for item in datasets:
        by_system.setdefault(item["system"], []).append(item)
    systems = sorted(by_system)
    selection_metadata = datasets[0].get("selection_metadata", {}) if datasets else {}

    # Per-phase-type scale computation (coarse: LIQUID / GAS / SOLID)
    all_t = np.concatenate([item["t_grid"] for item in datasets])
    mean_t = float(np.mean(all_t)) if float(np.mean(all_t)) > 0 else 1000.0
    per_phase_scales = compute_per_phase_type_scales(datasets, mean_t)

    # Build ordered scale lists for model buffers: [LIQUID, GAS, SOLID]
    mix_scale_list = [per_phase_scales[pt]["mix"] for pt in PHASE_TYPE_NAMES]
    baseline_scale_list = [per_phase_scales[pt]["baseline"] for pt in PHASE_TYPE_NAMES]
    entropy_scale_list = [per_phase_scales[pt]["entropy"] for pt in PHASE_TYPE_NAMES]
    total_scale_list = [per_phase_scales[pt]["total"] for pt in PHASE_TYPE_NAMES]

    # Global fallback scales (for backward compat and logging)
    total_energy_scale = float(np.mean(total_scale_list))
    mix_energy_scale = float(np.mean(mix_scale_list))
    baseline_energy_scale = float(np.mean(baseline_scale_list))
    entropy_scale = float(np.mean(entropy_scale_list))

    num_single_x_phase_datasets, num_mix_supervised_phase_datasets, num_total_only_phase_datasets = _count_phase_types(datasets)

    # Per-phase-type dataset counts for logging
    per_type_counts = {pt: sum(1 for d in datasets if d.get("phase_type") == pt) for pt in PHASE_TYPE_NAMES}

    stats = {
        "t_min": t_min,
        "t_max": t_max,
        "total_energy_scale": total_energy_scale,
        "mix_energy_scale": mix_energy_scale,
        "baseline_energy_scale": baseline_energy_scale,
        "entropy_scale": entropy_scale,
        "per_phase_type_scales": per_phase_scales,
        "per_phase_type_counts": per_type_counts,
        "num_phase_datasets": len(datasets),
        "num_systems": len(systems),
        "num_pairs": len(train_pairs),
        "num_grid_rows": int(sum(item["n_t"] * item["n_x"] for item in datasets)),
        "num_single_x_phase_datasets": num_single_x_phase_datasets,
        "num_mix_supervised_phase_datasets": num_mix_supervised_phase_datasets,
        "num_total_only_phase_datasets": num_total_only_phase_datasets,
        "mix_shape_mode": args.mix_shape_mode,
        "uses_total_energy_supervision": True,
        "uses_mix_aux_supervision": True,
        "uses_config_curvature": False,
        "uses_per_phase_type_scales": True,
        "selection": selection_metadata,
    }
    with (args.output_dir / "training_stats.json").open("w", encoding="utf-8") as handle:
        json.dump(stats, handle, indent=2)
    write_vocab_files(args.output_dir, resources, element_to_id)

    model = ThermoZENN(
        d_model=args.d_model,
        element_embedding_table=element_embedding_table,
        species_embedding_table=resources.species_embedding_table,
        vacancy_idx=resources.vacancy_idx,
        num_phase=len(resources.phase_vocab),
        num_pearson_letters=len(resources.pearson_letters_vocab),
        num_model_type=len(resources.model_type_vocab),
        num_model_n_sublattices=len(resources.model_n_sublattices_vocab),
        num_configs=args.num_configs,
        width=args.width,
        depth=args.depth,
        mix_energy_scale=mix_energy_scale,
        baseline_energy_scale=baseline_energy_scale,
        entropy_scale=entropy_scale,
        mix_scale_per_type=mix_scale_list,
        baseline_scale_per_type=baseline_scale_list,
        entropy_scale_per_type=entropy_scale_list,
        num_phase_types=len(PHASE_TYPE_NAMES),
        gamma=args.gamma,
        nhead=args.nhead,
        transformer_layers=args.transformer_layers,
        transformer_ff_dim=args.transformer_ff_dim,
        dropout=args.dropout,
        phase_field_layers=args.phase_field_layers,
        max_space_group_len=args.max_space_group_len,
        space_group_tokens=args.space_group_tokens,
        sublattice_species_tokens=args.sublattice_species_tokens,
        temperature_tokens=args.temperature_tokens,
        max_composition_elements=args.max_composition_elements,
        composition_summary_tokens=args.composition_summary_tokens,
        backend_cross_attention_layers=args.backend_cross_attention_layers,
        frontend_amp=args.amp,
        mix_shape_mode=args.mix_shape_mode,
    ).to(device=device)
    if args.resume_state is not None:
        if not args.resume_state.exists():
            raise FileNotFoundError(f"resume checkpoint not found: {args.resume_state}")
        print("warning: hybrid model is not checkpoint-compatible with legacy mix-only state dicts")
        model.load_state_dict(torch.load(args.resume_state, map_location=device))
        print(f"loaded resume state from {args.resume_state}")

    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    boundary_constraints = load_boundary_constraints(args.boundary_path)
    use_boundary = args.lambda_boundary != 0.0 and bool(boundary_constraints)
    use_hull = args.lambda_hull != 0.0
    use_constraint_batches = use_hull or use_boundary

    rng = random.Random(args.seed)
    fixed_groups = grouped_systems(systems, args.systems_per_batch, rng, False)
    random_batch_mode = args.batch_mode == "random" or args.random_systems_per_epoch > 0
    precomputed_constraint_batches = None
    if args.precompute_batches and not args.shuffle_systems and not random_batch_mode:
        _, precomputed_constraint_batches = precompute_epoch_batches(
            fixed_groups,
            by_system,
            t_min,
            t_max,
            dtype,
            device,
        )
        print(
            "precomputed_constraint_batches="
            f"{sum(1 for value in precomputed_constraint_batches.values() if value is not None)}"
        )

    print(
        f"script_version={SCRIPT_VERSION} "
        f"device={device} dtype={dtype} systems={len(systems)} phase_datasets={len(datasets)} "
        f"points_per_phase={args.num_x_points}x{args.num_temp_points} systems_per_batch={args.systems_per_batch} "
        f"random_systems_per_epoch={args.random_systems_per_epoch} max_forward_rows={args.max_forward_rows}"
    )
    if selection_metadata.get("include_elements") or selection_metadata.get("exclude_pairs"):
        preview_pairs = ", ".join(selection_metadata.get("selected_pairs", [])[:20])
        if len(selection_metadata.get("selected_pairs", [])) > 20:
            preview_pairs += ", ..."
        print(
            f"selection include_elements={selection_metadata.get('include_elements', [])} "
            f"exclude_pairs={selection_metadata.get('exclude_pairs', [])} "
            f"excluded_present={selection_metadata.get('excluded_pairs_present', [])} "
            f"selected_pair_count={len(selection_metadata.get('selected_pairs', []))} "
            f"selected_pairs_preview=[{preview_pairs}]"
        )
    print(
        f"total_energy_scale={total_energy_scale:.8e} mix_energy_scale={mix_energy_scale:.8e} "
        f"baseline_energy_scale={baseline_energy_scale:.8e} entropy_scale={entropy_scale:.8e}"
    )
    print("Per-phase-type scales:")
    for pt in PHASE_TYPE_NAMES:
        s = per_phase_scales[pt]
        print(f"  {pt:8s}  total={s['total']:.4e}  mix={s['mix']:.4e}  baseline={s['baseline']:.4e}  "
              f"entropy={s['entropy']:.4e}  (n={per_type_counts.get(pt, 0)})")
    print(
        f"loss={args.lambda_total:g}*total + {args.lambda_mix:g}*mix + {args.lambda_baseline:g}*baseline "
        f"+ {args.lambda_endpoint:g}*endpoint + {args.lambda_js:g}*js "
        f"+ {args.lambda_hull:g}*hull_above + {args.lambda_boundary:g}*boundary; "
        f"mix_shape_mode={args.mix_shape_mode} boundary_constraints={len(boundary_constraints)}"
    )

    metrics_path = args.output_dir / "metrics.csv"
    start_time = time.time()
    for epoch in range(args.epochs + 1):
        model.train()
        current_lr = scheduled_lr(epoch, args.epochs, args.lr, args.min_lr, args.warmup_epochs)
        set_optimizer_lr(optimizer, current_lr)
        if random_batch_mode:
            sample_size = min(args.random_systems_per_epoch or args.systems_per_batch, len(systems))
            groups = [rng.sample(systems, sample_size)]
        else:
            groups = grouped_systems(systems, args.systems_per_batch, rng, args.shuffle_systems) if args.shuffle_systems else fixed_groups

        epoch_total_loss = 0.0
        epoch_mix_loss = 0.0
        epoch_baseline_loss = 0.0
        epoch_endpoint_loss = 0.0
        epoch_js = 0.0
        epoch_total_metric = 0.0
        epoch_mix_metric = 0.0
        epoch_hull = 0.0
        epoch_boundary = 0.0
        n_groups = max(len(groups), 1)
        optimizer.zero_grad(set_to_none=True)

        for group in groups:
            group_items = [item for system in group for item in by_system[system]]
            n_items = max(len(group_items), 1)
            n_mix_items = max(sum(1 for item in group_items if item["has_mix_supervision"]), 1)
            group_total_loss_value = 0.0
            group_mix_loss_value = 0.0
            group_baseline_loss_value = 0.0
            group_endpoint_loss_value = 0.0
            group_js_value = 0.0
            group_total_metric_value = 0.0
            group_mix_metric_value = 0.0

            for chunk_items in make_forward_chunks(group_items, args.max_forward_rows, args.nhead):
                batch = make_precomputed_train_batch(chunk_items, dtype, device)
                with autocast_context(device, args.amp):
                    outputs = model(batch)
                    chunk_loss = torch.zeros((), dtype=dtype, device=device)
                    offset = 0
                    for item_tensor in batch["item_tensors"]:
                        n_flat = int(item_tensor["n_t"] * item_tensor["n_x"])
                        g_total_pred = outputs["g_total_pred"][offset : offset + n_flat].reshape(item_tensor["n_t"], item_tensor["n_x"])
                        g_base_pred = outputs["g_base_pred"][offset : offset + n_flat].reshape(item_tensor["n_t"], item_tensor["n_x"])
                        g_mix_pred = outputs["g_mix_pred"][offset : offset + n_flat].reshape(item_tensor["n_t"], item_tensor["n_x"])
                        offset += n_flat

                        # Look up per-phase-type scales for this item
                        pt_id = int(item_tensor["phase_type_id"])
                        pt_total_scale = total_scale_list[pt_id]
                        pt_mix_scale = mix_scale_list[pt_id]
                        pt_baseline_scale = baseline_scale_list[pt_id]

                        item_total = total_energy_loss(g_total_pred, item_tensor["g_total_target"], pt_total_scale)
                        item_total_metric = torch.mean((g_total_pred.detach() - item_tensor["g_total_target"]).pow(2)) / (
                            pt_total_scale * pt_total_scale
                        )
                        item_loss = args.lambda_total * item_total

                        group_total_loss_value += float(item_total.detach().cpu()) / n_items
                        group_total_metric_value += float(item_total_metric.detach().cpu()) / n_items

                        if item_tensor["has_mix_supervision"]:
                            item_mix = mix_energy_loss(g_mix_pred, item_tensor["g_mix_ref"], pt_mix_scale)
                            item_baseline = baseline_curve_loss(g_base_pred, item_tensor["g_baseline_ref"], pt_baseline_scale)
                            row_slice = slice(item_tensor["baseline_row_start"], item_tensor["baseline_row_end"])
                            item_endpoint = endpoint_pair_loss(
                                outputs["g_left_pred"][row_slice],
                                outputs["g_right_pred"][row_slice],
                                item_tensor["g_left_ref"],
                                item_tensor["g_right_ref"],
                                pt_baseline_scale,
                            )
                            p_pred = boltzmann_density_from_energy(
                                g_total_pred,
                                item_tensor["t_kelvin_grid"],
                                item_tensor["weights"],
                                args.alpha,
                            )
                            item_js = js_density_loss(item_tensor["p_target"], p_pred, item_tensor["weights"])
                            item_mix_metric = torch.mean((g_mix_pred.detach() - item_tensor["g_mix_ref"]).pow(2)) / (
                                pt_mix_scale * pt_mix_scale
                            )
                            item_loss = (
                                item_loss
                                + args.lambda_mix * item_mix
                                + args.lambda_baseline * item_baseline
                                + args.lambda_endpoint * item_endpoint
                                + args.lambda_js * item_js
                            )

                            group_mix_loss_value += float(item_mix.detach().cpu()) / n_mix_items
                            group_baseline_loss_value += float(item_baseline.detach().cpu()) / n_mix_items
                            group_endpoint_loss_value += float(item_endpoint.detach().cpu()) / n_mix_items
                            group_js_value += float(item_js.detach().cpu()) / n_mix_items
                            group_mix_metric_value += float(item_mix_metric.detach().cpu()) / n_mix_items

                        chunk_loss = chunk_loss + item_loss

                (chunk_loss / (n_groups * n_items)).backward()

            with autocast_context(device, args.amp):
                loss_hull = torch.zeros((), dtype=dtype, device=device)
                loss_boundary = torch.zeros((), dtype=dtype, device=device)
                if use_constraint_batches:
                    hull_losses = []
                    boundary_losses = []
                    for system in group:
                        if precomputed_constraint_batches is not None:
                            constraint_batch = precomputed_constraint_batches.get(system)
                        else:
                            constraint_batch = build_constraint_batch(by_system[system], t_min, t_max, dtype, device)
                        if constraint_batch is None:
                            continue
                        g_constraint = predict_constraint_total_g(model, constraint_batch)
                        if use_hull:
                            hull_losses.append(lower_hull_above_loss(g_constraint, constraint_batch, float(total_energy_scale), args.hull_margin))
                        if use_boundary:
                            boundary_losses.append(
                                boundary_tangent_loss(g_constraint, constraint_batch, boundary_constraints, float(total_energy_scale))
                            )
                    if hull_losses:
                        loss_hull = torch.stack(hull_losses).mean()
                    if boundary_losses:
                        loss_boundary = torch.stack(boundary_losses).mean()
                constraint_loss = args.lambda_hull * loss_hull + args.lambda_boundary * loss_boundary
            if constraint_loss.requires_grad:
                (constraint_loss / n_groups).backward()

            epoch_total_loss += group_total_loss_value
            epoch_mix_loss += group_mix_loss_value
            epoch_baseline_loss += group_baseline_loss_value
            epoch_endpoint_loss += group_endpoint_loss_value
            epoch_js += group_js_value
            epoch_total_metric += group_total_metric_value
            epoch_mix_metric += group_mix_metric_value
            epoch_hull += float(loss_hull.detach().cpu())
            epoch_boundary += float(loss_boundary.detach().cpu())

        optimizer.step()

        avg_total_loss = epoch_total_loss / n_groups
        avg_mix_loss = epoch_mix_loss / n_groups
        avg_baseline_loss = epoch_baseline_loss / n_groups
        avg_endpoint_loss = epoch_endpoint_loss / n_groups
        avg_js = epoch_js / n_groups
        avg_total_metric = epoch_total_metric / n_groups
        avg_mix_metric = epoch_mix_metric / n_groups
        avg_hull = epoch_hull / n_groups
        avg_boundary = epoch_boundary / n_groups
        avg_loss = (
            args.lambda_total * avg_total_loss
            + args.lambda_mix * avg_mix_loss
            + args.lambda_baseline * avg_baseline_loss
            + args.lambda_endpoint * avg_endpoint_loss
            + args.lambda_js * avg_js
            + args.lambda_hull * avg_hull
            + args.lambda_boundary * avg_boundary
        )
        append_metrics(
            metrics_path,
            {
                "epoch": epoch,
                "lr": current_lr,
                "train_loss": avg_loss,
                "train_total_loss": avg_total_loss,
                "train_mix_loss": avg_mix_loss,
                "train_baseline_loss": avg_baseline_loss,
                "train_endpoint_loss": avg_endpoint_loss,
                "train_js": avg_js,
                "train_total_metric": avg_total_metric,
                "train_mix_metric": avg_mix_metric,
                "train_hull": avg_hull,
                "train_boundary": avg_boundary,
                "groups": n_groups,
                "elapsed_min": (time.time() - start_time) / 60.0,
            },
        )

        if epoch % args.print_every == 0 or epoch == args.epochs:
            print(
                f"epoch={epoch:6d} lr={current_lr:.8e} loss={avg_loss:.8e} "
                f"total={avg_total_loss:.8e} mix={avg_mix_loss:.8e} baseline={avg_baseline_loss:.8e} "
                f"endpoint={avg_endpoint_loss:.8e} js={avg_js:.8e} "
                f"total_metric={avg_total_metric:.8e} mix_metric={avg_mix_metric:.8e} "
                f"hull={avg_hull:.8e} boundary={avg_boundary:.8e}"
            )
        if args.save_every > 0 and epoch > 0 and epoch % args.save_every == 0:
            ckpt = args.output_dir / f"zenn_combo_epoch_{epoch}.pt"
            torch.save(model.state_dict(), ckpt)
            print(f"saved checkpoint {ckpt}")

    torch.save(model.state_dict(), args.output_dir / "zenn_combo_state_dict.pt")
    run_meta = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "training_target": "thermo_zenn_binary_hybrid_total_baseline_mix",
        "train_pairs": train_pairs,
        "systems_loaded": systems,
        "total_energy_scale": total_energy_scale,
        "mix_energy_scale": mix_energy_scale,
        "baseline_energy_scale": baseline_energy_scale,
        "entropy_scale": entropy_scale,
        "per_phase_type_scales": per_phase_scales,
        "uses_per_phase_type_scales": True,
        "phase_type_names": PHASE_TYPE_NAMES,
        "t_min": t_min,
        "t_max": t_max,
        "state_dict": "zenn_combo_state_dict.pt",
        "uses_total_energy_supervision": True,
        "uses_mix_aux_supervision": True,
        "uses_config_curvature": False,
        "mix_shape_mode": args.mix_shape_mode,
        "selection": selection_metadata,
    }
    (args.output_dir / "run_metadata.json").write_text(json.dumps(run_meta, indent=2), encoding="utf-8")
    print(f"saved outputs to {args.output_dir}")


def main() -> None:
    train(parse_args())


if __name__ == "__main__":
    main()
