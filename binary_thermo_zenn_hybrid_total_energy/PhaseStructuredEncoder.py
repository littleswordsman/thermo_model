from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Iterable, Mapping

import numpy as np
import pandas as pd
import torch
import torch.nn as nn


PAD_TOKEN = "<PAD>"
MISSING_TOKEN = "<MISSING>"
UNK_TOKEN = "<UNK>"
VA_TOKEN = "VA"

SPACE_GROUP_TOKEN_COUNT = 8
SUBLATTICE_SPECIES_TOKEN_COUNT = 4


def build_field_order(
    *,
    space_group_tokens: int = SPACE_GROUP_TOKEN_COUNT,
    sublattice_species_tokens: int = SUBLATTICE_SPECIES_TOKEN_COUNT,
) -> list[str]:
    fields = [
        "pair",
        "phase",
        "pearson_letters",
        "pearson_number",
    ]
    fields.extend([f"space_group_{idx}" for idx in range(1, space_group_tokens + 1)])
    fields.extend(["model_type", "model_n_sublattices"])
    for sub_idx in range(1, 6):
        fields.extend(
            [f"model_sublattice_{sub_idx}_{tok_idx}" for tok_idx in range(1, sublattice_species_tokens + 1)]
        )
        fields.append(f"model_sublattice_n_{sub_idx}")
    return fields


CSV_FIELD_ORDER = [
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
]

FIELD_ORDER = build_field_order()


SUBLATTICE_COLUMNS = [f"model_sublattice_{idx}" for idx in range(1, 6)]
SUBLATTICE_N_COLUMNS = [f"model_sublattice_n_{idx}" for idx in range(1, 6)]


def canonicalize_element_symbol(symbol: str) -> str:
    symbol = str(symbol).strip()
    if not symbol:
        return symbol
    if len(symbol) == 1:
        return symbol.upper()
    return symbol[0].upper() + symbol[1:].lower()


def canonicalize_species_token(token: str) -> str:
    return str(token).strip().upper()


def build_categorical_vocab(values: Iterable[object]) -> dict[str, int]:
    vocab = {PAD_TOKEN: 0, MISSING_TOKEN: 1, UNK_TOKEN: 2}
    clean_values = sorted({str(v) for v in values if not pd.isna(v)})
    for value in clean_values:
        if value not in vocab:
            vocab[value] = len(vocab)
    return vocab


def encode_category(value: object, vocab: Mapping[str, int]) -> int:
    if pd.isna(value):
        return int(vocab[MISSING_TOKEN])
    return int(vocab.get(str(value), vocab[UNK_TOKEN]))


def parse_optional_float(value: object) -> tuple[float, bool]:
    if pd.isna(value):
        return 0.0, False
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return 0.0, False
    if not math.isfinite(parsed):
        return 0.0, False
    return parsed, True


def parse_sublattice_species(sub_str: object) -> tuple[list[str], bool]:
    if pd.isna(sub_str):
        return [], False
    text = str(sub_str).strip().upper()
    if not text:
        return [], False

    match = re.match(r"^\((.*?)\)$", text)
    if not match:
        return [], False
    species_part = match.group(1)
    species = [item.strip() for item in species_part.split(",") if item.strip()]
    return species, True


def parse_sublattice_string(sub_str: object) -> tuple[list[str], float, bool]:
    """Backward-compatible parser for old '(AG,AL)1' style values."""

    if pd.isna(sub_str):
        return [], 0.0, False
    text = str(sub_str).strip().upper()
    if not text:
        return [], 0.0, False

    match = re.match(r"^(\(.*?\))\s*([0-9]+(?:\.[0-9]+)?)$", text)
    if not match:
        return [], 0.0, False
    species, ok = parse_sublattice_species(match.group(1))
    return species, float(match.group(2)), ok


def parse_upper_formula_species(
    species: str,
    known_element_symbols: Iterable[str],
) -> list[tuple[str, float]] | None:
    """Parse uppercase CALPHAD species such as CO2TI as Co2Ti."""

    token = canonicalize_species_token(species)
    if token == VA_TOKEN:
        return []

    known_upper = {canonicalize_element_symbol(s).upper(): canonicalize_element_symbol(s) for s in known_element_symbols}
    pos = 0
    parsed: list[tuple[str, float]] = []
    while pos < len(token):
        symbol_upper = None
        if pos + 2 <= len(token) and token[pos : pos + 2] in known_upper:
            symbol_upper = token[pos : pos + 2]
            pos += 2
        elif token[pos : pos + 1] in known_upper:
            symbol_upper = token[pos : pos + 1]
            pos += 1
        else:
            return None

        start = pos
        while pos < len(token) and (token[pos].isdigit() or token[pos] == "."):
            pos += 1
        count = float(token[start:pos]) if pos > start else 1.0
        parsed.append((known_upper[symbol_upper], count))
    return parsed


def collect_calphad_species(phase_info: pd.DataFrame) -> list[str]:
    species: set[str] = {VA_TOKEN}
    for column in SUBLATTICE_COLUMNS:
        if column not in phase_info.columns:
            continue
        for value in phase_info[column].dropna().tolist():
            items, ok = parse_sublattice_species(value)
            if not ok:
                items, _, ok = parse_sublattice_string(value)
            if ok:
                species.update(canonicalize_species_token(item) for item in items)
    return sorted(species)


def build_calphad_species_embedding_table(
    species_tokens: Iterable[str],
    element_to_id: Mapping[str, int],
    element_embedding_table: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, int], int]:
    """Build species table with VA forced to an all-zero row."""

    if element_embedding_table.dim() != 2:
        raise ValueError("element_embedding_table must be [num_elements, emb_dim].")

    emb_dim = int(element_embedding_table.shape[1])
    species_to_id = {PAD_TOKEN: 0, MISSING_TOKEN: 1, UNK_TOKEN: 2, VA_TOKEN: 3}
    rows: list[np.ndarray] = [
        np.zeros((emb_dim,), dtype=np.float32),
        np.zeros((emb_dim,), dtype=np.float32),
        np.random.normal(0.0, 0.02, size=(emb_dim,)).astype(np.float32),
        np.zeros((emb_dim,), dtype=np.float32),
    ]

    known_elements = [key for key in element_to_id if key not in {PAD_TOKEN, MISSING_TOKEN, UNK_TOKEN}]
    element_table_np = element_embedding_table.detach().cpu().numpy().astype(np.float32)

    for raw_token in sorted({canonicalize_species_token(x) for x in species_tokens}):
        if raw_token in species_to_id:
            continue

        parsed = parse_upper_formula_species(raw_token, known_elements)
        if parsed:
            weighted = np.zeros((emb_dim,), dtype=np.float32)
            total = 0.0
            for element, count in parsed:
                element_id = element_to_id.get(element)
                if element_id is None:
                    weighted = None
                    break
                weighted = weighted + float(count) * element_table_np[element_id]
                total += float(count)
            if weighted is not None and total > 0:
                vector = (weighted / total).astype(np.float32)
            else:
                vector = np.random.normal(0.0, 0.02, size=(emb_dim,)).astype(np.float32)
        else:
            vector = np.random.normal(0.0, 0.02, size=(emb_dim,)).astype(np.float32)

        species_to_id[raw_token] = len(rows)
        rows.append(vector)

    return torch.tensor(np.stack(rows, axis=0), dtype=torch.float32), species_to_id, species_to_id[VA_TOKEN]


def encode_space_group_code(value: object, max_len: int) -> tuple[list[int], list[bool]]:
    ids = [0] * max_len
    mask = [False] * max_len
    if pd.isna(value):
        return ids, mask
    text = str(value)
    if not text:
        return ids, mask
    for idx, char in enumerate(text[:max_len]):
        ids[idx] = min(ord(char) + 2, 257)
        mask[idx] = True
    return ids, mask


def encode_phase_info_row(
    row: pd.Series | None,
    *,
    pair_elements: list[str],
    element_to_id: Mapping[str, int],
    phase_vocab: Mapping[str, int],
    pearson_letters_vocab: Mapping[str, int],
    model_type_vocab: Mapping[str, int],
    model_n_sublattices_vocab: Mapping[str, int],
    species_to_id: Mapping[str, int],
    max_space_group_len: int = 64,
    max_species_per_sublattice: int = 8,
) -> dict[str, object]:
    """Encode one phase-info row into Python lists ready for collation."""

    unk_element = int(element_to_id.get(UNK_TOKEN, 1))
    pair_element_ids = [int(element_to_id.get(canonicalize_element_symbol(x), unk_element)) for x in pair_elements]
    pair_mask = [True] * len(pair_element_ids)

    if row is None:
        phase_id = int(phase_vocab[MISSING_TOKEN])
        pearson_letters_id = int(pearson_letters_vocab[MISSING_TOKEN])
        pearson_number = 0.0
        has_pearson_number = False
        space_group_ids, space_group_mask = encode_space_group_code(np.nan, max_space_group_len)
        has_space_group = False
        model_type_id = int(model_type_vocab[MISSING_TOKEN])
        model_n_sublattices_id = int(model_n_sublattices_vocab[MISSING_TOKEN])
        sub_values = [np.nan] * 5
        sub_n_values = [np.nan] * 5
    else:
        phase_id = encode_category(row.get("phase"), phase_vocab)
        pearson_letters_id = encode_category(row.get("pearson_letters"), pearson_letters_vocab)
        pearson_number, has_pearson_number = parse_optional_float(row.get("pearson_number"))
        space_group_ids, space_group_mask = encode_space_group_code(row.get("space_group"), max_space_group_len)
        has_space_group = any(space_group_mask)
        model_type_id = encode_category(row.get("model_type"), model_type_vocab)
        model_n_sublattices_id = encode_category(row.get("model_n_sublattices"), model_n_sublattices_vocab)
        sub_values = [row.get(column) for column in SUBLATTICE_COLUMNS]
        sub_n_values = [row.get(column) for column in SUBLATTICE_N_COLUMNS]

    sub_species_ids: list[list[int]] = []
    sub_species_mask: list[list[bool]] = []
    sub_n: list[float] = []
    has_sublattice: list[bool] = []
    has_sublattice_n: list[bool] = []

    unk_species = int(species_to_id[UNK_TOKEN])
    for value, n_value in zip(sub_values, sub_n_values, strict=True):
        species, ok = parse_sublattice_species(value)
        if not ok:
            species, parsed_n, ok = parse_sublattice_string(value)
            n_value = parsed_n if ok and pd.isna(n_value) else n_value
        ids = [int(species_to_id.get(canonicalize_species_token(item), unk_species)) for item in species]
        ids = ids[:max_species_per_sublattice]
        mask = [True] * len(ids)
        while len(ids) < max_species_per_sublattice:
            ids.append(0)
            mask.append(False)
        sub_species_ids.append(ids)
        sub_species_mask.append(mask)
        has_n = ok and not pd.isna(n_value)
        sub_n.append(float(n_value) if has_n else 0.0)
        has_sublattice.append(bool(ok))
        has_sublattice_n.append(bool(has_n))

    return {
        "pair_element_ids": pair_element_ids,
        "pair_mask": pair_mask,
        "phase_id": phase_id,
        "pearson_letters_id": pearson_letters_id,
        "pearson_number": pearson_number,
        "has_pearson_number": has_pearson_number,
        "space_group_char_ids": space_group_ids,
        "space_group_mask": space_group_mask,
        "has_space_group": has_space_group,
        "model_type_id": model_type_id,
        "model_n_sublattices_id": model_n_sublattices_id,
        "sublattice_species_ids": sub_species_ids,
        "sublattice_species_mask": sub_species_mask,
        "sublattice_n": sub_n,
        "has_sublattice": has_sublattice,
        "has_sublattice_n": has_sublattice_n,
    }


class FourierFeatures(nn.Module):
    def __init__(self, num_bands: int = 8, max_freq: float = 10.0):
        super().__init__()
        freqs = torch.linspace(1.0, float(max_freq), steps=int(num_bands))
        self.register_buffer("freqs", freqs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x.reshape(-1, 1).float()
        angles = x * self.freqs
        return torch.cat([torch.sin(angles), torch.cos(angles), x], dim=-1)


class MLP(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float = 0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class NumericFieldEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        *,
        fourier_bands: int = 8,
        fourier_max_freq: float = 10.0,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.fourier = FourierFeatures(fourier_bands, fourier_max_freq)
        self.proj = MLP(2 * fourier_bands + 1, hidden_dim, d_model, dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        original_shape = x.shape
        flat = x.reshape(-1)
        out = self.proj(self.fourier(flat))
        return out.reshape(*original_shape, -1)


class CategoricalFieldEncoder(nn.Module):
    def __init__(self, num_classes: int, d_model: int, padding_idx: int = 0):
        super().__init__()
        self.embedding = nn.Embedding(num_classes, d_model, padding_idx=padding_idx)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.embedding(ids.long())


class PairEncoder(nn.Module):
    def __init__(
        self,
        element_embeddings: torch.Tensor,
        d_model: int,
        *,
        freeze_initial_embeddings: bool = False,
        padding_idx: int = 0,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.element_emb = nn.Embedding.from_pretrained(
            element_embeddings.float(),
            freeze=freeze_initial_embeddings,
            padding_idx=padding_idx,
        )
        self.proj = MLP(element_embeddings.shape[1], hidden_dim, d_model, dropout)

    def forward(self, pair_element_ids: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        emb = self.element_emb(pair_element_ids.long())
        mask = pair_mask.to(dtype=emb.dtype).unsqueeze(-1)
        pooled = (emb * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)
        return self.proj(pooled)


class SpaceGroupCodeEncoder(nn.Module):
    def __init__(
        self,
        d_model: int,
        *,
        vocab_size: int = 258,
        max_len: int = 64,
        num_summary_tokens: int = SPACE_GROUP_TOKEN_COUNT,
        nhead: int = 4,
        num_layers: int = 1,
        ff_dim: int = 256,
        dropout: float = 0.1,
        padding_idx: int = 0,
    ):
        super().__init__()
        self.max_len = int(max_len)
        self.num_summary_tokens = int(num_summary_tokens)
        self.char_emb = nn.Embedding(vocab_size, d_model, padding_idx=padding_idx)
        self.pos_emb = nn.Embedding(self.max_len, d_model)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, char_ids: torch.Tensor, char_mask: torch.Tensor) -> torch.Tensor:
        B, L = char_ids.shape
        if L > self.max_len:
            raise ValueError(f"space_group length {L} exceeds max_len {self.max_len}.")
        pos = torch.arange(L, device=char_ids.device).unsqueeze(0).expand(B, L)
        x = self.char_emb(char_ids.long().clamp(min=0, max=257)) + self.pos_emb(pos)
        safe_mask = char_mask.bool().clone()
        empty_rows = ~safe_mask.any(dim=1)
        if bool(empty_rows.any()):
            safe_mask[empty_rows, 0] = True
        padding_mask = ~safe_mask
        h = self.encoder(x, src_key_padding_mask=padding_mask)
        valid = safe_mask.to(dtype=h.dtype)

        segment_tokens = []
        for token_idx in range(self.num_summary_tokens):
            start = math.floor(token_idx * L / self.num_summary_tokens)
            end = math.floor((token_idx + 1) * L / self.num_summary_tokens)
            end = max(end, start + 1)
            h_seg = h[:, start:end, :]
            valid_seg = valid[:, start:end].unsqueeze(-1)
            pooled = (h_seg * valid_seg).sum(dim=1) / torch.clamp(valid_seg.sum(dim=1), min=1.0)
            segment_tokens.append(pooled)
        return torch.stack(segment_tokens, dim=1)


class CALPHADSpeciesEncoder(nn.Module):
    def __init__(
        self,
        species_embeddings: torch.Tensor,
        d_model: int,
        *,
        vacancy_idx: int,
        freeze_initial_embeddings: bool = False,
        padding_idx: int = 0,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.vacancy_idx = int(vacancy_idx)
        self.species_emb = nn.Embedding.from_pretrained(
            species_embeddings.float(),
            freeze=freeze_initial_embeddings,
            padding_idx=padding_idx,
        )
        with torch.no_grad():
            self.species_emb.weight[self.vacancy_idx].zero_()
        self.proj = MLP(species_embeddings.shape[1], hidden_dim, d_model, dropout)

    def forward_tokens(self, species_ids: torch.Tensor) -> torch.Tensor:
        emb = self.species_emb(species_ids.long())
        vec = self.proj(emb)
        vacancy = species_ids.long().eq(self.vacancy_idx).unsqueeze(-1)
        return torch.where(vacancy, torch.zeros_like(vec), vec)

    def forward(self, species_ids: torch.Tensor, species_mask: torch.Tensor) -> torch.Tensor:
        vec = self.forward_tokens(species_ids)
        mask = species_mask.to(dtype=vec.dtype).unsqueeze(-1)
        return (vec * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)


class SublatticeSpeciesEncoder(nn.Module):
    def __init__(
        self,
        species_embeddings: torch.Tensor,
        d_model: int,
        *,
        vacancy_idx: int,
        num_summary_tokens: int = SUBLATTICE_SPECIES_TOKEN_COUNT,
        nhead: int = 4,
        hidden_dim: int = 128,
        dropout: float = 0.0,
    ):
        super().__init__()
        self.num_summary_tokens = int(num_summary_tokens)
        self.species_encoder = CALPHADSpeciesEncoder(
            species_embeddings,
            d_model,
            vacancy_idx=vacancy_idx,
            hidden_dim=hidden_dim,
            dropout=dropout,
        )
        self.query_tokens = nn.Parameter(torch.randn(self.num_summary_tokens, d_model) * 0.02)
        self.attention = nn.MultiheadAttention(d_model, nhead, dropout=dropout, batch_first=True)
        self.output_norm = nn.LayerNorm(d_model)

    def forward(
        self,
        sublattice_species_ids: torch.Tensor,
        sublattice_species_mask: torch.Tensor,
    ) -> torch.Tensor:
        B, S, K = sublattice_species_ids.shape
        flat_species_ids = sublattice_species_ids.reshape(B * S, K)
        flat_species_mask = sublattice_species_mask.reshape(B * S, K)
        species_tokens = self.species_encoder.forward_tokens(flat_species_ids)

        safe_mask = flat_species_mask.bool().clone()
        empty_rows = ~safe_mask.any(dim=1)
        if bool(empty_rows.any()):
            safe_mask[empty_rows, 0] = True

        queries = self.query_tokens.unsqueeze(0).expand(B * S, -1, -1)
        summary, _ = self.attention(
            queries,
            species_tokens,
            species_tokens,
            key_padding_mask=~safe_mask,
            need_weights=False,
        )
        summary = self.output_norm(summary)
        return summary.reshape(B, S, self.num_summary_tokens, -1)


class PhaseFieldFusion(nn.Module):
    def __init__(
        self,
        d_model: int,
        *,
        nhead: int = 4,
        num_layers: int = 2,
        ff_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=ff_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.encoder(tokens)


class PhaseStructuredEncoder(nn.Module):
    FIELD_ORDER = FIELD_ORDER

    def __init__(
        self,
        d_model: int,
        *,
        element_embeddings: torch.Tensor,
        species_embeddings: torch.Tensor,
        vacancy_idx: int,
        num_phase: int,
        num_pearson_letters: int,
        num_model_type: int,
        num_model_n_sublattices: int,
        max_space_group_len: int = 64,
        space_group_tokens: int = SPACE_GROUP_TOKEN_COUNT,
        sublattice_species_tokens: int = SUBLATTICE_SPECIES_TOKEN_COUNT,
        use_phase_field_fusion: bool = True,
        field_fusion_layers: int = 2,
        field_fusion_heads: int = 4,
        field_fusion_ff_dim: int = 256,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.d_model = int(d_model)
        self.max_space_group_len = int(max_space_group_len)
        self.space_group_tokens = int(space_group_tokens)
        self.sublattice_species_tokens = int(sublattice_species_tokens)
        self.FIELD_ORDER = build_field_order(
            space_group_tokens=self.space_group_tokens,
            sublattice_species_tokens=self.sublattice_species_tokens,
        )

        self.pair_encoder = PairEncoder(element_embeddings, d_model, dropout=dropout)
        self.phase_encoder = CategoricalFieldEncoder(num_phase, d_model)
        self.pearson_letters_encoder = CategoricalFieldEncoder(num_pearson_letters, d_model)
        self.pearson_number_encoder = NumericFieldEncoder(d_model, dropout=dropout)
        self.space_group_encoder = SpaceGroupCodeEncoder(
            d_model,
            max_len=max_space_group_len,
            num_summary_tokens=self.space_group_tokens,
            nhead=field_fusion_heads,
            ff_dim=field_fusion_ff_dim,
            dropout=dropout,
        )
        self.model_type_encoder = CategoricalFieldEncoder(num_model_type, d_model)
        self.model_n_sublattices_encoder = CategoricalFieldEncoder(num_model_n_sublattices, d_model)
        self.sublattice_species_encoder = SublatticeSpeciesEncoder(
            species_embeddings,
            d_model,
            vacancy_idx=vacancy_idx,
            num_summary_tokens=self.sublattice_species_tokens,
            nhead=field_fusion_heads,
            dropout=dropout,
        )
        self.sublattice_n_encoder = NumericFieldEncoder(d_model, dropout=dropout)

        self.missing_token = nn.Parameter(torch.randn(d_model) * 0.02)
        self.field_type_embedding = nn.Embedding(len(self.FIELD_ORDER), d_model)

        self.use_phase_field_fusion = bool(use_phase_field_fusion)
        if self.use_phase_field_fusion:
            self.phase_field_fusion = PhaseFieldFusion(
                d_model,
                nhead=field_fusion_heads,
                num_layers=field_fusion_layers,
                ff_dim=field_fusion_ff_dim,
                dropout=dropout,
            )
        self.output_norm = nn.LayerNorm(d_model)

    def _apply_missing_fallback(self, token: torch.Tensor, has_field: torch.Tensor | None) -> torch.Tensor:
        if has_field is None:
            return token
        missing = self.missing_token.to(dtype=token.dtype, device=token.device)
        while missing.dim() < token.dim():
            missing = missing.unsqueeze(0)
        missing = missing.expand_as(token)
        mask = has_field.bool()
        while mask.dim() < token.dim():
            mask = mask.unsqueeze(-1)
        return torch.where(mask, token, missing)

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        p_pair = self.pair_encoder(batch["pair_element_ids"], batch["pair_mask"])
        p_phase = self.phase_encoder(batch["phase_id"])
        p_pearson_letters = self.pearson_letters_encoder(batch["pearson_letters_id"])
        p_pearson_number = self.pearson_number_encoder(batch["pearson_number"])
        p_pearson_number = self._apply_missing_fallback(p_pearson_number, batch.get("has_pearson_number"))

        p_space_group = self.space_group_encoder(batch["space_group_char_ids"], batch["space_group_mask"])
        p_space_group = self._apply_missing_fallback(p_space_group, batch.get("has_space_group"))

        p_model_type = self.model_type_encoder(batch["model_type_id"])
        p_model_n_sublattices = self.model_n_sublattices_encoder(batch["model_n_sublattices_id"])

        sub_species_tokens = self.sublattice_species_encoder(
            batch["sublattice_species_ids"],
            batch["sublattice_species_mask"],
        )
        has_sub = batch.get("has_sublattice")
        if has_sub is not None:
            missing = self.missing_token.to(dtype=sub_species_tokens.dtype, device=sub_species_tokens.device).view(1, 1, 1, -1)
            sub_species_tokens = torch.where(
                has_sub.bool().unsqueeze(-1).unsqueeze(-1),
                sub_species_tokens,
                missing.expand_as(sub_species_tokens),
            )

        sub_n_tokens = self.sublattice_n_encoder(batch["sublattice_n"])
        has_sub_n = batch.get("has_sublattice_n")
        if has_sub_n is not None:
            missing = self.missing_token.to(dtype=sub_n_tokens.dtype, device=sub_n_tokens.device).view(1, 1, -1)
            sub_n_tokens = torch.where(has_sub_n.bool().unsqueeze(-1), sub_n_tokens, missing.expand_as(sub_n_tokens))

        parts = [
            p_pair.unsqueeze(1),
            p_phase.unsqueeze(1),
            p_pearson_letters.unsqueeze(1),
            p_pearson_number.unsqueeze(1),
            p_space_group,
            p_model_type.unsqueeze(1),
            p_model_n_sublattices.unsqueeze(1),
        ]
        for idx in range(5):
            parts.append(sub_species_tokens[:, idx, :, :])
            parts.append(sub_n_tokens[:, idx, :].unsqueeze(1))
        tokens = torch.cat(parts, dim=1)

        field_ids = torch.arange(len(self.FIELD_ORDER), device=tokens.device)
        tokens = tokens + self.field_type_embedding(field_ids).unsqueeze(0)

        if self.use_phase_field_fusion:
            tokens = self.phase_field_fusion(tokens)
        return self.output_norm(tokens)
