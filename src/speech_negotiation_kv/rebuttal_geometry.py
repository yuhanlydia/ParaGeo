"""Train-only ParaGeo geometry, frozen intervention artifacts, and honest probes.

This module deliberately does not import a speech model or the historical fitting
helpers. Every strict transform is fitted on training rows only. The explicitly
named legacy protocol is the only path that batch-centers held-out content.
All fitting and numerical rank decisions use float64. No experiment is run by
importing this module.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, Iterable, Mapping, Sequence
import unicodedata

import numpy as np


SCHEMA_VERSION = "parageo_rebuttal_geometry_v1"
EXCLUDED_LOCAL_FAMILIES = frozenset({"Pause", "Stress"})
PROTOTYPE_EPS = 1e-8


def canonical_json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def stable_seed(seed: int, *parts: object) -> int:
    raw = canonical_json([int(seed), *[str(part) for part in parts]])
    return int.from_bytes(hashlib.sha256(raw.encode()).digest()[:8], "little")


def _strings(array: np.ndarray | Sequence[object]) -> np.ndarray:
    return np.asarray([x.decode("utf-8") if isinstance(x, bytes) else str(x) for x in array], dtype=str)


def _matrix(array: np.ndarray) -> np.ndarray:
    result = np.asarray(array, dtype=np.float64)
    if result.ndim != 2 or result.shape[1] == 0 or not np.isfinite(result).all():
        raise ValueError("features must be a finite, two-dimensional float64 matrix")
    return result


def normalized_text(text: str) -> str:
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def read_catalog(path: str | Path, label_set: str = "80") -> dict[str, dict[str, Any]]:
    catalog = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(catalog, dict) or not catalog:
        raise ValueError("catalog must map exact attribute names to metadata")
    for name, metadata in catalog.items():
        if not isinstance(metadata, dict):
            raise ValueError(f"catalog metadata must be an object: {name}")
        family = metadata.get("dimension", metadata.get("family"))
        if not family:
            raise ValueError(f"catalog has no family: {name}")
        metadata["dimension"] = str(family)
    if label_set not in {"80", "65", "all"}:
        raise ValueError("label_set must be 80, 65, or all")
    if label_set in {"80", "65"} and len(catalog) != 80:
        raise ValueError(f"the frozen 80/65 analyses require an 80-label catalog, got {len(catalog)}")
    selected = {
        str(name): metadata for name, metadata in sorted(catalog.items())
        if label_set != "65" or metadata["dimension"] not in EXCLUDED_LOCAL_FAMILIES
    }
    if label_set == "65" and len(selected) != 65:
        raise ValueError("excluding the prespecified Pause/Stress families did not yield 65 labels")
    return selected


@dataclass
class FeatureBank:
    features: np.ndarray
    rows: list[dict[str, Any]]
    requests: list[dict[str, Any]]
    layers: tuple[int, ...]
    feature_shape: tuple[int, ...]
    source_hashes: dict[str, str] = field(default_factory=dict)
    exclusions: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.features = _matrix(self.features)
        if len(self.features) != len(self.rows):
            raise ValueError("feature rows and metadata do not align")
        if int(np.prod(self.feature_shape)) != self.features.shape[1]:
            raise ValueError("feature_shape does not match flattened K/V width")
        if len(self.feature_shape) < 3 or self.feature_shape[:2] != (len(self.layers), 2):
            raise ValueError("expected memory layout [sample, layer, K/V, ...]")
        if len(set(self.ids)) != len(self.rows):
            raise ValueError("duplicate feature IDs")

    @property
    def ids(self) -> list[str]:
        return [str(row["branch_id"]) for row in self.rows]

    @property
    def contents(self) -> np.ndarray:
        return _strings([row["content_id"] for row in self.rows])

    @property
    def attributes(self) -> np.ndarray:
        return _strings([row["attribute"] for row in self.rows])

    @property
    def bank_id(self) -> str:
        return hashlib.sha256(canonical_json({"sources": self.source_hashes, "ids": self.ids}).encode()).hexdigest()

    def select(self, attributes: Iterable[str]) -> FeatureBank:
        allowed = set(attributes)
        mask = np.asarray([row["attribute"] in allowed for row in self.rows], dtype=bool)
        return FeatureBank(
            self.features[mask], [row for row, keep in zip(self.rows, mask) if keep],
            [row for row in self.requests if row["attribute"] in allowed],
            self.layers, self.feature_shape, dict(self.source_hashes),
            [row for row in self.exclusions if row.get("attribute") in allowed],
        )

    def take(self, indices: Sequence[int] | np.ndarray) -> FeatureBank:
        indices = np.asarray(indices, dtype=int)
        rows = [self.rows[int(i)] for i in indices]
        contents = {row["content_id"] for row in rows}
        return FeatureBank(
            self.features[indices], rows,
            [row for row in self.requests if row["content_id"] in contents],
            self.layers, self.feature_shape, dict(self.source_hashes),
            [row for row in self.exclusions if row.get("content_id") in contents],
        )

    def component_indices(self, component: str) -> np.ndarray:
        grid = np.arange(self.features.shape[1]).reshape(self.feature_shape)
        if component == "kv":
            return grid.reshape(-1)
        if component not in {"k", "v"}:
            raise ValueError("component must be kv, k, or v")
        return grid[:, 0 if component == "k" else 1].reshape(-1)

    def chunks(self) -> list[dict[str, Any]]:
        width = int(np.prod(self.feature_shape[2:]))
        return [
            {"layer": layer, "component": component, "offset": (2 * i + j) * width, "width": width}
            for i, layer in enumerate(self.layers) for j, component in enumerate(("K", "V"))
        ]


def load_feature_bank(records_path: str | Path, kv_path: str | Path) -> FeatureBank:
    """Load final request records; missing features remain explicit exclusions.

    Duplicate final records are an error rather than an implicit last-write-wins
    choice. The acquisition worker must resolve retry attempts before this step.
    """
    requests: list[dict[str, Any]] = []
    indexed: dict[str, dict[str, Any]] = {}
    with Path(records_path).open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            row = json.loads(line)
            for key in ("branch_id", "content_id", "attribute"):
                if key not in row or not str(row[key]):
                    raise ValueError(f"missing {key} in record {line_number}")
                row[key] = str(row[key])
            if row["branch_id"] in indexed:
                raise ValueError(f"duplicate final request record: {row['branch_id']}")
            indexed[row["branch_id"]] = row
            requests.append(row)
    if not requests:
        raise ValueError("request records are empty")
    with np.load(kv_path, allow_pickle=False) as archive:
        for key in ("memory", "branch_ids", "layers"):
            if key not in archive:
                raise ValueError(f"K/V archive has no {key}")
        memory = np.asarray(archive["memory"], dtype=np.float64)
        ids = _strings(archive["branch_ids"])
        layers = tuple(int(x) for x in archive["layers"].reshape(-1))
        if memory.ndim < 4 or memory.shape[1:3] != (len(layers), 2):
            raise ValueError("memory must have shape [N, len(layers), 2, ...]")
        feature_shape = tuple(int(x) for x in memory.shape[1:])
        features = memory.reshape(memory.shape[0], int(np.prod(feature_shape)))
    if len(ids) != len(features) or len(set(ids.tolist())) != len(ids):
        raise ValueError("K/V IDs are duplicated or misaligned")
    if set(ids) - set(indexed):
        raise ValueError("K/V archive includes IDs absent from the request manifest")
    positions = {str(value): i for i, value in enumerate(ids)}
    kept: list[int] = []
    rows: list[dict[str, Any]] = []
    exclusions: list[dict[str, Any]] = []
    for row in requests:
        reason = None
        if row.get("matched_semantics") is not True:
            reason = "text_match_failed_or_unconfirmed"
        elif not row.get("audio_token_ids"):
            reason = "audio_tokens_missing"
        elif row["branch_id"] not in positions:
            reason = "feature_missing"
        elif not np.isfinite(features[positions[row["branch_id"]]]).all():
            reason = "feature_nonfinite"
        if reason:
            exclusions.append({"branch_id": row["branch_id"], "content_id": row["content_id"],
                               "attribute": row["attribute"], "reason": reason})
        else:
            kept.append(positions[row["branch_id"]])
            rows.append(row)
    return FeatureBank(
        features[np.asarray(kept, dtype=int)], rows, requests, layers, feature_shape,
        {"records_sha256": file_sha256(records_path), "kv_sha256": file_sha256(kv_path)}, exclusions,
    )


def assert_external_disjoint(train: FeatureBank, test: FeatureBank) -> None:
    if train.layers != test.layers or train.feature_shape != test.feature_shape:
        raise ValueError("external feature layout differs from training layout")
    for key in ("branch_id", "content_id"):
        overlap = {row[key] for row in train.requests} & {row[key] for row in test.requests}
        if overlap:
            raise ValueError(f"external {key} overlaps training: {sorted(overlap)[:5]}")
    banks: list[set[str]] = []
    for bank in (train, test):
        texts: set[str] = set()
        for row in bank.requests:
            text = row.get("target_text", row.get("exact_text"))
            if not isinstance(text, str) or not normalized_text(text):
                raise ValueError("external validation requires target_text on every request")
            texts.add(normalized_text(text))
        banks.append(texts)
    if banks[0] & banks[1]:
        raise ValueError("external normalized target text overlaps training")


def center_within_content(features: np.ndarray, contents: Sequence[str]) -> tuple[np.ndarray, np.ndarray, list[str]]:
    features = _matrix(features)
    contents = _strings(contents)
    if len(contents) != len(features) or len(features) == 0:
        raise ValueError("nonempty aligned training features/content IDs are required")
    unique = sorted(set(contents.tolist()))
    centered = np.empty_like(features)
    means = []
    for content in unique:
        mask = contents == content
        mean = features[mask].mean(axis=0)
        centered[mask] = features[mask] - mean
        means.append(mean)
    return centered, np.stack(means), unique


def right_singular_basis(matrix: np.ndarray, rank: int | None = None, *,
                         effective: bool = True, rank_cap: int | None = None) -> tuple[np.ndarray, np.ndarray, float]:
    matrix = _matrix(matrix)
    if matrix.shape[0] == 0:
        return np.zeros((matrix.shape[1], 0)), np.empty(0), 0.0
    _, values, vt = np.linalg.svd(matrix, full_matrices=False)
    tolerance = float(max(matrix.shape) * np.finfo(np.float64).eps * (values[0] if len(values) else 0.0))
    available = int(np.count_nonzero(values > tolerance)) if effective else len(values)
    if rank_cap is not None:
        available = min(available, max(0, int(rank_cap)))
    selected = available if rank is None else min(available, max(0, int(rank)))
    return vt[:selected].T.copy(), values, tolerance


def orthogonal_residual_basis(raw: np.ndarray, content: np.ndarray) -> np.ndarray:
    residual = raw - content @ (content.T @ raw)
    if residual.shape[1] == 0:
        return residual.copy()
    u, s, _ = np.linalg.svd(residual, full_matrices=False)
    # The input columns are orthonormal. Anchor the threshold at their unit
    # scale: when *all* columns lie in the content space, scaling only by the
    # residual's roundoff-size largest singular value would retain pure noise.
    tolerance = max(residual.shape) * np.finfo(np.float64).eps * max(1.0, float(s[0]) if len(s) else 0.0)
    return u[:, s > tolerance].copy()


def partial_content_residual_basis(raw: np.ndarray, content: np.ndarray, lam: float) -> np.ndarray:
    """orth((I-lambda*S*S.T)Br); 0 equals PCA, 1 equals original ParaGeo."""
    if not np.isfinite(lam) or not 0 <= lam <= 1:
        raise ValueError("content lambda must be finite and in [0, 1]")
    if lam == 0:
        return raw.copy()
    if lam == 1:
        return orthogonal_residual_basis(raw, content)
    if not raw.shape[1]:
        return raw.copy()
    adjusted = raw - lam * content @ (content.T @ raw)
    u, singular, _ = np.linalg.svd(adjusted, full_matrices=False)
    tol = max(adjusted.shape) * np.finfo(np.float64).eps * max(1.0, float(singular[0]))
    return u[:, singular > tol].copy()


@dataclass(frozen=True)
class ProbeSpec:
    method: str = "parageo"
    rank: int = 16
    component: str = "kv"
    basis_centering: str = "within_content"
    prototype: str = "mean"
    random_seed: int = 0
    content_orth_lambda: float = 1.0

    @property
    def name(self) -> str:
        suffix = f"-seed{self.random_seed}" if self.method == "random" else ""
        if self.method == "parageo" and self.content_orth_lambda != 1.0:
            suffix += f"-lambda{self.content_orth_lambda:g}"
        return f"{self.method}-r{self.rank}-{self.component}-{self.basis_centering}-{self.prototype}{suffix}"


@dataclass
class GeometryFit:
    spec: ProbeSpec
    feature_indices: np.ndarray
    mu_train: np.ndarray
    basis: np.ndarray | None
    raw_basis: np.ndarray
    content_basis: np.ndarray
    content_means: np.ndarray
    raw_singular_values: np.ndarray
    content_singular_values: np.ndarray
    content_tolerance: float
    training_ids: tuple[str, ...]
    training_content_ids: tuple[str, ...]
    projected_variance: float | None
    legacy_content_columns: bool = False

    def transform(self, features: np.ndarray) -> np.ndarray:
        residual = _matrix(features)[:, self.feature_indices] - self.mu_train
        return residual if self.basis is None else residual @ self.basis

    def transform_batch_centered(self, features: np.ndarray, contents: Sequence[str]) -> np.ndarray:
        residual, _, _ = center_within_content(_matrix(features)[:, self.feature_indices], contents)
        return residual if self.basis is None else residual @ self.basis


def fit_geometry(bank: FeatureBank, spec: ProbeSpec = ProbeSpec(), *,
                 legacy_content_columns: bool = False) -> GeometryFit:
    if spec.method not in {"full", "pca", "parageo", "random"}:
        raise ValueError(f"unknown projection method: {spec.method}")
    if spec.prototype not in {"mean", "svd"}:
        raise ValueError("prototype must be mean or svd")
    if not np.isfinite(spec.content_orth_lambda) or not 0 <= spec.content_orth_lambda <= 1:
        raise ValueError("Invalid content_orth_lambda; expected finite value in [0, 1]")
    if spec.method != "parageo" and spec.content_orth_lambda != 1.0:
        raise ValueError("Only ParaGeo may customize content_orth_lambda")
    if spec.rank < 1 or spec.basis_centering not in {"within_content", "global"}:
        raise ValueError("rank must be positive and basis centering must be explicit")
    indices = bank.component_indices(spec.component)
    selected = bank.features[:, indices]
    residual, content_means, unique_contents = center_within_content(selected, bank.contents)
    mu_train = content_means.mean(axis=0)  # Equal weight per TRAIN content.
    semantic_matrix = content_means - mu_train
    content, content_s, content_tol = right_singular_basis(
        semantic_matrix, 8 if legacy_content_columns else None,
        effective=not legacy_content_columns,
        rank_cap=None if legacy_content_columns else len(unique_contents) - 1,
    )
    basis_input = residual if spec.basis_centering == "within_content" else selected - mu_train
    # The full baseline needs no ambient identity matrix or costly SVD.
    if spec.method == "full":
        raw = np.zeros((len(indices), 0))
        raw_s = np.empty(0)
        basis = None
    elif spec.method == "random":
        rng = np.random.default_rng(spec.random_seed)
        width = min(spec.rank, len(indices))
        basis, _ = np.linalg.qr(rng.standard_normal((len(indices), width)), mode="reduced")
        raw, raw_s = np.zeros((len(indices), 0)), np.empty(0)
    else:
        raw, raw_s, _ = right_singular_basis(basis_input, spec.rank)
        basis = raw if spec.method == "pca" else partial_content_residual_basis(raw, content, spec.content_orth_lambda)
    energy = float(np.square(residual).sum())
    retained = energy if basis is None else float(np.square(residual @ basis).sum())
    return GeometryFit(
        spec, indices, mu_train, basis, raw, content, content_means, raw_s, content_s,
        content_tol, tuple(bank.ids), tuple(unique_contents),
        retained / energy if energy > 0 else None, legacy_content_columns,
    )


@dataclass
class PrototypeFit:
    mean: np.ndarray
    svd: np.ndarray
    counts: np.ndarray
    status: np.ndarray
    q: float


def fit_prototypes(z_train: np.ndarray, label_codes: np.ndarray, n_classes: int) -> PrototypeFit:
    z_train = np.asarray(z_train, dtype=np.float64)
    label_codes = np.asarray(label_codes, dtype=int)
    if z_train.ndim != 2 or len(z_train) != len(label_codes):
        raise ValueError("prototype training rows/labels do not align")
    if np.any((label_codes < 0) | (label_codes >= n_classes)):
        raise ValueError("prototype label codes are outside the frozen catalog")
    q = float(np.median(np.linalg.norm(z_train, axis=1))) if len(z_train) else 0.0
    means = np.zeros((n_classes, z_train.shape[1]), dtype=np.float64)
    directions = np.zeros_like(means)
    counts = np.bincount(label_codes, minlength=n_classes)
    status = np.full(n_classes, "no_training_samples", dtype="U32")
    for label in range(n_classes):
        samples = z_train[label_codes == label]
        if len(samples) == 0:
            continue
        mean = samples.mean(axis=0)
        magnitude = float(np.linalg.norm(mean))
        if q == 0 or magnitude <= PROTOTYPE_EPS * q:
            status[label] = "zero_mean"
            continue
        means[label] = mean
        _, _, vt = np.linalg.svd(samples, full_matrices=False)
        axis = vt[0]
        orientation = float(axis @ mean)
        if abs(orientation) <= PROTOTYPE_EPS * magnitude:
            directions[label] = mean
            status[label] = "svd_sign_fallback"
        else:
            directions[label] = np.copysign(1.0, orientation) * magnitude * axis
            status[label] = "ok"
    return PrototypeFit(means, directions, counts, status, q)


def _embed_rows(values: np.ndarray, indices: np.ndarray, full_width: int) -> np.ndarray:
    output = np.zeros((len(values), full_width), dtype=np.float64)
    output[:, indices] = values
    return output


def _embed_basis(values: np.ndarray, indices: np.ndarray, full_width: int) -> np.ndarray:
    output = np.zeros((full_width, values.shape[1]), dtype=np.float64)
    output[indices] = values
    return output


def signed_prototype_cosines(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    """Descriptive signed cosine; zero/no-coverage prototype pairs are undefined."""
    left_unit, left_norms = _unit_rows(np.asarray(left, dtype=np.float64))
    right_unit, right_norms = _unit_rows(np.asarray(right, dtype=np.float64))
    result = np.clip(left_unit @ right_unit.T, -1.0, 1.0)
    result[(left_norms[:, None] == 0) | (right_norms[None, :] == 0)] = np.nan
    return result


def _fit_protocol(rank: int, label_set: str, model_identity: Mapping[str, Any] | None,
                  protocol_metadata: Mapping[str, Any] | None) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION, "label_set": label_set, "spec": asdict(ProbeSpec(rank=rank)),
        "producer_source_sha256": file_sha256(__file__),
        "centering": "mean_of_training_content_means_only",
        "content_rank": "float64_effective_rank_capped_at_n_contents_minus_one",
        "prototype_eps": PROTOTYPE_EPS, "prototype_source": "same_training_shared_coordinates",
        "full_space_source": "training_within_content_centered_prototypes",
        "model_identity": dict(model_identity or {}), "model_identity_available": bool(model_identity),
        "extra": dict(protocol_metadata or {}),
    }


def save_frozen_artifact(bank: FeatureBank, catalog: Mapping[str, Mapping[str, Any]], output: str | Path,
                         *, rank: int = 16, label_set: str = "80", model_identity: Mapping[str, Any] | None = None,
                         protocol_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Fit once on the entire TRAIN bank; never accepts evaluation rows."""
    bank = bank.select(catalog)
    spec = ProbeSpec(rank=rank)
    fit = fit_geometry(bank, spec)
    if fit.basis is None or fit.basis.shape[1] == 0:
        raise ValueError("degenerate training geometry: cannot freeze a nonzero ParaGeo space")
    names = sorted(catalog)
    class_lookup = {name: i for i, name in enumerate(names)}
    labels = np.asarray([class_lookup[name] for name in bank.attributes], dtype=int)
    z_train = fit.transform(bank.features)
    prototypes = fit_prototypes(z_train, labels, len(names))
    if prototypes.q == 0:
        raise ValueError("degenerate training coordinate scale q=0")
    mean_directions = prototypes.mean @ fit.basis.T
    svd_directions = prototypes.svd @ fit.basis.T
    centered, _, _ = center_within_content(bank.features[:, fit.feature_indices], bank.contents)
    raw_prototypes = np.zeros_like(mean_directions)
    for label in range(len(names)):
        mask = labels == label
        if mask.any():
            raw_prototypes[label] = centered[mask].mean(axis=0)
    raw_norms = np.linalg.norm(raw_prototypes, axis=1)
    target_norms = np.linalg.norm(mean_directions, axis=1)
    impossible = (raw_norms == 0) & (target_norms > PROTOTYPE_EPS * prototypes.q)
    if impossible.any():
        raise ValueError("nonzero projected direction has a zero full-space prototype")
    ratios = np.divide(target_norms, raw_norms, out=np.zeros_like(target_norms), where=raw_norms > 0)
    full_directions = raw_prototypes * ratios[:, None]
    protocol = _fit_protocol(rank, label_set, model_identity, protocol_metadata)
    protocol_hash = hashlib.sha256(canonical_json(protocol).encode()).hexdigest()
    full_width = bank.features.shape[1]
    mu_full = np.zeros(full_width, dtype=np.float64)
    mu_full[fit.feature_indices] = fit.mu_train
    metadata = {
        **protocol, "protocol_hash": protocol_hash, "bank_id": bank.bank_id,
        "source_hashes": bank.source_hashes, "requests": len(bank.requests), "valid_features": len(bank.rows),
        "requested_rank": rank, "actual_rank": fit.basis.shape[1], "content_rank": fit.content_basis.shape[1],
        "content_rank_tolerance": fit.content_tolerance, "final_projected_variance": fit.projected_variance,
        "coverage_missing": [names[i] for i, count in enumerate(prototypes.counts) if count == 0],
        "svd_sign_fallbacks": int(np.sum(prototypes.status == "svd_sign_fallback")),
        "zero_prototypes": int(np.sum(prototypes.status == "zero_mean")),
        "training_content_ids": list(fit.training_content_ids), "training_ids": list(fit.training_ids),
        "training_target_texts": sorted({normalized_text(str(row.get("target_text", row.get("exact_text", "")))) for row in bank.requests}),
        "prototype_cosine_metadata": {
            "source": "training_only_shared_space_prototypes", "bank_id": bank.bank_id,
            "attribute_order_key": "attribute_names", "signed": True,
            "undefined_entries": "NaN for zero or uncovered prototype pairs",
            "interpretation": "descriptive training geometry; not evidence of held-out direction stability",
        },
        "cached_training_coordinates": "rows follow training_ids; (h-mu_train)@B; for train-only audit, never external test rows",
    }
    arrays: dict[str, np.ndarray] = {
        "schema_version": np.asarray(SCHEMA_VERSION), "protocol_hash": np.asarray(protocol_hash),
        "bank_id": np.asarray(bank.bank_id), "requested_rank": np.asarray(rank, dtype=np.int64),
        "input_model_hash": np.asarray(hashlib.sha256(canonical_json(dict(model_identity)).encode()).hexdigest() if model_identity else ""),
        "layers": np.asarray(bank.layers, dtype=np.int64), "feature_shape": np.asarray(bank.feature_shape, dtype=np.int64),
        "feature_indices": fit.feature_indices.astype(np.int64), "chunk_order_json": np.asarray(canonical_json(bank.chunks())),
        "attribute_names": np.asarray(names),
        "attribute_families": np.asarray([str(catalog[name].get("dimension", catalog[name].get("family", ""))) for name in names]),
        "basis": _embed_basis(fit.basis, fit.feature_indices, full_width),
        "raw_basis": _embed_basis(fit.raw_basis, fit.feature_indices, full_width),
        "content_basis": _embed_basis(fit.content_basis, fit.feature_indices, full_width),
        "mu_train": mu_full, "mean_coordinates": prototypes.mean, "svd_coordinates": prototypes.svd,
        "training_coordinates": z_train, "basis_gram": fit.basis.T @ fit.basis,
        "mean_prototype_cosines": signed_prototype_cosines(prototypes.mean, prototypes.mean),
        "svd_prototype_cosines": signed_prototype_cosines(prototypes.svd, prototypes.svd),
        "mean_svd_same_attribute_cosines": np.diag(signed_prototype_cosines(prototypes.mean, prototypes.svd)),
        "mean_directions": _embed_rows(mean_directions, fit.feature_indices, full_width),
        "svd_directions": _embed_rows(svd_directions, fit.feature_indices, full_width),
        "full_space_directions": _embed_rows(full_directions, fit.feature_indices, full_width),
        "full_space_prototypes": _embed_rows(raw_prototypes, fit.feature_indices, full_width),
        "attribute_counts": prototypes.counts.astype(np.int64), "prototype_status": prototypes.status,
        "training_ids": np.asarray(fit.training_ids), "training_content_ids": np.asarray(fit.training_content_ids),
        "content_singular_values": fit.content_singular_values, "raw_singular_values": fit.raw_singular_values,
        "metadata_json": np.asarray(canonical_json(metadata)),
    }
    digest = hashlib.sha256()
    for key in sorted(arrays):
        value = np.ascontiguousarray(arrays[key])
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(canonical_json(value.shape).encode())
        digest.update(value.tobytes())
    artifact_id = digest.hexdigest()
    arrays["artifact_id"] = np.asarray(artifact_id)
    output = Path(output)
    if output.exists():
        raise FileExistsError(f"refusing to overwrite a frozen artifact: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(prefix="." + output.name + ".", suffix=".tmp", dir=output.parent)
    try:
        with os.fdopen(descriptor, "wb") as handle:
            np.savez_compressed(handle, **arrays)
            handle.flush()
            os.fsync(handle.fileno())
        # Same-directory hard linking atomically publishes the closed artifact
        # and fails if another writer has already claimed the destination.
        os.link(temporary, output)
        directory = os.open(output.parent, os.O_RDONLY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)
    return {**metadata, "artifact_id": artifact_id, "artifact_path": str(output), "artifact_sha256": file_sha256(output)}


def load_frozen_artifact(path: str | Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key].copy() for key in archive.files}
    if str(arrays.get("schema_version", "")) != SCHEMA_VERSION:
        raise ValueError("unsupported frozen geometry schema")
    for key in ("basis", "mu_train", "mean_directions", "svd_directions", "full_space_directions",
                "attribute_names", "training_ids", "training_content_ids", "metadata_json", "artifact_id"):
        if key not in arrays:
            raise ValueError(f"frozen artifact missing {key}")
    digest = hashlib.sha256()
    for key in sorted(key for key in arrays if key != "artifact_id"):
        value = np.ascontiguousarray(arrays[key])
        digest.update(key.encode())
        digest.update(str(value.dtype).encode())
        digest.update(canonical_json(value.shape).encode())
        digest.update(value.tobytes())
    if digest.hexdigest() != str(arrays["artifact_id"]):
        raise ValueError("frozen artifact content hash does not match artifact_id")
    width, rank = arrays["basis"].shape
    count = len(arrays["attribute_names"])
    if rank < 1 or arrays["mu_train"].shape != (width,) or not np.isfinite(arrays["basis"]).all() or not np.isfinite(arrays["mu_train"]).all():
        raise ValueError("invalid frozen basis/reference dimensions")
    for key in ("mean_directions", "svd_directions", "full_space_directions"):
        if arrays[key].shape != (count, width) or not np.isfinite(arrays[key]).all():
            raise ValueError(f"invalid frozen directions: {key}")
    return arrays


def resume_frozen_summary(bank: FeatureBank, catalog: Mapping[str, Mapping[str, Any]], output: str | Path,
                          *, rank: int = 16, label_set: str = "80", model_identity: Mapping[str, Any] | None = None,
                          protocol_metadata: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """Recover a missing receipt from an intact identical artifact, without refit.

    An interruption may occur after the immutable NPZ is committed but before
    the summary/receipt is written. Changed inputs or source never qualify for
    recovery, and a partial/corrupted NPZ raises instead of being overwritten.
    """
    bank = bank.select(catalog)
    arrays = load_frozen_artifact(output)
    metadata = json.loads(str(arrays["metadata_json"]))
    protocol = _fit_protocol(rank, label_set, model_identity, protocol_metadata)
    expected_protocol = hashlib.sha256(canonical_json(protocol).encode()).hexdigest()
    if str(arrays["protocol_hash"]) != expected_protocol or metadata["protocol_hash"] != expected_protocol:
        raise ValueError("existing frozen artifact belongs to a different source/configuration")
    if str(arrays["bank_id"]) != bank.bank_id or arrays["training_ids"].tolist() != bank.ids:
        raise ValueError("existing frozen artifact belongs to a different training bank")
    if arrays["attribute_names"].tolist() != sorted(catalog):
        raise ValueError("existing frozen artifact has a different attribute catalog")
    return {**metadata, "artifact_id": str(arrays["artifact_id"]), "artifact_path": str(output),
            "artifact_sha256": file_sha256(output)}


def standard_specs(ranks: Sequence[int] = (4, 8, 16, 32), random_seeds: Sequence[int] = (0, 1, 2, 3, 4)) -> list[ProbeSpec]:
    """Prespecified main comparisons plus one-factor ablations; no cross product."""
    specs = [ProbeSpec(method="full"), ProbeSpec(method="pca"), ProbeSpec(), ProbeSpec(prototype="svd")]
    specs += [ProbeSpec(method="random", random_seed=int(seed)) for seed in random_seeds]
    specs += [ProbeSpec(rank=int(rank)) for rank in ranks if int(rank) != 16]
    specs += [ProbeSpec(component=component) for component in ("k", "v")]
    specs += [ProbeSpec(method="full", component=component) for component in ("k", "v")]
    specs += [ProbeSpec(basis_centering="global")]
    return list({spec.name: spec for spec in specs}.values())


def fit_many(bank: FeatureBank, specs: Sequence[ProbeSpec], *, legacy: bool = False) -> dict[str, GeometryFit]:
    """Reuse a training-only decomposition across ranks/prototype estimators."""
    prepared: dict[tuple[str, str], GeometryFit] = {}
    for spec in specs:
        if spec.method in {"pca", "parageo"}:
            key = (spec.component, spec.basis_centering)
            if key not in prepared:
                maximum = max(other.rank for other in specs if (other.component, other.basis_centering) == key
                              and other.method in {"pca", "parageo"})
                prepared[key] = fit_geometry(bank, replace(spec, method="pca", rank=maximum),
                                             legacy_content_columns=legacy)
    fits = {}
    for spec in specs:
        if spec.method in {"full", "random"}:
            fit = fit_geometry(bank, spec, legacy_content_columns=legacy)
        else:
            original = prepared[(spec.component, spec.basis_centering)]
            raw = original.raw_basis[:, :spec.rank]
            basis = raw if spec.method == "pca" else orthogonal_residual_basis(raw, original.content_basis)
            residual, _, _ = center_within_content(bank.features[:, original.feature_indices], bank.contents)
            energy = float(np.square(residual).sum())
            variance = float(np.square(residual @ basis).sum()) / energy if energy > 0 else None
            fit = replace(original, spec=spec, raw_basis=raw, basis=basis, projected_variance=variance)
        fits[spec.name] = fit
    # Match the retained ParaGeo dimension, not merely the requested rank. This
    # matters in small/degenerate folds where content residualization loses rank.
    for spec in specs:
        if spec.method != "random":
            continue
        reference = fits.get(replace(spec, method="parageo", prototype="mean", random_seed=0).name)
        if reference is None or reference.basis is None:
            continue
        fit = fits[spec.name]
        retained_rank = reference.basis.shape[1]
        rng = np.random.default_rng(spec.random_seed)
        random_matrix = rng.standard_normal((len(fit.feature_indices), retained_rank))
        basis, _ = np.linalg.qr(random_matrix, mode="reduced")
        residual, _, _ = center_within_content(bank.features[:, fit.feature_indices], bank.contents)
        energy = float(np.square(residual).sum())
        variance = float(np.square(residual @ basis).sum()) / energy if energy > 0 else None
        fits[spec.name] = replace(fit, basis=basis, projected_variance=variance)
    return fits


def _unit_rows(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    norms = np.linalg.norm(values, axis=1)
    result = np.divide(values, norms[:, None], out=np.zeros_like(values), where=norms[:, None] > 0)
    return result, norms


def permuted_labels(labels: np.ndarray, contents: Sequence[str], repeats: int, seed: int) -> np.ndarray:
    """One consistent within-content relabeling per draw, shared across LOCO folds."""
    if repeats < 0:
        raise ValueError("permutation repeats must be nonnegative")
    labels = np.asarray(labels, dtype=int)
    contents = _strings(contents)
    output = np.tile(labels, (repeats, 1))
    groups = [np.flatnonzero(contents == name) for name in sorted(set(contents.tolist()))]
    rng = np.random.default_rng(seed)
    for draw in range(repeats):
        for group in groups:
            output[draw, group] = rng.permutation(labels[group])
    return output


class FoldScorer:
    """Fixed feature kernels make mean-prototype permutations affordable in D.

    Class membership is rebuilt for every draw. SVD prototypes are additionally
    refitted for every draw, in the common low-dimensional training space.
    """
    def __init__(self, z_train: np.ndarray, z_query: np.ndarray, n_classes: int, prototype: str = "mean"):
        self.train = np.asarray(z_train, dtype=np.float64)
        self.query = np.asarray(z_query, dtype=np.float64)
        self.n_classes = n_classes
        self.prototype = prototype
        self.train_gram = self.train @ self.train.T
        self.cross_gram = self.query @ self.train.T
        normalized_train, self.train_norms = _unit_rows(self.train)
        normalized_query, self.query_norms = _unit_rows(self.query)
        self.pair_cosines = normalized_query @ normalized_train.T
        self.q = float(np.median(self.train_norms)) if len(self.train_norms) else 0.0
        self.valid_query = (self.query_norms > PROTOTYPE_EPS * self.q) & (self.q > 0)
        self.valid_pairs = self.valid_query[:, None] & (self.train_norms[None, :] > PROTOTYPE_EPS * self.q)

    def score(self, train_labels: np.ndarray, query_labels: np.ndarray) -> dict[str, np.ndarray]:
        train_labels = np.asarray(train_labels, dtype=int)
        query_labels = np.asarray(query_labels, dtype=int)
        scores = np.full((len(self.query), self.n_classes), -np.inf)
        counts = np.bincount(train_labels, minlength=self.n_classes)
        statuses = np.full(self.n_classes, "no_training_samples", dtype="U32")
        if self.prototype == "svd":
            proto = fit_prototypes(self.train, train_labels, self.n_classes)
            normalized, norms = _unit_rows(proto.svd)
            query_normalized, _ = _unit_rows(self.query)
            scores = query_normalized @ normalized.T
            scores[:, norms == 0] = -np.inf
            statuses = proto.status
        else:
            for label in range(self.n_classes):
                indices = np.flatnonzero(train_labels == label)
                if not len(indices):
                    continue
                # A centroid's scale 1/n cancels in cosine, so use sum norms.
                gram_block = self.train_gram[np.ix_(indices, indices)]
                squared_sum_norm = float(gram_block.sum())
                roundoff_bound = 16 * np.finfo(np.float64).eps * float(np.abs(gram_block).sum())
                if squared_sum_norm <= roundoff_bound:
                    # Cancellation can turn a zero centroid into a false small
                    # positive norm in the Gram formula. Recompute only these
                    # ambiguous sums explicitly in feature space.
                    summed_norm = float(np.linalg.norm(self.train[indices].sum(axis=0)))
                else:
                    summed_norm = float(np.sqrt(squared_sum_norm))
                if self.q == 0 or summed_norm <= len(indices) * PROTOTYPE_EPS * self.q:
                    statuses[label] = "zero_mean"
                    continue
                scores[:, label] = np.divide(
                    self.cross_gram[:, indices].sum(axis=1), self.query_norms * summed_norm,
                    out=np.full(len(self.query), -np.inf), where=self.query_norms > 0,
                )
                statuses[label] = "ok"
        scores[~self.valid_query] = -np.inf
        predictions = np.argmax(scores, axis=1) if self.n_classes else np.full(len(self.query), -1)
        if len(self.query):
            predictions[~np.isfinite(scores).any(axis=1)] = -1
        row_indices = np.arange(len(self.query))
        truth_scores = scores[row_indices, query_labels].copy()
        other_scores = scores.copy()
        other_scores[row_indices, query_labels] = -np.inf
        best_other = other_scores.max(axis=1) if self.n_classes else np.full(len(self.query), -np.inf)
        valid_others = np.isfinite(other_scores)
        other_count = valid_others.sum(axis=1)
        mean_other = np.divide(np.where(valid_others, other_scores, 0.0).sum(axis=1), other_count,
                               out=np.full(len(self.query), np.nan), where=other_count > 0)
        delta_align = np.where(np.isfinite(truth_scores) & np.isfinite(mean_other),
                               np.where(np.isfinite(truth_scores), truth_scores, 0.0) - mean_other, np.nan)
        same = (query_labels[:, None] == train_labels[None, :]) & self.valid_pairs
        different = (query_labels[:, None] != train_labels[None, :]) & self.valid_pairs
        same_count = same.sum(axis=1)
        different_count = different.sum(axis=1)
        same_cosine = np.divide((self.pair_cosines * same).sum(axis=1), same_count,
                                out=np.full(len(self.query), np.nan), where=same_count > 0)
        different_cosine = np.divide((self.pair_cosines * different).sum(axis=1), different_count,
                                     out=np.full(len(self.query), np.nan), where=different_count > 0)
        return {
            "predictions": predictions, "correct": predictions == query_labels,
            "truth_scores": truth_scores, "best_other": best_other,
            "mean_other_prototype_cosine": mean_other, "delta_align": delta_align,
            "valid_other_prototype_count": other_count, "valid_query": self.valid_query.copy(),
            "margin": np.where(np.isfinite(truth_scores) & np.isfinite(best_other),
                               np.nan_to_num(truth_scores, neginf=0.0) - np.nan_to_num(best_other, neginf=0.0), np.nan),
            "same_cosine": same_cosine, "different_cosine": different_cosine,
            "cosine_gap": same_cosine - different_cosine,
            "same_count": same_count, "different_count": different_count,
            "training_counts": counts[query_labels], "prototype_status": statuses[query_labels],
        }


def _finite(value: float | np.floating) -> float | None:
    return float(value) if np.isfinite(value) else None


def _mean(values: Sequence[float | None]) -> float | None:
    retained = [float(value) for value in values if value is not None and np.isfinite(value)]
    return float(np.mean(retained)) if retained else None


def _macro_content_gap(values: np.ndarray, contents: np.ndarray) -> float:
    means = []
    for content in sorted(set(contents.tolist())):
        local = values[contents == content]
        local = local[np.isfinite(local)]
        if len(local):
            means.append(float(local.mean()))
    return float(np.mean(means)) if means else float("nan")


def _macro_f1(samples: Sequence[dict[str, Any]], names: Sequence[str]) -> float:
    values = []
    for name in names:
        tp = sum(row["attribute"] == name and row["prediction"] == name for row in samples)
        fp = sum(row["attribute"] != name and row["prediction"] == name for row in samples)
        fn = sum(row["attribute"] == name and row["prediction"] != name for row in samples)
        denominator = 2 * tp + fp + fn
        values.append(2 * tp / denominator if denominator else 0.0)
    return float(np.mean(values)) if values else 0.0


def summarize_samples(samples: Sequence[dict[str, Any]], requests: Sequence[dict[str, Any]],
                      names: Sequence[str], *, bootstrap: int = 10000, seed: int = 14242424242) -> dict[str, Any]:
    unique_contents = sorted({str(row["content_id"]) for row in requests})
    per_content = []
    for content in unique_contents:
        rows = [row for row in samples if row["content_id"] == content]
        requested = sum(row["content_id"] == content for row in requests)
        per_content.append({
            "content_id": content, "requested": requested, "valid_features": len(rows),
            "correct": sum(row["correct"] for row in rows),
            "accuracy": sum(row["correct"] for row in rows) / len(rows) if rows else None,
            "mean_cosine_gap": _mean([row["cosine_gap"] for row in rows]),
            "mean_delta_align": _mean([row["delta_align"] for row in rows]),
            "defined_delta_align_samples": sum(row["delta_align"] is not None for row in rows),
        })
    correct = sum(row["correct"] for row in samples)
    same_n = sum(row["same_training_pairs"] for row in samples)
    different_n = sum(row["different_training_pairs"] for row in samples)
    same_sum = sum((row["same_cosine"] or 0.0) * row["same_training_pairs"] for row in samples)
    different_sum = sum((row["different_cosine"] or 0.0) * row["different_training_pairs"] for row in samples)
    metrics: dict[str, Any] = {
        "requested": len(requests), "valid_features": len(samples), "correct": correct,
        "feature_coverage": len(samples) / len(requests) if requests else None,
        "accuracy_on_valid_features": correct / len(samples) if samples else None,
        "valid_and_correct_per_request": correct / len(requests) if requests else None,
        "macro_f1_fixed_catalog_on_valid_features": _macro_f1(samples, names),
        "mean_truth_similarity": _mean([row["truth_similarity"] for row in samples]),
        "mean_class_margin": _mean([row["class_margin"] for row in samples]),
        "macro_content_delta_align": _mean([row["mean_delta_align"] for row in per_content]),
        "defined_delta_align_samples": sum(row["delta_align"] is not None for row in samples),
        "defined_delta_align_contents": sum(row["mean_delta_align"] is not None for row in per_content),
        "delta_align_definition": "truth prototype cosine minus mean cosine of other finite, nonzero training prototypes; mean within each content then equal mean over defined contents",
        "near_zero_or_undefined_queries": sum(not row["valid_query"] for row in samples),
        "query_to_training_same_label_pair_cosine": same_sum / same_n if same_n else None,
        "query_to_training_different_label_pair_cosine": different_sum / different_n if different_n else None,
        "macro_content_cosine_gap": _mean([row["mean_cosine_gap"] for row in per_content]),
        "content_clusters": len(unique_contents), "per_content": per_content,
        "uncovered_truth_samples": sum(row["training_count_for_truth"] == 0 for row in samples),
        "undefined_or_zero_prediction_samples": sum(row["prediction"] is None for row in samples),
        "uniform_request_chance_reference": 1 / len(names),
        "bootstrap_note": "content-cluster percentile intervals are descriptive; there are few independent contents",
    }
    if bootstrap and unique_contents:
        rng = np.random.default_rng(seed)
        counts = np.asarray([row["valid_features"] for row in per_content], dtype=float)
        corrects = np.asarray([row["correct"] for row in per_content], dtype=float)
        gaps = np.asarray([row["mean_cosine_gap"] if row["mean_cosine_gap"] is not None else np.nan for row in per_content])
        alignments = np.asarray([row["mean_delta_align"] if row["mean_delta_align"] is not None else np.nan for row in per_content])
        accuracy_draws, gap_draws, alignment_draws = [], [], []
        for _ in range(bootstrap):
            chosen = rng.integers(len(unique_contents), size=len(unique_contents))
            denominator = counts[chosen].sum()
            if denominator:
                accuracy_draws.append(float(corrects[chosen].sum() / denominator))
            finite_gaps = gaps[chosen][np.isfinite(gaps[chosen])]
            if len(finite_gaps):
                gap_draws.append(float(finite_gaps.mean()))
            finite_alignments = alignments[chosen][np.isfinite(alignments[chosen])]
            if len(finite_alignments):
                alignment_draws.append(float(finite_alignments.mean()))
        metrics["cluster_bootstrap_repeats"] = bootstrap
        metrics["accuracy_cluster_ci95"] = np.quantile(accuracy_draws, [.025, .975]).tolist() if accuracy_draws else None
        metrics["cosine_gap_cluster_ci95"] = np.quantile(gap_draws, [.025, .975]).tolist() if gap_draws else None
        metrics["delta_align_cluster_ci95"] = np.quantile(alignment_draws, [.025, .975]).tolist() if alignment_draws else None
    return metrics


def _permutation_summary(observed: float | None, null: np.ndarray) -> dict[str, Any]:
    finite = np.asarray(null, dtype=float)
    finite = finite[np.isfinite(finite)]
    if observed is None or not len(finite):
        return {"observed": observed, "valid_draws": len(finite), "p_greater_equal_plus_one": None}
    return {
        "observed": observed, "valid_draws": len(finite), "null_mean": float(finite.mean()),
        "null_q05_q95": np.quantile(finite, [.05, .95]).tolist(),
        "p_greater_equal_plus_one": float((1 + np.sum(finite >= observed)) / (len(finite) + 1)),
        "tail": "greater_or_equal", "conditional_on": "features, content membership, and within-content label counts",
    }


def _write_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(canonical_json(row) + "\n")
    temporary.replace(path)


def coverage_report(bank: FeatureBank, names: Sequence[str]) -> dict[str, Any]:
    def group(key: str, values: Sequence[str]) -> list[dict[str, Any]]:
        return [{key: value, "requested": sum(row[key] == value for row in bank.requests),
                 "valid_features": sum(row[key] == value for row in bank.rows)} for value in values]
    def family(row: Mapping[str, Any]) -> str:
        return str(row.get("dimension", row.get("family", str(row["attribute"]).split("::")[0])))
    families = sorted({family(row) for row in bank.requests})
    return {
        "requested": len(bank.requests), "valid_features": len(bank.rows), "excluded": len(bank.exclusions),
        "by_content": group("content_id", sorted({row["content_id"] for row in bank.requests})),
        "by_attribute": group("attribute", names), "exclusions": bank.exclusions,
        "by_family": [{"family": value, "requested": sum(family(row) == value for row in bank.requests),
                       "valid_features": sum(family(row) == value for row in bank.rows)} for value in families],
    }


def _frozen_fit(artifact: Mapping[str, np.ndarray], bank: FeatureBank, spec: ProbeSpec) -> GeometryFit:
    metadata = json.loads(str(artifact["metadata_json"]))
    if str(artifact["bank_id"]) != bank.bank_id or set(artifact["training_ids"].tolist()) != set(bank.ids):
        raise ValueError("frozen artifact was not fitted on this exact selected training bank")
    if int(artifact["requested_rank"]) != spec.rank or spec.component != "kv":
        raise ValueError("frozen artifact configuration does not match the requested primary probe")
    if metadata.get("producer_source_sha256") != file_sha256(__file__):
        raise ValueError("geometry source changed since artifact fitting; use a new explicitly versioned fit/run")
    return GeometryFit(
        spec, np.arange(bank.features.shape[1]), np.asarray(artifact["mu_train"], dtype=float),
        np.asarray(artifact["basis"], dtype=float), np.asarray(artifact["raw_basis"], dtype=float),
        np.asarray(artifact["content_basis"], dtype=float), np.empty((0, bank.features.shape[1])),
        np.asarray(artifact["raw_singular_values"], dtype=float), np.asarray(artifact["content_singular_values"], dtype=float),
        float(metadata["content_rank_tolerance"]), tuple(bank.ids), tuple(artifact["training_content_ids"].tolist()),
        metadata.get("final_projected_variance"), False,
    )


def run_evaluation(train: FeatureBank, catalog: Mapping[str, Mapping[str, Any]], output_dir: str | Path,
                    *, test: FeatureBank | None = None, specs: Sequence[ProbeSpec] | None = None,
                    permutations: int = 1000, bootstrap: int = 10000, seed: int = 15242424242,
                    permutation_all: bool = False, protocol: str = "strict_train_only",
                    frozen_artifact: str | Path | None = None) -> dict[str, Any]:
    """Run LOCO or independent held-out content, writing every scored sample.

    Legacy results are explicitly named and should be placed in their own output
    directory. Independent testing never fits or centers by the new sentences.
    """
    if protocol not in {"strict_train_only", "legacy_fixed_basis_8_columns", "legacy_fixed_basis_effective_rank"}:
        raise ValueError("unknown evaluation protocol")
    if protocol != "strict_train_only" and test is not None:
        raise ValueError("legacy batch preprocessing is not an independent-content evaluation")
    if permutations < 0 or bootstrap < 0:
        raise ValueError("resampling counts must be nonnegative")
    names = sorted(catalog)
    train = train.select(names)
    if test is not None:
        test = test.select(names)
        assert_external_disjoint(train, test)
    if len(train.features) == 0:
        raise ValueError("no valid training features; report coverage and repair acquisition first")
    specs = list(specs or standard_specs())
    class_lookup = {name: i for i, name in enumerate(names)}
    labels = np.asarray([class_lookup[name] for name in train.attributes], dtype=int)
    query_labels = labels if test is None else np.asarray([class_lookup[name] for name in test.attributes], dtype=int)
    evaluation_bank = train if test is None else test
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "schema_version": SCHEMA_VERSION, "protocol": protocol,
        "producer_source_sha256": file_sha256(__file__),
        "analysis": "LOCO" if test is None else "independent_content",
        "train_bank_id": train.bank_id, "test_bank_id": evaluation_bank.bank_id,
        "attribute_names": names, "specs": [asdict(spec) for spec in specs],
        "permutations": permutations, "bootstrap": bootstrap, "seed": seed,
        "permutation_all": permutation_all,
        "frozen_artifact_sha256": file_sha256(frozen_artifact) if frozen_artifact else None,
        "primary_structural_statistic": "macro_content_delta_align",
        "secondary_feature_statistic": "macro_content_cosine_gap_between_query_and_training_features",
        "classification_statistic": "accuracy_on_valid_features_with_missing_prototypes_counted_incorrect",
        "no_multiple_testing_adjustment": "only the prespecified primary claim is confirmatory; other comparisons are descriptive",
    }
    manifest_path = output_dir / "analysis_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("output directory belongs to a different frozen analysis")
    _write_json(manifest_path, manifest)
    _write_json(output_dir / "train_coverage.json", coverage_report(train, names))
    _write_json(output_dir / "evaluation_coverage.json", coverage_report(evaluation_bank, names))
    label_draws = permuted_labels(labels, train.contents, permutations, stable_seed(seed, "training"))
    query_draws = label_draws if test is None else permuted_labels(
        query_labels, test.contents, permutations, stable_seed(seed, "independent_test"))
    all_train_indices = np.arange(len(train.rows))
    if test is None:
        folds = [(content, np.flatnonzero(train.contents != content), np.flatnonzero(train.contents == content))
                 for content in sorted({row["content_id"] for row in train.requests})]
        if len(folds) < 2:
            raise ValueError("LOCO requires at least two requested contents")
    else:
        folds = [("independent_test", all_train_indices, np.arange(len(test.rows)))]
    samples: dict[str, list[dict[str, Any]]] = {spec.name: [] for spec in specs}
    fitting_records: dict[str, list[dict[str, Any]]] = {spec.name: [] for spec in specs}
    null_correct = {spec.name: np.zeros(permutations) for spec in specs}
    null_gap_sums = {spec.name: np.zeros(permutations) for spec in specs}
    null_gap_counts = {spec.name: np.zeros(permutations) for spec in specs}
    null_alignment_sums = {spec.name: np.zeros(permutations) for spec in specs}
    null_alignment_counts = {spec.name: np.zeros(permutations) for spec in specs}
    permutation_enabled = {
        spec.name: bool(permutations and (permutation_all or
            (spec.component == "kv" and spec.rank == 16 and spec.basis_centering == "within_content"
             and spec.method in {"full", "pca", "parageo"}))) for spec in specs
    }
    globally_fitted = fit_many(train, specs, legacy=protocol.endswith("8_columns")) if protocol != "strict_train_only" else None
    artifact = load_frozen_artifact(frozen_artifact) if frozen_artifact else None
    if artifact is not None and test is None:
        raise ValueError("an all-training frozen artifact must not be used inside LOCO")
    for fold_name, train_indices, query_indices in folds:
        if not len(query_indices):
            continue  # Coverage files retain this requested, feature-empty content.
        fold_train = train.take(train_indices)
        fits = globally_fitted or fit_many(fold_train, specs)
        transform_cache: dict[tuple[Any, ...], tuple[np.ndarray, np.ndarray]] = {}
        for spec in specs:
            fitted = fits[spec.name]
            if artifact is not None and spec.method == "parageo" and spec.rank == 16 and spec.component == "kv" and spec.basis_centering == "within_content":
                fitted = _frozen_fit(artifact, train, spec)
            transform_key = (spec.method, spec.rank, spec.component, spec.basis_centering, spec.random_seed)
            if transform_key not in transform_cache:
                if protocol == "strict_train_only":
                    train_z = fitted.transform(train.features[train_indices])
                    query_z = fitted.transform(evaluation_bank.features[query_indices])
                else:
                    all_z = fitted.transform_batch_centered(train.features, train.contents)
                    train_z, query_z = all_z[train_indices], all_z[query_indices]
                transform_cache[transform_key] = train_z, query_z
            train_z, query_z = transform_cache[transform_key]
            scorer = FoldScorer(train_z, query_z, len(names), spec.prototype)
            observed = scorer.score(labels[train_indices], query_labels[query_indices])
            for local, index in enumerate(query_indices):
                row = evaluation_bank.rows[int(index)]
                prediction = int(observed["predictions"][local])
                samples[spec.name].append({
                    "branch_id": row["branch_id"], "content_id": row["content_id"], "attribute": row["attribute"],
                    "fold": fold_name, "protocol": protocol, "method": spec.name,
                    "prediction": names[prediction] if prediction >= 0 else None,
                    "correct": bool(observed["correct"][local]),
                    "truth_similarity": _finite(observed["truth_scores"][local]),
                    "best_other_similarity": _finite(observed["best_other"][local]),
                    "class_margin": _finite(observed["margin"][local]),
                    "mean_other_prototype_cosine": _finite(observed["mean_other_prototype_cosine"][local]),
                    "delta_align": _finite(observed["delta_align"][local]),
                    "valid_other_prototype_count": int(observed["valid_other_prototype_count"][local]),
                    "valid_query": bool(observed["valid_query"][local]),
                    "same_cosine": _finite(observed["same_cosine"][local]),
                    "different_cosine": _finite(observed["different_cosine"][local]),
                    "cosine_gap": _finite(observed["cosine_gap"][local]),
                    "same_training_pairs": int(observed["same_count"][local]),
                    "different_training_pairs": int(observed["different_count"][local]),
                    "training_count_for_truth": int(observed["training_counts"][local]),
                    "prototype_status": str(observed["prototype_status"][local]),
                })
            fitting_records[spec.name].append({
                "fold": fold_name, "fitting_ids": list(fitted.training_ids),
                "fitting_content_ids": list(fitted.training_content_ids),
                "prototype_training_ids": fold_train.ids,
                "test_ids": [evaluation_bank.ids[int(index)] for index in query_indices],
                "requested_rank": spec.rank,
                "actual_rank": len(fitted.feature_indices) if fitted.basis is None else fitted.basis.shape[1],
                "content_rank": fitted.content_basis.shape[1], "content_tolerance": fitted.content_tolerance,
                "content_singular_values": fitted.content_singular_values.tolist(),
                "final_residual_variance_retained": fitted.projected_variance,
                "test_batch_centering": protocol != "strict_train_only",
            })
            if permutation_enabled[spec.name]:
                contents = evaluation_bank.contents[query_indices]
                for draw in range(permutations):
                    shuffled = scorer.score(label_draws[draw, train_indices], query_draws[draw, query_indices])
                    null_correct[spec.name][draw] += shuffled["correct"].sum()
                    # Each content contributes once, irrespective of its valid row count.
                    for content in sorted(set(contents.tolist())):
                        local = shuffled["cosine_gap"][contents == content]
                        local = local[np.isfinite(local)]
                        if len(local):
                            null_gap_sums[spec.name][draw] += local.mean()
                            null_gap_counts[spec.name][draw] += 1
                        local_alignment = shuffled["delta_align"][contents == content]
                        local_alignment = local_alignment[np.isfinite(local_alignment)]
                        if len(local_alignment):
                            null_alignment_sums[spec.name][draw] += local_alignment.mean()
                            null_alignment_counts[spec.name][draw] += 1
    results: dict[str, Any] = {}
    for spec in specs:
        method_dir = output_dir / spec.name
        metric = summarize_samples(samples[spec.name], evaluation_bank.requests, names,
                                   bootstrap=bootstrap, seed=stable_seed(seed, spec.name, "bootstrap"))
        metric["spec"] = asdict(spec)
        metric["permutation_enabled"] = permutation_enabled[spec.name]
        if permutation_enabled[spec.name]:
            accuracy_null = null_correct[spec.name] / len(samples[spec.name]) if samples[spec.name] else np.full(permutations, np.nan)
            gap_null = np.divide(null_gap_sums[spec.name], null_gap_counts[spec.name],
                                 out=np.full(permutations, np.nan), where=null_gap_counts[spec.name] > 0)
            alignment_null = np.divide(null_alignment_sums[spec.name], null_alignment_counts[spec.name],
                                       out=np.full(permutations, np.nan), where=null_alignment_counts[spec.name] > 0)
            metric["accuracy_permutation"] = _permutation_summary(metric["accuracy_on_valid_features"], accuracy_null)
            metric["cosine_gap_permutation"] = _permutation_summary(metric["macro_content_cosine_gap"], gap_null)
            metric["delta_align_permutation"] = _permutation_summary(metric["macro_content_delta_align"], alignment_null)
            method_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(method_dir / "conditional_null.npz", accuracy=accuracy_null,
                                macro_content_cosine_gap=gap_null, macro_content_delta_align=alignment_null)
        _write_jsonl(method_dir / "samples.jsonl", samples[spec.name])
        scored_by_id = {row["branch_id"]: row for row in samples[spec.name]}
        excluded_by_id = {row["branch_id"]: row["reason"] for row in evaluation_bank.exclusions}
        requested_outcomes = []
        for request in evaluation_bank.requests:
            scored = scored_by_id.get(request["branch_id"])
            requested_outcomes.append({
                "branch_id": request["branch_id"], "content_id": request["content_id"],
                "attribute": request["attribute"], "valid_feature": scored is not None,
                "prediction": scored["prediction"] if scored else None,
                "correct_on_valid_features": scored["correct"] if scored else None,
                "valid_and_correct": bool(scored and scored["correct"]),
                "exclusion_reason": None if scored else excluded_by_id.get(request["branch_id"], "not_scored"),
            })
        _write_jsonl(method_dir / "requested_outcomes.jsonl", requested_outcomes)
        _write_json(method_dir / "fit_audit.json", fitting_records[spec.name])
        _write_json(method_dir / "metrics.json", metric)
        results[spec.name] = metric
    paired = paired_method_differences(samples, specs, bootstrap=bootstrap, seed=seed)
    _write_json(output_dir / "paired_method_differences.json", paired)
    _write_json(output_dir / "summary.json", {"manifest": manifest, "methods": results, "paired_differences": paired})
    return {"manifest": manifest, "methods": results, "paired_differences": paired}


def paired_method_differences(samples: Mapping[str, Sequence[dict[str, Any]]], specs: Sequence[ProbeSpec],
                              *, bootstrap: int, seed: int) -> dict[str, Any]:
    """Paired, content-cluster differences; no declaration of a winning method."""
    baseline = ProbeSpec().name
    if baseline not in samples:
        return {}
    reference = {row["branch_id"]: row for row in samples[baseline]}
    output = {}
    for spec in specs:
        if spec.name == baseline:
            continue
        candidate = {row["branch_id"]: row for row in samples[spec.name]}
        if set(candidate) != set(reference):
            raise ValueError("methods were evaluated on different feature-valid rows")
        per_content = []
        for content in sorted({row["content_id"] for row in reference.values()}):
            ids = [key for key, row in reference.items() if row["content_id"] == content]
            gaps = [candidate[key]["cosine_gap"] - reference[key]["cosine_gap"] for key in ids
                    if candidate[key]["cosine_gap"] is not None and reference[key]["cosine_gap"] is not None]
            alignments = [candidate[key]["delta_align"] - reference[key]["delta_align"] for key in ids
                          if candidate[key]["delta_align"] is not None and reference[key]["delta_align"] is not None]
            per_content.append({
                "content_id": content, "n": len(ids),
                "correct_difference": sum(int(candidate[key]["correct"]) - int(reference[key]["correct"]) for key in ids),
                "gap_difference": float(np.mean(gaps)) if gaps else None,
                "delta_align_difference": float(np.mean(alignments)) if alignments else None,
                "paired_defined_delta_align_samples": len(alignments),
            })
        result = {
            "difference_order": f"{spec.name} minus {baseline}", "per_content": per_content,
            "accuracy_difference": sum(row["correct_difference"] for row in per_content) / len(reference) if reference else None,
            "macro_content_gap_difference": _mean([row["gap_difference"] for row in per_content]),
            "macro_content_delta_align_difference": _mean([row["delta_align_difference"] for row in per_content]),
            "interpretation": "descriptive paired difference; small content-cluster count and multiple comparisons",
        }
        if bootstrap and per_content:
            rng = np.random.default_rng(stable_seed(seed, spec.name, "paired"))
            corrects = np.asarray([row["correct_difference"] for row in per_content])
            counts = np.asarray([row["n"] for row in per_content])
            gaps = np.asarray([row["gap_difference"] if row["gap_difference"] is not None else np.nan for row in per_content])
            alignments = np.asarray([row["delta_align_difference"] if row["delta_align_difference"] is not None else np.nan for row in per_content])
            draws_accuracy, draws_gap, draws_alignment = [], [], []
            for _ in range(bootstrap):
                chosen = rng.integers(len(per_content), size=len(per_content))
                draws_accuracy.append(float(corrects[chosen].sum() / counts[chosen].sum()))
                selected = gaps[chosen][np.isfinite(gaps[chosen])]
                if len(selected):
                    draws_gap.append(float(selected.mean()))
                selected_alignment = alignments[chosen][np.isfinite(alignments[chosen])]
                if len(selected_alignment):
                    draws_alignment.append(float(selected_alignment.mean()))
            result["accuracy_difference_ci95"] = np.quantile(draws_accuracy, [.025, .975]).tolist()
            result["gap_difference_ci95"] = np.quantile(draws_gap, [.025, .975]).tolist() if draws_gap else None
            result["delta_align_difference_ci95"] = np.quantile(draws_alignment, [.025, .975]).tolist() if draws_alignment else None
        output[spec.name] = result
    return output


def direction_consistency_from_sum(unit_sum: np.ndarray, count: int) -> float | None:
    """Mean signed cosine of all distinct unit-vector pairs, without expansion."""
    if count < 2:
        return None
    return float(np.clip((float(unit_sum @ unit_sum) - count) / (count * (count - 1)), -1.0, 1.0))


def descriptive_jackknife(target: float | None, leave_one_out: Sequence[float | None]) -> dict[str, Any]:
    valid = [float(value) for value in leave_one_out if value is not None and np.isfinite(value)]
    count = len(leave_one_out)
    standard_error = None
    if count >= 2 and len(valid) == count:
        values = np.asarray(valid, dtype=np.float64)
        standard_error = float(np.sqrt((count - 1) / count * np.square(values - values.mean()).sum()))
    return {
        "target": target, "requested_content_clusters": count, "defined_replicates": len(valid),
        "mean_leave_one_out": float(np.mean(valid)) if valid else None,
        "standard_error_descriptive": standard_error,
        "interpretation": "descriptive leave-one-content-out variation; no p-value or confidence-coverage claim",
    }


def _common_kv_cosine(left: np.ndarray, right: np.ndarray, basis_gram: np.ndarray) -> float | None:
    left_squared = float(left @ basis_gram @ left)
    right_squared = float(right @ basis_gram @ right)
    if left_squared <= 0 or right_squared <= 0:
        return None
    return float(np.clip((left @ basis_gram @ right) / np.sqrt(left_squared * right_squared), -1.0, 1.0))


def _disjoint_half_audit(bank: FeatureBank, z: np.ndarray, basis_gram: np.ndarray, names: list[str],
                         families: Mapping[str, str], contents: list[str], seed: int) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    metadata: dict[str, Any] = {
        "descriptive_only": True, "seed": seed,
        "basis_scope": "shared_full_training_frozen_basis_and_reference",
        "comparison_space": "common_full_KV_via_B_transpose_B",
        "interpretation": "disjoint attribute rows conditional on shared geometry; not independent replication of the geometry fit",
        "partition_selection": "one stable-hash ordering fixed before examining directions; no partition search",
    }
    if len(contents) != 8:
        return [], {**metadata, "status": "not_applicable_expected_eight_requested_contents",
                    "requested_content_count": len(contents)}
    ordered = sorted(contents, key=lambda value: (stable_seed(seed, "direction_audit_halves", value), value))
    half_a, half_b = ordered[:4], ordered[4:]
    masks = [np.isin(bank.contents, group) for group in (half_a, half_b)]
    lookup = {name: index for index, name in enumerate(names)}
    labels = np.asarray([lookup[name] for name in bank.attributes], dtype=int)
    prototypes = [fit_prototypes(z[mask], labels[mask], len(names)) for mask in masks]
    gram = np.asarray(basis_gram, dtype=np.float64)
    records = []
    for index, name in enumerate(names):
        first, second = prototypes
        statuses = [str(proto.status[index]) for proto in prototypes]
        protocol_cosine = _common_kv_cosine(first.svd[index], second.svd[index], gram)
        records.append({
            "attribute": name, "family": families[name],
            "half_a_training_count": int(first.counts[index]), "half_b_training_count": int(second.counts[index]),
            "half_a_status": statuses[0], "half_b_status": statuses[1],
            "half_a_mean_coordinates": first.mean[index].tolist(), "half_b_mean_coordinates": second.mean[index].tolist(),
            "half_a_svd_coordinates": first.svd[index].tolist(), "half_b_svd_coordinates": second.svd[index].tolist(),
            "mean_prototype_signed_cosine": _common_kv_cosine(first.mean[index], second.mean[index], gram),
            "protocol_svd_prototype_signed_cosine": protocol_cosine,
            "svd_axis_signed_cosine": protocol_cosine if statuses == ["ok", "ok"] else None,
            "svd_axis_exclusion_reason": None if statuses == ["ok", "ok"] and protocol_cosine is not None
                                         else "zero_missing_or_mean_fallback_is_not_an_SVD_axis",
        })
    def summarize(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        result: dict[str, Any] = {"attributes": len(rows)}
        for key in ("mean_prototype_signed_cosine", "protocol_svd_prototype_signed_cosine", "svd_axis_signed_cosine"):
            result[key] = _mean([row[key] for row in rows])
            result[key + "_defined_attributes"] = sum(row[key] is not None for row in rows)
        result["attributes_with_at_least_two_observations_in_both_halves"] = sum(
            row["half_a_training_count"] >= 2 and row["half_b_training_count"] >= 2 for row in rows)
        return result
    return records, {
        **metadata, "status": "complete", "half_a_contents": half_a, "half_b_contents": half_b,
        "half_a_q": prototypes[0].q, "half_b_q": prototypes[1].q,
        "half_a_feature_rows": int(masks[0].sum()), "half_b_feature_rows": int(masks[1].sum()),
        "all_attributes": summarize(records),
        "by_family": {family: summarize([row for row in records if row["family"] == family])
                      for family in sorted(set(families.values()))},
    }


def run_direction_audit(train: FeatureBank, catalog: Mapping[str, Mapping[str, Any]],
                         frozen_artifact: str | Path, output_dir: str | Path, *, label_set: str = "80",
                         disjoint_halves: bool = False, seed: int = 15242424242) -> dict[str, Any]:
    """Optional preplanned TRAIN-only within-family direction consistency audit.

    No independent test bank is accepted. The only half-bank operation refits
    low-dimensional prototypes conditional on the common full-training frozen
    geometry, and does not fit new shared bases or select a favorable partition.
    """
    names = sorted(catalog)
    train = train.select(names)
    artifact = load_frozen_artifact(frozen_artifact)
    metadata = json.loads(str(artifact["metadata_json"]))
    if metadata.get("label_set") != label_set or artifact["attribute_names"].tolist() != names:
        raise ValueError("direction audit catalog/label set does not match the frozen artifact")
    families = {name: str(catalog[name].get("dimension", catalog[name].get("family", ""))) for name in names}
    if any(not value for value in families.values()) or artifact["attribute_families"].tolist() != [families[name] for name in names]:
        raise ValueError("direction audit family metadata differs from the frozen artifact")
    fitted = _frozen_fit(artifact, train, ProbeSpec(rank=int(artifact["requested_rank"])))
    if "training_coordinates" not in artifact or "basis_gram" not in artifact:
        raise ValueError("direction audit needs cached training coordinates/Gram from the current frozen fitter")
    z, basis_gram = np.asarray(artifact["training_coordinates"], dtype=np.float64), np.asarray(artifact["basis_gram"], dtype=np.float64)
    rank = fitted.basis.shape[1]
    if z.shape != (len(train.rows), rank) or basis_gram.shape != (rank, rank) or not np.isfinite(z).all() or not np.isfinite(basis_gram).all():
        raise ValueError("invalid cached frozen training-coordinate/Gram dimensions or values")
    q = float(np.median(np.linalg.norm(z, axis=1))) if len(z) else 0.0
    if q <= 0:
        raise ValueError("direction audit requires nondegenerate frozen training coordinates")
    contents = sorted({row["content_id"] for row in train.requests})
    requested_cells = {(row["content_id"], row["attribute"]) for row in train.requests}
    if len(requested_cells) != len(train.requests) or any(
            {attribute for content, attribute in requested_cells if content == name} != set(names) for name in contents):
        raise ValueError("direction audit requires one final request per training content/catalog attribute")
    positions: dict[tuple[str, str], int] = {}
    for index, row in enumerate(train.rows):
        cell = (row["content_id"], row["attribute"])
        if cell in positions:
            raise ValueError("multiple retained feature observations for one direction-audit cell")
        positions[cell] = index
    pairs = [(first, second) for first, second in combinations(names, 2) if families[first] == families[second]]
    root = Path(output_dir)
    protocol_document = Path(__file__).resolve().parents[2] / "docs/GEOMETRY_PROTOCOL.md"
    manifest = {
        "schema_version": "parageo_training_direction_audit_v1", "descriptive_only": True,
        "label_set": label_set, "train_bank_id": train.bank_id, "training_source_hashes": train.source_hashes,
        "frozen_artifact_id": str(artifact["artifact_id"]), "frozen_artifact_sha256": file_sha256(frozen_artifact),
        "producer_source_sha256": file_sha256(__file__),
        "protocol_document_sha256": file_sha256(protocol_document) if protocol_document.is_file() else None,
        "requested_training_contents": contents, "attribute_names": names, "attribute_families": families,
        "pair_enumeration": "all same-family lexical a<b unordered catalog pairs; no cross-family pairs",
        "pair_count": len(pairs), "difference": "z_ca-z_cb using full-training frozen B; shared reference cancels",
        "coordinate_source": "hash-verified frozen training_coordinates, in exact bound training_ids order",
        "training_q": q, "difference_zero_threshold": PROTOTYPE_EPS * q,
        "pair_statistic": "(||sum unit directions||^2 - n)/(n*(n-1)); undefined for n<2",
        "aggregation": "equal mean across defined prespecified catalog pairs; also report by family",
        "jackknife_pair_set": "fixed to pairs with at least three valid directions in the full training bank",
        "no_null_or_pvalue": True, "disjoint_halves_enabled": disjoint_halves, "seed": seed,
    }
    manifest_path = root / "analysis_manifest.json"
    if manifest_path.exists() and json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
        raise ValueError("direction-audit output directory belongs to a different frozen analysis")
    _write_json(manifest_path, manifest)
    pair_records: list[dict[str, Any]] = []
    content_records: list[dict[str, Any]] = []
    complete_counts = {content: 0 for content in contents}
    direction_counts = {content: 0 for content in contents}
    family_records: dict[str, list[dict[str, Any]]] = {family: [] for family in sorted(set(families.values()))}
    for first, second in pairs:
        family = families[first]
        local: list[dict[str, Any]] = []
        units: dict[str, np.ndarray] = {}
        complete_contents = []
        for content in contents:
            first_index, second_index = positions.get((content, first)), positions.get((content, second))
            complete = first_index is not None and second_index is not None
            difference = z[first_index] - z[second_index] if complete else None
            norm = float(np.linalg.norm(difference)) if complete else None
            valid = complete and norm > PROTOTYPE_EPS * q
            if complete:
                complete_contents.append(content)
                complete_counts[content] += 1
            if valid:
                units[content] = difference / norm
                direction_counts[content] += 1
            missing = [name for name, position in ((first, first_index), (second, second_index)) if position is None]
            local.append({
                "content_id": content, "attribute_a": first, "attribute_b": second, "family": family,
                "complete_feature_pair": complete, "defined_direction": bool(valid),
                "missing_feature_attributes": missing,
                "exclusion_reason": "missing_feature_cell" if missing else "near_zero_difference" if not valid else None,
                "difference_coordinates": difference.tolist() if complete else None, "difference_norm": norm,
            })
        count = len(units)
        total = np.sum(np.stack(list(units.values())), axis=0) if units else np.zeros(z.shape[1])
        statistic = direction_consistency_from_sum(total, count)
        leave_one_out = []
        for row in local:
            unit = units.get(row["content_id"])
            row["mean_signed_cosine_to_other_contents"] = (
                float(np.clip((unit @ total - 1) / (count - 1), -1.0, 1.0)) if unit is not None and count >= 2 else None)
            value = direction_consistency_from_sum(total - unit, count - 1) if unit is not None else statistic
            leave_one_out.append(value if count >= 3 else None)
        content_records.extend(local)
        pair_records.append({
            "attribute_a": first, "attribute_b": second, "family": family,
            "requested_content_count": len(contents), "complete_pair_count": len(complete_contents),
            "defined_direction_count": count, "complete_contents": complete_contents,
            "defined_contents": sorted(units), "cross_content_comparison_count": count * (count - 1) // 2,
            "mean_signed_cosine": statistic, "jackknife_eligible": count >= 3,
            "leave_one_content_out_order": contents, "leave_one_content_out_mean_signed_cosines": leave_one_out,
            "content_jackknife": descriptive_jackknife(statistic if count >= 3 else None, leave_one_out),
        })
        family_records[family].append(pair_records[-1])
    eligible = [row for row in pair_records if row["jackknife_eligible"]]
    jackknife_target = _mean([row["mean_signed_cosine"] for row in eligible])
    cluster_records = []
    for index, content in enumerate(contents):
        cluster_records.append({
            "left_out_content_id": content, "fixed_jackknife_pair_count": len(eligible),
            "leave_one_out_macro_pair_mean": _mean([row["leave_one_content_out_mean_signed_cosines"][index] for row in eligible]),
            "complete_feature_pairs_in_content": complete_counts[content],
            "defined_directions_in_content": direction_counts[content],
        })
    def summarize_pairs(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
        return {
            "catalog_pair_count": len(rows), "defined_consistency_pair_count": sum(row["mean_signed_cosine"] is not None for row in rows),
            "requested_content_pair_cells": len(rows) * len(contents),
            "complete_feature_pair_cells": sum(row["complete_pair_count"] for row in rows),
            "defined_direction_cells": sum(row["defined_direction_count"] for row in rows),
            "macro_pair_mean_signed_cosine": _mean([row["mean_signed_cosine"] for row in rows]),
        }
    summary = {
        "manifest": manifest, "all_within_family_pairs": summarize_pairs(pair_records),
        "by_family": {family: summarize_pairs(rows) for family, rows in family_records.items()},
        "jackknife_fixed_pair_count": len(eligible),
        "content_jackknife": descriptive_jackknife(jackknife_target, [row["leave_one_out_macro_pair_mean"] for row in cluster_records]),
        "independent_test_unchanged": "new-content Delta_align remains the primary structural test",
    }
    paths = [manifest_path, root / "per_content_differences.jsonl", root / "within_family_pairs.jsonl",
             root / "content_jackknife.jsonl", root / "summary.json"]
    _write_jsonl(paths[1], content_records)
    _write_jsonl(paths[2], pair_records)
    _write_jsonl(paths[3], cluster_records)
    if disjoint_halves:
        half_records, half_summary = _disjoint_half_audit(train, z, basis_gram, names, families, contents, seed)
        _write_jsonl(root / "half_split_prototypes.jsonl", half_records)
        _write_json(root / "half_split_summary.json", half_summary)
        summary["disjoint_half_audit"] = half_summary
        paths.extend([root / "half_split_prototypes.jsonl", root / "half_split_summary.json"])
    _write_json(root / "summary.json", summary)
    return {"summary": summary, "output_paths": [str(path) for path in paths]}
