"""Frozen inputs and stage boundaries for the ParaGeo rebuttal.

This module prepares and verifies real local inputs. It never downloads data,
fabricates missing records, or treats an absent score as a tie.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any

import yaml

from .speechparaling import (
    extract_target_text, load_prompt_jsonl, match_catalog_controls,
    select_catalog_covered_items, select_icassp_split,
)


def digest(value: Any) -> str:
    data = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def file_hash(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def atomic_json(path: str | Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", delete=False) as handle:
        tmp = Path(handle.name)
        handle.write(text)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def atomic_jsonl(path: str | Path, rows: list[dict]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent,
                                     prefix=path.name + ".", delete=False) as handle:
        tmp = Path(handle.name)
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)


def read_jsonl(path: str | Path, *, missing_ok: bool = False) -> list[dict]:
    path = Path(path)
    if missing_ok and not path.exists():
        return []
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def normalize_text(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.lower()))


def resolve_path(project: Path, value: str) -> Path:
    expanded = os.path.expandvars(os.path.expanduser(str(value)))
    if "$" in expanded:
        raise ValueError(f"unresolved environment reference in path: {value}")
    path = Path(expanded)
    return (project / path).resolve() if not path.is_absolute() else path.resolve()


def source_identity(project: Path) -> dict[str, str]:
    result = {}
    for folder in ("src", "scripts", "configs"):
        for path in sorted((project / folder).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".yaml", ".json"}:
                result[str(path.relative_to(project))] = file_hash(path)
    return result


def _native_audio_map(benchmark: Path, hf_data: Path, items: list) -> dict[str, Path]:
    """Require explicit index or exact instruction identity; never zip filenames."""
    native = benchmark / "audio_dataset_en/para_con/con_short_sin"
    found: dict[int, Path] = {}
    for path in native.glob("*.wav"):
        match = re.search(r"_(\d+)$", path.stem)
        if match:
            index = int(match.group(1))
            if index in found:
                raise ValueError(f"duplicate native audio index {index}")
            found[index] = path.resolve()
    if len(found) == len(items) and set(found) == set(range(1, len(items) + 1)):
        return {item.item_id: found[int(item.item_id.rsplit(":", 1)[1]) + 1]
                for item in items}
    metadata = hf_data / "test/en/metadata.jsonl"
    if not metadata.exists():
        raise FileNotFoundError(
            f"Complete indexed native WAVs or official HF metadata are required: {metadata}")
    by_prompt: dict[str, list[Path]] = defaultdict(list)
    for row in read_jsonl(metadata):
        filename = row.get("file_name")
        prompt = row.get("content")
        if filename and isinstance(prompt, str):
            path = (metadata.parent / str(filename)).resolve()
            if path.is_file():
                by_prompt[" ".join(prompt.split())].append(path)
    result = {}
    for item in items:
        matches = by_prompt.get(" ".join(item.prompt.split()), [])
        if len(matches) != 1:
            raise ValueError(f"expected one real official WAV for {item.item_id}; found {len(matches)}")
        result[item.item_id] = matches[0]
    return result


def _stratified_order(items: list, catalog: dict, seed: int) -> list:
    groups: dict[str, list] = defaultdict(list)
    for item in items:
        attributes = match_catalog_controls(item.prompt, catalog)
        family = str(catalog[attributes[0]]["dimension"]) if attributes else "unmatched"
        groups[family].append(item)
    for family, values in groups.items():
        values.sort(key=lambda item: digest([seed, family, item.item_id]))
    ordered = []
    while any(groups.values()):
        for family in sorted(groups):
            if groups[family]:
                ordered.append(groups[family].pop(0))
    return ordered


def _choose_new_texts(project: Path, config: dict, benchmark: Path,
                      excluded: set[str]) -> list[dict]:
    requested = int(config["experiment"]["new_content_count"])
    if requested not in (4, 8):
        raise ValueError("new_content_count must be prospectively fixed to 4 or 8")
    supplied = config["paths"].get("new_texts")
    if supplied:
        rows = read_jsonl(resolve_path(project, supplied))
        candidates = [{"text": str(row.get("text", row.get("target_text", ""))),
                       "source_id": str(row.get("source_id", ""))} for row in rows]
    else:
        path = benchmark / "jsonl_prompt_en/para_con/long_sin.jsonl"
        if not path.exists():
            raise FileNotFoundError(
                "Provide paths.new_texts with frozen source IDs or the official long_sin.jsonl.")
        candidates = []
        for item in load_prompt_jsonl(path, task="static"):
            try:
                text = extract_target_text(item.prompt)
            except ValueError:
                continue
            candidates.append({"text": text, "source_id": "long_sin:" + item.item_id})
    unique = {}
    for row in candidates:
        key = normalize_text(row["text"])
        if key and key not in excluded and 5 <= len(key.split()) <= 80:
            if not row["source_id"]:
                raise ValueError("new-text entries require source_id")
            unique.setdefault(key, row)
    seed = int(config["experiment"]["selection_seed"])
    chosen = sorted(unique.values(), key=lambda row: digest([seed, row["source_id"], row["text"]]))
    if len(chosen) < requested:
        raise ValueError(f"only {len(chosen)} eligible independent texts; need {requested}")
    return chosen[:requested]


def prepare(project: str | Path, config_path: str | Path, *, assets: dict | None = None) -> Path:
    """Freeze manifests/configs. Re-running verifies, rather than overwrites, F0."""
    project = Path(project).resolve()
    config_path = resolve_path(project, str(config_path))
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    # Environment changes must not silently redirect an already frozen run.
    config["paths"] = {key: str(resolve_path(project, value)) if value else value
                       for key, value in config["paths"].items()}
    run = resolve_path(project, config["paths"]["run_dir"])
    source = source_identity(project)
    request_identity = digest({"config": config, "source": source})
    f0_path = run / "F0.json"
    if f0_path.exists():
        old = json.loads(f0_path.read_text())
        if old["request_identity"] != request_identity:
            raise ValueError("F0 differs: use a new run directory for changed source/config")
        for relative, expected in old["files"].items():
            if file_hash(run / relative) != expected:
                raise ValueError(f"frozen input changed: {relative}")
        return run
    benchmark = resolve_path(project, config["paths"]["benchmark_root"])
    hf_data = resolve_path(project, config["paths"]["benchmark_data"])
    catalog_path = project / "results/parageo_attribute_catalog.json"
    catalog80 = json.loads(catalog_path.read_text(encoding="utf-8"))
    catalog65 = {k: v for k, v in catalog80.items()
                 if v["dimension"] not in {"Pause", "Stress"}}
    if len(catalog80) != 80 or len(catalog65) != 65:
        raise ValueError("fixed catalog must contain exactly 80 / 65 requested labels")
    original = yaml.safe_load((project / "configs/parageo_speechparaling_pilot.yaml").read_text())
    generation = yaml.safe_load((project / "configs/icassp2027_parageo.yaml").read_text())
    prompts = benchmark / "jsonl_prompt_en/para_con/short_sin.jsonl"
    items = load_prompt_jsonl(prompts, task="static")
    audio_map = _native_audio_map(benchmark, hf_data, items)
    eligible = select_catalog_covered_items(items, catalog80, task="static")
    dev = select_icassp_split(eligible, split="dev", modulus=5, remainder=0)
    heldout = select_icassp_split(eligible, split="heldout", modulus=5, remainder=0)
    ordered = _stratified_order(heldout, catalog80, int(config["experiment"]["selection_seed"]))
    limit = int(config["experiment"]["core_static_items"])
    if len(ordered) < limit or len(dev) == 0:
        raise ValueError("native split has insufficient core/development items")
    dev = dev[: int(config["experiment"]["max_development_items"])]
    extension = ordered[: int(config["experiment"]["max_static_items"])]
    excluded = {normalize_text(text) for text in original["parageo"]["calibration_sentences"]}
    for relative in ("para_con/short_sin.jsonl", "para_con/short_multi.jsonl", "dyn_var/dyn_var.jsonl"):
        path = benchmark / "jsonl_prompt_en" / relative
        if path.exists():
            for item in load_prompt_jsonl(path, task="static"):
                try:
                    excluded.add(normalize_text(extract_target_text(item.prompt)))
                except ValueError:
                    continue
    new_texts = _choose_new_texts(project, config, benchmark, excluded)
    run.mkdir(parents=True, exist_ok=True)
    frozen_files: list[Path] = []

    def save(relative: str, value: Any, *, lines: bool = False) -> Path:
        path = run / relative
        if path.exists():
            previous = read_jsonl(path) if lines else json.loads(path.read_text(encoding="utf-8"))
            if previous != value:
                raise ValueError(f"partial preparation differs: {path}; use a new run directory")
        else:
            (atomic_jsonl if lines else atomic_json)(path, value)
        frozen_files.append(path)
        return path

    def manifest(values: list) -> list[dict]:
        rows = []
        for item in values:
            native_index = int(item.item_id.rsplit(":", 1)[1]) + 1
            source_audio = audio_map[item.item_id]
            dest = run / "inputs/native_static" / f"speechparaling_static_{native_index:04d}.wav"
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists():
                dest.symlink_to(source_audio)
            elif dest.resolve() != source_audio.resolve():
                raise ValueError(f"audio mapping changed: {dest}")
            target = extract_target_text(item.prompt)
            rows.append({"item_id": item.item_id, "prompt": item.prompt,
                         "dimensions": list(item.dimensions), "audio_path": str(dest),
                         "source_audio": str(source_audio), "source_audio_sha256": file_hash(source_audio),
                         "native_index": native_index, "target_text": target,
                         "cluster_id": digest(normalize_text(target)),
                         "selected_attributes": match_catalog_controls(item.prompt, catalog80)[:1]})
        return rows

    save("inputs/catalog80.json", catalog80)
    save("inputs/catalog65.json", catalog65)
    if assets is not None:
        save("inputs/assets.json", assets)
    save("inputs/new_texts.jsonl", new_texts, lines=True)
    save("inputs/dev.jsonl", manifest(dev), lines=True)
    save("inputs/static48.jsonl", manifest(ordered[:limit]), lines=True)
    save("inputs/static_extended.jsonl", manifest(extension), lines=True)
    save("inputs/static_extension.jsonl", manifest(extension[limit:]), lines=True)
    save("inputs/blind_attributes.json", [
        {"name": key, "definition": value["control"]}
        for key, value in sorted(catalog80.items())
        if value["dimension"] in {"Attitude", "Cognitive State"}
    ])
    for target in (original, generation):
        target["model"].update(config["model"])
        target["model"]["name"] = str(resolve_path(project, config["paths"]["glm_model"]))
        target["official_glm"] = {
            "repo_root": str(resolve_path(project, config["paths"]["glm_repo"])),
            "speech_tokenizer_path": str(resolve_path(project, config["paths"]["speech_tokenizer"])),
            "decoder_path": str(resolve_path(project, config["paths"]["decoder"])),
        }
        target["parageo"].update({"basis_rank": 16, "main_rank": 16, "max_basis_rank": 32})
    generation["benchmark"]["root"] = str(benchmark)
    generation["parageo"].update({"catalog": str(run / "inputs/catalog80.json"),
                                  "basis": str(run / "frozen/basis80.npz")})
    generation["experiment"]["version"] = "parageo-rebuttal-20261202"
    if original["model"] != generation["model"]:
        raise ValueError("calibration and generation model identities must be identical")
    save("inputs/model_identity.json", generation["model"])
    # Sixteen prospective cells cover all eight contents and all 12 families.
    # They remain part of the original 640, with the same per-cell seed.
    families = sorted({value["dimension"] for value in catalog80.values()})
    representative = {family: sorted(key for key, value in catalog80.items()
                                     if value["dimension"] == family)[0] for family in families}
    pilot = [{"content_index": i % 8, "attribute": representative[family]}
             for i, family in enumerate(families)]
    for i, family in enumerate(families[:4], start=len(families)):
        pilot.append({"content_index": i % 8, "attribute": representative[family]})
    original["parageo"]["priority_cells"] = pilot
    save("configs/calibration80.json", original)
    new_config = json.loads(json.dumps(original))
    new_config["parageo"]["calibration_sentences"] = [row["text"] for row in new_texts]
    new_config["parageo"].pop("priority_cells", None)
    save("configs/heldout65.json", new_config)
    # Use the collector's own request constructor, so bank IDs/seeds cannot drift
    # between frozen planning and execution. Importing it does not load a model.
    spec = importlib.util.spec_from_file_location("parageo_collect_plan", project / "scripts/collect_parageo_calibration.py")
    collector = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(collector)
    save("inputs/calibration80_requests.jsonl", collector.calibration_requests(
        original, catalog80, bank_id="calibration80"), lines=True)
    save("inputs/heldout65_requests.jsonl", collector.calibration_requests(
        new_config, catalog65, bank_id="heldout65"), lines=True)
    save("configs/generation.json", generation)
    save("configs/run.json", config)
    inputs = {"catalog_sha256": file_hash(catalog_path), "prompt_sha256": file_hash(prompts),
              "source_sha256": source, "request_identity": request_identity,
              "versions": config["versions"], "role": "local_prepared_not_scientifically_verified",
              "resolved_paths": config["paths"],
              "asset_inventory_hash": digest(assets) if assets is not None else None,
              "new_texts": new_texts, "dev_items": len(dev), "static_core_items": limit,
              "static_extended_items": len(extension), "planned_calibration_requests": 640,
              "planned_external_requests": 65 * len(new_texts)}
    f0 = {**inputs, "protocol_hash": digest(inputs),
          "files": {str(path.relative_to(run)): file_hash(path) for path in frozen_files}}
    atomic_json(f0_path, f0)
    return run


def valid_generation(row: dict) -> bool:
    path = row.get("output_audio", row.get("wav_path", ""))
    return row.get("status", "complete") == "complete" and bool(path) and Path(path).is_file()


def select_development_alpha(run: str | Path) -> dict:
    run = Path(run)
    if not (run / "development/mean_0.5/manifest.jsonl").is_file():
        raise ValueError("development alpha=0.5 arm is missing; F2 cannot be frozen")
    expected = {row["item_id"] for row in read_jsonl(run / "inputs/dev.jsonl")}
    baseline = {row["item_id"]: row for row in read_jsonl(run / "development/prompt_only/manifest.jsonl")}
    if set(baseline) != expected:
        raise ValueError("development baseline does not cover frozen IDs")
    base_valid = {key for key, row in baseline.items() if valid_generation(row)}
    decisions = []
    chosen = None
    needs_fallback = False
    for alpha, dirname in ((0.5, "mean_0.5"), (0.25, "mean_0.25")):
        path = run / "development" / dirname / "manifest.jsonl"
        if not path.exists():
            needs_fallback = alpha == 0.25 and chosen is None
            break
        rows = {row["item_id"]: row for row in read_jsonl(path)}
        if set(rows) != expected:
            raise ValueError(f"development candidate incomplete: {dirname}")
        candidate_valid = {key for key, row in rows.items() if valid_generation(row)}
        common = sorted(base_valid & candidate_valid)
        delta = (sum(float(rows[key]["text_channel_wer"]) -
                     float(baseline[key]["text_channel_wer"]) for key in common) / len(common)
                 if common else None)
        passed = delta is not None and delta <= 0.02 and len(candidate_valid) >= len(base_valid)
        decisions.append({"alpha": alpha, "mean_paired_emitted_wer_delta": delta,
                          "common_valid": len(common), "baseline_valid": len(base_valid),
                          "candidate_valid": len(candidate_valid), "planned": len(expected),
                          "passed": passed})
        if passed:
            chosen = alpha
            break
    result = {"decisions": decisions, "needs_fallback": needs_fallback,
              "alpha": chosen if chosen is not None else (None if needs_fallback else 0.5),
              "diagnostic_only": chosen is None and not needs_fallback,
              "selection_uses": "paired_emitted_text_wer_and_validity_only",
              "input_hashes": {str(path.relative_to(run)): file_hash(path)
                               for path in sorted((run / "development").glob("*/manifest.jsonl"))}}
    path = run / ("development/selection_pending.json" if needs_fallback else "F2.json")
    if path.name == "F2.json" and path.exists() and json.loads(path.read_text()) != result:
        raise ValueError("F2 is already frozen from different development evidence")
    atomic_json(path, result)
    return result


def make_pairs(run: str | Path, scope: str, *, shard_size: int = 8) -> list[Path]:
    """Publish immutable fixed-ID shards as soon as their two arms are terminal."""
    run = Path(run)
    if scope not in {"static48", "static_extension"} or shard_size <= 0:
        raise ValueError("invalid pair scope/shard size")
    inputs_path = run / "inputs" / f"{scope}.jsonl"
    inputs = read_jsonl(inputs_path)
    comparisons = [("mean", "prompt_only"), ("mean", "random"),
                   ("mean", "full_space"), ("svd", "mean")]
    outputs = []
    for candidate, baseline in comparisons:
        c = {row["item_id"]: row for row in read_jsonl(run / scope / candidate / "manifest.jsonl", missing_ok=True)}
        b = {row["item_id"]: row for row in read_jsonl(run / scope / baseline / "manifest.jsonl", missing_ok=True)}
        for offset in range(0, len(inputs), shard_size):
            group = inputs[offset:offset + shard_size]
            if any(item["item_id"] not in c or item["item_id"] not in b for item in group):
                continue
            pairs = []
            for item in group:
                key = item["item_id"]
                pairs.append({"item_id": key, "cluster_id": item["cluster_id"], "task": "static",
                              "prompt": item["prompt"], "dimensions": item["dimensions"],
                              "native_index": item["native_index"], "candidate_name": candidate,
                              "baseline_name": baseline, "candidate_wav": c[key].get("output_audio"),
                              "baseline_wav": b[key].get("output_audio"),
                              "candidate_audio_sha256": c[key].get("output_audio_sha256"),
                              "baseline_audio_sha256": b[key].get("output_audio_sha256"),
                              "candidate_generation_status": c[key].get("status", "complete"),
                              "baseline_generation_status": b[key].get("status", "complete")})
            path = run / "pairs" / scope / f"{candidate}_vs_{baseline}" / f"shard-{offset // shard_size:04d}.jsonl"
            if path.exists():
                if read_jsonl(path) != pairs:
                    raise ValueError(f"published pair shard changed: {path}")
            else:
                atomic_jsonl(path, pairs)
            outputs.append(path)
    return outputs


def export_audio_manifest(run: str | Path, output: str | Path) -> list[dict]:
    run = Path(run)
    rows, seen = [], set()
    for scope in ("calibration80", "heldout65"):
        path = run / "decoded" / scope / "records.jsonl"
        for row in read_jsonl(path, missing_ok=True):
            wav = row.get("wav_path", row.get("output_audio", row.get("output_path")))
            identity = scope + ":" + str(row.get("item_id", row.get("branch_id")))
            if identity not in seen:
                seen.add(identity)
                rows.append({**row, "item_id": identity, "wav_path": wav,
                             "generation_status": row.get("status", "complete")})
    for scope in ("development", "static48", "static_extension", "neutral_control"):
        for path in sorted((run / scope).glob("*/manifest.jsonl")):
            for row in read_jsonl(path):
                wav = row.get("output_audio")
                identity = scope + ":" + path.parent.name + ":" + row["item_id"]
                if identity not in seen:
                    seen.add(identity)
                    rows.append({**row, "item_id": identity, "wav_path": wav,
                                 "generation_status": row.get("status", "complete")})
    atomic_jsonl(output, rows)
    return rows
