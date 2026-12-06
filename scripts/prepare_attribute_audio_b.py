"""Freeze one finite four-attribute B panel from newly acquired ordinary WAVs.

All source acquisitions are retained. V2 records actual-reference historical
overlap as a disclosure, without a source quality screen or outcome selection.
Directions, strengths, paired seeds and scientific metrics stay unchanged.
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import re
import sys
import time
import unicodedata

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from speech_negotiation_kv.audio_conditioned_b import audio_repeat_prompt, assert_audio_input
from speech_negotiation_kv.rebuttal_identity import (
    atomic_write_json, canonical_hash, file_sha256, output_lock, stable_seed,
)
from attribute_audio_b_runtime import (
    ALIGNMENT_COSINES, ARMS, ATTRIBUTES, FEATURE_SHAPE, LAYERS, METRICS, PHASE,
    PREPARATION_SCHEMA, SCHEMA, SCOPE, SOURCE_PANEL, SOURCE_POLICY_V2,
    SOURCE_PROTOCOL_REVISION_V2, bind_assets, bind_file,
    bind_review_assets, direction_spec, historical_development, paired_seeds,
    read_json, source_novelty_metadata, validate_direction_bank, validate_panel,
    validate_runtime, validate_source_history,
)


def normalized_text(value):
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", value).casefold(), flags=re.UNICODE))


def load_panel(path=SOURCE_PANEL):
    document = read_json(path)
    rows = document["sentences"] if isinstance(document, dict) else document
    if (not isinstance(rows, list) or len(rows) != 20
            or len({r["content_id"] for r in rows}) != 20
            or len({normalized_text(r["target_text"]) for r in rows}) != 20):
        raise ValueError("The fixed source panel must contain twenty unique sentences")
    if any(not isinstance(r["target_text"], str) or not 8 <= len(normalized_text(r["target_text"]).split()) <= 12 for r in rows):
        raise ValueError("Fixed source references must contain eight to twelve normalized words")
    return [{"content_id": r["content_id"], "target_text": r["target_text"]} for r in rows]


def history_audit(history_roots, candidates, *, allow_overlaps=False, exclude_roots=()):
    """Audit old text; explicit V2 may disclose overlap without selecting sources."""
    if type(allow_overlaps) is not bool:
        raise ValueError("The overlap policy must be an explicit boolean")
    roots = [Path(p).resolve() for p in history_roots]
    # Store exclusions in the same canonical string order used by the runtime
    # validator. Path objects compare by path components, which can order a
    # parent before a similarly prefixed sibling differently from strings.
    exclusion_roots = {Path(p).resolve() for p in exclude_roots}
    excluded = sorted(str(path) for path in exclusion_roots)
    if not roots or any(not p.exists() for p in roots):
        raise ValueError("Supply the existing A and all historical B run/evidence roots")
    seen, files, errors = {}, {}, []
    def add(value, path):
        if isinstance(value, str) and value.strip():
            seen.setdefault(normalized_text(value), set()).add(str(path))
        elif isinstance(value, dict):
            for child in value.values():
                add(child, path)
        elif isinstance(value, list):
            for child in value:
                if isinstance(child, (str, dict, list)):
                    add(child, path)
    paths, excluded_manifest_paths = set(), set()
    for root in roots:
        candidates_at_root = [root] if root.is_file() else root.rglob("*")
        for path in candidates_at_root:
            if path.is_file() and path.suffix.lower() in (".json", ".jsonl", ".csv", ".tsv", ".txt"):
                resolved = path.resolve()
                if any(resolved == item or item in resolved.parents for item in exclusion_roots):
                    excluded_manifest_paths.add(str(resolved))
                else:
                    paths.add(resolved)
    # This fixed historical A panel is an explicit input even when the new
    # checkout is excluded from the recursive historical-run scan.
    published = (PROJECT / "rounds/20261203_ab/sentences.txt").resolve()
    if published.is_file():
        paths.add(published)
    for path in sorted(paths):
        try:
            if path.suffix == ".json":
                add(read_json(path), path)
            elif path.suffix == ".jsonl":
                from prepare_b_confirmation import decode_record_stream
                with path.open(encoding="utf-8") as stream:
                    for line in stream:
                        if line.strip():
                            for document in decode_record_stream(line):
                                add(document, path)
            elif path.suffix in (".csv", ".tsv"):
                with path.open(encoding="utf-8", newline="") as stream:
                    for row in csv.reader(stream, delimiter="\t" if path.suffix == ".tsv" else ","):
                        add(row, path)
            else:
                for line in path.read_text(encoding="utf-8").splitlines():
                    add(line, path)
            files[str(path)] = file_sha256(path)
        except (OSError, ValueError) as exc:
            errors.append({"path": str(path), "error": str(exc)})
    overlaps = [{"content_id": r["content_id"], "target_text": r["target_text"],
                 "historical_sources": sorted(seen[normalized_text(r["target_text"])])}
                for r in candidates if normalized_text(r["target_text"]) in seen]
    audit = {"roots": [str(p) for p in roots], "files_sha256": files,
             "documents": len(files), "unique_texts": len(seen), "overlaps": overlaps,
             "parse_errors": errors, "normalizer": "NFKC_casefold_unicode_word_tokens",
             "allow_overlaps": allow_overlaps,
             "overlap_policy": "retain_and_disclose" if allow_overlaps else "reject_overlap",
             "excluded_roots": [str(p) for p in excluded],
             "excluded_manifest_count": len(excluded_manifest_paths),
             "explicit_historical_files": [str(published)] if published.is_file() else [],
             "scope": "all string values and text rows in supplied historical manifests; no outcome filter"}
    if not files or not seen or errors or (overlaps and not allow_overlaps):
        error = ValueError("Freshness audit failed; preserve report and reconcile history before generation")
        error.audit = audit
        raise error
    return audit


def is_source_collection(manifest):
    """Recognize either collection marker so a mismatched pair cannot bypass validation."""
    return ("collection_schema" in manifest
            or read_json(manifest["acquisition_runtime_path"]).get("schema")
            == "attribute_audio_source_collection_runtime_v2")


def source_history_exclusions(manifest, output):
    roots = [PROJECT, Path(output), Path(manifest["acquisition_runtime_path"]).resolve().parent]
    if is_source_collection(manifest):
        from recover_attribute_audio_sources import collection_acquisition_roots
        roots.extend(collection_acquisition_roots(manifest))
    return roots


def validate_sources(path, panel):
    manifest = read_json(path)
    if (manifest.get("schema") != "attribute_audio_b_sources_v1"
            or manifest.get("encoding") != "official_speech_tokenizer_of_source_wav"):
        raise ValueError("Source tokens must be official re-encoding of actual ordinary WAVs")
    for key in ("acquisition_runtime", "tokenization_receipt"):
        if file_sha256(manifest[key + "_path"]) != manifest[key + "_sha256"]:
            raise ValueError("Source acquisition/tokenization provenance changed")
    if is_source_collection(manifest):
        from recover_attribute_audio_sources import validate_collection
        validate_collection(manifest)
    tokenization = read_json(manifest["tokenization_receipt_path"])
    if (tokenization.get("schema") != "attribute_audio_source_tokenization_v1"
            or tokenization.get("encoding") != manifest["encoding"]
            or tokenization.get("acquisition_runtime_path") != manifest["acquisition_runtime_path"]
            or tokenization.get("acquisition_runtime_sha256") != manifest["acquisition_runtime_sha256"]):
        raise ValueError("Source tokenizer receipt has a different identity or encoding")
    encoded = {r["content_id"]: r for r in tokenization["sources"]}
    if len(encoded) != 20 or len(tokenization["sources"]) != 20:
        raise ValueError("Missing/duplicate source tokenization receipts")
    sources = manifest["sources"]
    if len(sources) != 20 or len({r["content_id"] for r in sources}) != 20:
        raise ValueError("All twenty source slots must be available; recover missing inputs in a new source version")
    expected = {r["content_id"]: r["target_text"] for r in panel}
    if {r["content_id"] for r in sources} != set(expected):
        raise ValueError("Source identities differ from the frozen source panel")
    for source in sources:
        if source["target_text"] != expected[source["content_id"]]:
            raise ValueError("Source reference differs from the frozen sentence")
        if not source.get("source_item_id") or not source.get("source_record_hash"):
            raise ValueError("Source generation record provenance is missing")
        if (not isinstance(source.get("reference_text"), str) or not source["reference_text"].strip()
                or source.get("reference_source") != "frozen_source_waveform_asr"):
            raise ValueError("Freeze the actual source WAV transcript for evaluation, not intended TTS words")
        if file_sha256(source["source_asr_record_path"]) != source["source_asr_record_sha256"]:
            raise ValueError("Actual source ASR reference provenance changed")
        asr_record = read_json(source["source_asr_record_path"])
        if (asr_record.get("status") != "complete" or asr_record.get("measurement_stage") != "asr"
                or asr_record.get("item_id") != source["source_item_id"]
                or asr_record.get("record_hash") != source["source_record_hash"]
                or asr_record.get("audio_sha256") != source["source_audio_sha256"]
                or (asr_record.get("asr", {}).get("transcript_raw") or "").strip() != source["reference_text"].strip()):
            raise ValueError("Frozen reference is not the matching actual source ASR record")
        codes = source["audio_token_ids"]
        if (not isinstance(codes, list) or not codes
                or any(type(code) is not int or not 0 <= code < 16384 for code in codes)):
            raise ValueError("Missing or invalid actual-WAV audio code tokens")
        if file_sha256(source["source_wav_path"]) != source["source_audio_sha256"]:
            raise ValueError("Source WAV hash changed")
        receipt = encoded[source["content_id"]]
        if (receipt["source_audio_sha256"] != source["source_audio_sha256"]
                or receipt["audio_token_ids_sha256"] != canonical_hash(codes)):
            raise ValueError("Manifest audio tokens do not match the source WAV tokenization receipt")
    return sources, manifest


def build_items(sources, tokenizer):
    items = []
    for source in sources:
        prompt = audio_repeat_prompt(source["audio_token_ids"])
        ids = tokenizer([prompt], return_tensors=None)["input_ids"][0]
        assert_audio_input(prompt, ids, source["audio_token_ids"])
        for repeat in (1, 2):
            seed, decode_seed = paired_seeds(source["content_id"], repeat)
            pair = f"attribute-b:{source['content_id']}::r{repeat}"
            # Rotate arm order deterministically to distribute slow runtime drift.
            offset = stable_seed(PHASE, "arm_order", source["content_id"], repeat) % len(ARMS)
            for arm in ARMS[offset:] + ARMS[:offset]:
                slug, key, scale = direction_spec(arm)
                items.append({"item_id": pair + "::" + arm, "pair_id": pair,
                    "content_id": source["content_id"], "repeat": repeat, "arm": arm,
                    "attribute_slug": slug, "attribute": None if slug is None else ATTRIBUTES[slug],
                    "direction_key": key, "intervention_scale": scale,
                    "seed": seed, "decode_seed": decode_seed, "prompt": prompt,
                    "prompt_token_ids": ids, "input_audio_token_ids": source["audio_token_ids"],
                    "target_text": source["reference_text"], "intended_source_text": source["target_text"],
                    "source_reference_origin": "frozen_source_waveform_asr",
                    "source_asr_record_path": source["source_asr_record_path"],
                    "source_asr_record_sha256": source["source_asr_record_sha256"],
                    "source_wav_path": source["source_wav_path"],
                    "source_audio_sha256": source["source_audio_sha256"],
                    "source_item_id": source["source_item_id"], "source_record_hash": source["source_record_hash"],
                    "control": "uniform source-audio repetition; target attribute absent from prompt"})
    return items


def build_directions(source):
    import numpy as np
    from speech_negotiation_kv.ab_protocol import matched_random
    names = [str(name) for name in source["names"]]
    directions, random_seeds = {}, {}
    for slug, label in ATTRIBUTES.items():
        pg = np.asarray(source["mean"][names.index(label)]).copy()
        seed = stable_seed(PHASE, "fixed_random", slug)
        directions["PG__" + slug] = pg
        directions["Random__" + slug] = matched_random(pg, FEATURE_SHAPE, seed)
        random_seeds[slug] = seed
    metadata = {"layers": LAYERS, "feature_shape": FEATURE_SHAPE, "source_mean_key": "mean",
                "training_content_ids": [str(x) for x in source["training_content_ids"]],
                "random_seeds": random_seeds, "direction_definition": "each frozen lifted PG target-minus-ordinary training mean"}
    validate_direction_bank(directions, source, metadata)
    return directions, metadata


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development", type=Path, required=True)
    parser.add_argument("--source-manifest", type=Path, required=True)
    parser.add_argument("--a-artifact", type=Path, required=True)
    parser.add_argument("--a-metadata", type=Path, required=True)
    parser.add_argument("--history-root", type=Path, action="append", required=True)
    parser.add_argument("--output", type=Path, default=PROJECT / "runs/attribute_audio_b_20261205")
    args = parser.parse_args(argv)
    root, parent = args.output.resolve(), args.development.resolve()
    if root == parent or parent in root.parents:
        raise ValueError("Use a separate child run; preserve historical artifacts")
    root.mkdir(parents=True, exist_ok=True)
    with output_lock(root / "prepare.lock"):
        if any((root / name).exists() for name in ("preparation.json", "runtime_lock.json", "directions.npz")):
            raise FileExistsError("Preparation is immutable; reconcile before any rerun")
        panel = load_panel()
        sources, manifest = validate_sources(args.source_manifest, panel)
        exclusions = source_history_exclusions(manifest, root)
        try:
            audit = history_audit(args.history_root, panel, exclude_roots=exclusions)
        except ValueError as exc:
            if hasattr(exc, "audit"):
                atomic_write_json(root / "history_audit.json", exc.audit)
            raise
        atomic_write_json(root / "history_audit.json", audit)
        actual_references = [{"content_id": r["content_id"], "target_text": r["reference_text"]} for r in sources]
        if len({normalized_text(r["target_text"]) for r in actual_references}) != 20:
            raise ValueError("Actual source references are not twenty distinct contents; preserve this attempt and recover inputs before B")
        try:
            actual_audit = history_audit(args.history_root, actual_references,
                                         allow_overlaps=True, exclude_roots=exclusions)
        except ValueError as exc:
            if hasattr(exc, "audit"):
                atomic_write_json(root / "source_reference_history_audit.json", exc.audit)
            raise
        atomic_write_json(root / "source_reference_history_audit.json", actual_audit)
        prior, plock, native, historical, files = historical_development(parent)
        if time.time() >= prior["deadline"]:
            raise RuntimeError("Inherited effective deadline reached; reserve was already deducted")
        if read_json(manifest["acquisition_runtime_path"])["deadline"] != prior["deadline"]:
            raise ValueError("Source acquisition must inherit the same effective deadline")
        if (Path(read_json(manifest["tokenization_receipt_path"])["speech_tokenizer_path"]).resolve()
                != Path(prior["config"]["official_glm"]["speech_tokenizer_path"]).resolve()):
            raise ValueError("Source WAV encoder differs from the frozen official tokenizer")
        import numpy as np
        a_path, a_meta = args.a_artifact.resolve(), args.a_metadata.resolve()
        receipt = read_json(a_meta)
        if (receipt.get("schema") != "ab_train_only_contrasts_v1"
                or file_sha256(a_path) != receipt["artifact_sha256"]
                or receipt["fits"]["parageo_r16"]["actual_rank"] != 16):
            raise ValueError("Use the immutable original train-only rank-16 A fit")
        with np.load(a_path, allow_pickle=False) as source:
            directions, axes = build_directions(source)
        if set(axes["training_content_ids"]) & {r["content_id"] for r in panel}:
            raise ValueError("Source panel identifiers overlap A training contents")
        config = copy.deepcopy(prior["config"])
        config["model"].update(temperature=0.2, top_p=0.8, max_new_tokens=768)
        from transformers import AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(config["model"]["name"], trust_remote_code=True, local_files_only=True)
        prep = dict(schema=PREPARATION_SCHEMA, phase=PHASE, template="repeat_v1", intervention_scope=SCOPE,
            protocol_revision=SOURCE_PROTOCOL_REVISION_V2,
            source_policy=copy.deepcopy(SOURCE_POLICY_V2),
            source_novelty=source_novelty_metadata(sources, actual_audit),
            alpha=0.5, source_count=20, repeats=2, planned_outputs=360, attributes=ATTRIBUTES,
            metrics=copy.deepcopy(METRICS), config=config, axes_metadata=axes, items=build_items(sources, tokenizer),
            source_manifest_path=str(args.source_manifest.resolve()), source_manifest_sha256=file_sha256(args.source_manifest),
            a_artifact_path=str(a_path), a_metadata_path=str(a_meta), a_artifact_sha256=file_sha256(a_path),
            deadline=prior["deadline"], reserve_seconds_already_deducted=21600,
            selection={"rule": "four largest published A train-to-test PG projected cosines",
                "attribute_selection_exposure": "A outcomes already seen; explicitly requested by user",
                "scores": ALIGNMENT_COSINES, "generation_outcome_selection": False,
                "a_evidence_source": "rounds/20261203_ab_evidence/results/supplemental_A_alignment.json",
                "a_evidence_git_commit": "be83f19c7ce467e77a93e114bd4575ba5524c655",
                "scope": "fixed twenty audio inputs; actual-content novelty disclosed separately; selected attributes only"},
            created_epoch=time.time())
        validate_source_history(prep, sources, audit, actual_audit, exclude_roots=exclusions)
        validate_panel(prep, plock)
        bind_assets(prior, plock, historical, files)
        evaluation = copy.deepcopy(plock["evaluation"])
        if "local_review_model_path" not in evaluation:
            evaluation["local_review_model_path"] = native["evaluation"]["local_review_model_path"]
        newly_bound_judge = bind_review_assets(evaluation, historical, files)
        for path in (SOURCE_PANEL, args.source_manifest, a_path, a_meta,
                     manifest["acquisition_runtime_path"], manifest["tokenization_receipt_path"]):
            bind_file(files, path)
        if is_source_collection(manifest):
            from recover_attribute_audio_sources import collection_bound_files
            for path, sha in collection_bound_files(manifest).items():
                bind_file(files, path, sha)
        for source in sources:
            bind_file(files, source["source_wav_path"], source["source_audio_sha256"])
            bind_file(files, source["source_asr_record_path"], source["source_asr_record_sha256"])
        np.savez_compressed(root / "directions.npz", **directions)
        atomic_write_json(root / "preparation.json", prep)
        for name in ("preparation.json", "directions.npz", "history_audit.json", "source_reference_history_audit.json"):
            bind_file(files, root / name)
        for directory in (PROJECT / "src", PROJECT / "scripts"):
            for path in sorted(directory.rglob("*.py")):
                bind_file(files, path)
        for path in sorted((PROJECT / "tests").glob("test_attribute_audio_b*.py")):
            bind_file(files, path)
        for path in sorted((PROJECT / "rounds/20261205_attribute_audio_b").glob("*.md")):
            bind_file(files, path)
        lock = dict(schema=SCHEMA, intervention_scope=SCOPE, development_root=str(parent),
            development_runtime_sha256=file_sha256(parent / "runtime_lock.json"),
            arithmetic=plock["arithmetic"], evaluation=evaluation,
            inherited_admission=copy.deepcopy(native["admission"]),
            environments=copy.deepcopy(native["environments"]), owner=copy.deepcopy(native["owner"]),
            deadline=prep["deadline"], files=files, created_epoch=time.time(),
            freshly_frozen_existing_judge_assets=newly_bound_judge,
            historical_source_policy="old source remains provenance; new child source frozen separately")
        atomic_write_json(root / "runtime_lock.json", lock)
        validate_runtime(root)
        print("PREPARED", len(prep["items"]), "four-attribute audio-only B outputs", flush=True)


if __name__ == "__main__":
    main()
