#!/usr/bin/env python
"""Fit frozen ParaGeo artifacts and evaluate prespecified content-held-out probes.

This command does not generate speech. It consumes final request manifests and
pooled K/V caches. Completion receipts are written only after all outputs exist.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from speech_negotiation_kv.rebuttal_geometry import (
    SCHEMA_VERSION, ProbeSpec, canonical_json, file_sha256, load_feature_bank,
    read_catalog, resume_frozen_summary, run_direction_audit, run_evaluation, save_frozen_artifact, standard_specs,
)


def write_json(path: str | Path, value: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def validate_grid(bank, catalog, expected_contents: int) -> None:
    selected = bank.select(catalog)
    contents = sorted({row["content_id"] for row in selected.requests})
    if expected_contents and len(contents) != expected_contents:
        raise ValueError(f"expected {expected_contents} final requested contents; found {len(contents)}")
    if not contents:
        raise ValueError("no requested contents")
    for content in contents:
        labels = [row["attribute"] for row in selected.requests if row["content_id"] == content]
        if len(labels) != len(catalog) or set(labels) != set(catalog):
            raise ValueError(f"incomplete/duplicated final request grid for {content}; failures must remain as records")


def receipt(path: str | None, stage: str, outputs: list[Path], metadata: dict) -> None:
    if path is None:
        return
    value = {
        "schema_version": "parageo_rebuttal_stage_receipt_v1", "geometry_schema_version": SCHEMA_VERSION,
        "stage": stage, "status": "complete", "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "artifacts": [{"path": str(output.resolve()), "sha256": file_sha256(output)} for output in outputs],
        **metadata,
    }
    write_json(path, value)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("fit", "evaluate", "direction-audit"):
        command = commands.add_parser(name)
        command.add_argument("--records", required=True, help="final calibration request records, including failures")
        command.add_argument("--kv", required=True, help="memory/branch_ids/layers NPZ from the replay extractor")
        command.add_argument("--catalog", required=True, help="frozen 80-control catalog JSON")
        command.add_argument("--expected-train-contents", type=int, default=8)
        command.add_argument("--receipt", help="last-written completion receipt for the execution queue")
    fit = commands.choices["fit"]
    fit.add_argument("--label-set", choices=("80", "65", "all"), default="80")
    fit.add_argument("--rank", type=int, default=16)
    fit.add_argument("--output", required=True, help="new frozen NPZ; existing artifacts are never overwritten")
    fit.add_argument("--summary", help="defaults to OUTPUT with a .summary.json suffix")
    fit.add_argument("--model-identity", help="JSON file containing the exact frozen cfg['model'] object; required for generation")
    audit = commands.choices["direction-audit"]
    audit.add_argument("--label-set", choices=("80", "65", "all"), default="80")
    audit.add_argument("--frozen", required=True, help="matching full-training frozen artifact; independent test inputs are not accepted")
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--seed", type=int, default=15242424242)
    audit.add_argument("--disjoint-halves", action="store_true", help="descriptive 4+4 prototype refits conditional on the same frozen geometry")
    evaluate = commands.choices["evaluate"]
    evaluate.add_argument("--label-sets", default="80,65", help="comma-separated 80,65; all is for non-primary diagnostic catalogs")
    evaluate.add_argument("--external-records")
    evaluate.add_argument("--external-kv")
    evaluate.add_argument("--expected-test-contents", type=int, default=8)
    evaluate.add_argument("--frozen-65", help="required for the independent 65-label test")
    evaluate.add_argument("--frozen-80", help="reserved for a separately frozen 80-label external bank")
    evaluate.add_argument("--output-dir", required=True)
    evaluate.add_argument("--ranks", default="4,8,16,32")
    evaluate.add_argument("--random-seeds", default="0,1,2,3,4")
    evaluate.add_argument("--permutations", type=int, default=1000)
    evaluate.add_argument("--bootstrap", type=int, default=10000)
    evaluate.add_argument("--seed", type=int, default=15242424242)
    evaluate.add_argument("--permutation-all", action="store_true", help="also run nulls for descriptive ablations")
    evaluate.add_argument("--include-legacy", action="store_true", help="write batch-centered legacy analyses in separate folders")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    bank = load_feature_bank(args.records, args.kv)
    if args.command == "fit":
        catalog = read_catalog(args.catalog, args.label_set)
        validate_grid(bank, catalog, args.expected_train_contents)
        identity = json.loads(Path(args.model_identity).read_text(encoding="utf-8")) if args.model_identity else {}
        if not isinstance(identity, dict):
            raise ValueError("model identity must be a JSON object")
        fit_or_resume = resume_frozen_summary if Path(args.output).exists() else save_frozen_artifact
        summary = fit_or_resume(
            bank, catalog, args.output, rank=args.rank, label_set=args.label_set, model_identity=identity,
            protocol_metadata={"catalog_sha256": file_sha256(args.catalog), "expected_contents": args.expected_train_contents},
        )
        summary_path = Path(args.summary) if args.summary else Path(args.output).with_suffix(".summary.json")
        write_json(summary_path, summary)
        receipt(args.receipt, f"geometry_fit{args.label_set}", [Path(args.output), summary_path], {
            "artifact_id": summary["artifact_id"], "bank_id": summary["bank_id"],
            "protocol_hash": summary["protocol_hash"], "label_set": args.label_set,
            "training_only": True, "fit_output": str(Path(args.output).resolve()),
        })
        print(canonical_json({"status": "complete", "output": args.output, "summary": str(summary_path),
                              "artifact_id": summary["artifact_id"], "valid_features": summary["valid_features"]}))
        return 0
    if args.command == "direction-audit":
        catalog = read_catalog(args.catalog, args.label_set)
        validate_grid(bank, catalog, args.expected_train_contents)
        result = run_direction_audit(bank, catalog, args.frozen, args.output_dir, label_set=args.label_set,
                                     disjoint_halves=args.disjoint_halves, seed=args.seed)
        manifest = result["summary"]["manifest"]
        receipt(args.receipt, f"geometry_direction_audit{args.label_set}", [Path(path) for path in result["output_paths"]], {
            "training_only": True, "descriptive_only": True, "label_set": args.label_set,
            "bank_id": manifest["train_bank_id"], "frozen_artifact_id": manifest["frozen_artifact_id"],
        })
        print(canonical_json({"status": "complete", "summary": str(Path(args.output_dir) / "summary.json"),
                              "catalog_pairs": manifest["pair_count"], "descriptive_only": True}))
        return 0
    if bool(args.external_records) != bool(args.external_kv):
        raise ValueError("external records and external K/V must be provided together")
    label_sets = [value.strip() for value in args.label_sets.split(",") if value.strip()]
    if not label_sets or any(value not in {"80", "65", "all"} for value in label_sets):
        raise ValueError("label-sets must be a comma-separated subset of 80,65,all")
    if args.external_records and ("65" not in label_sets or not args.frozen_65):
        raise ValueError("independent testing requires label-set 65 and --frozen-65; create that TRAIN artifact first")
    external = load_feature_bank(args.external_records, args.external_kv) if args.external_records else None
    ranks = tuple(int(value) for value in args.ranks.split(",") if value.strip())
    random_seeds = tuple(int(value) for value in args.random_seeds.split(",") if value.strip())
    if any(rank < 1 for rank in ranks):
        raise ValueError("ranks must be positive")
    specs = standard_specs(ranks, random_seeds)
    root = Path(args.output_dir)
    summaries: list[Path] = []
    common = dict(permutations=args.permutations, bootstrap=args.bootstrap, seed=args.seed,
                  permutation_all=args.permutation_all)
    for label_set in label_sets:
        catalog = read_catalog(args.catalog, label_set)
        validate_grid(bank, catalog, args.expected_train_contents)
        folder = root / f"labels_{label_set}"
        run_evaluation(bank, catalog, folder / "strict_loco", specs=specs, **common)
        summaries.append(folder / "strict_loco" / "summary.json")
        if args.include_legacy:
            legacy_specs = [ProbeSpec(method="full"), ProbeSpec(method="pca"), ProbeSpec()]
            for legacy in ("legacy_fixed_basis_8_columns", "legacy_fixed_basis_effective_rank"):
                run_evaluation(bank, catalog, folder / legacy, specs=legacy_specs, protocol=legacy, **common)
                summaries.append(folder / legacy / "summary.json")
        if external is not None and label_set == "65":
            validate_grid(external, catalog, args.expected_test_contents)
            run_evaluation(bank, catalog, folder / "independent_content", test=external, specs=specs,
                           frozen_artifact=args.frozen_65, **common)
            summaries.append(folder / "independent_content" / "summary.json")
    index = {
        "schema_version": SCHEMA_VERSION, "status": "complete", "label_sets": label_sets,
        "summaries": [{"path": str(path.resolve()), "sha256": file_sha256(path)} for path in summaries],
        "note": "new acquisition and historical manuscript values are distinct; no old result is overwritten",
    }
    write_json(root / "evaluation_index.json", index)
    receipt(args.receipt, "geometry_evaluation", [root / "evaluation_index.json", *summaries], {
        "label_sets": label_sets, "training_source_hashes": bank.source_hashes,
        "external_source_hashes": external.source_hashes if external else None,
    })
    print(canonical_json({"status": "complete", "index": str(root / "evaluation_index.json"), "analyses": len(summaries)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
