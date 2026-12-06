"""Independent child runtime for the bounded source-audio-prefill experiment.

Historical source hashes remain provenance. Current child code is frozen in its
own checkout; neither the historical source tree nor its locks are rewritten.
"""
from __future__ import annotations
import importlib.metadata
import json
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(PROJECT / "src"), str(PROJECT / "scripts")]
from speech_negotiation_kv.rebuttal_identity import file_sha256

SCHEMA = "source_audio_b_runtime_v1"
PHASE = "source_audio_prefill_exploratory"
SCOPE = "source_audio_prefill_only_pre_rope"
LAYERS = [16, 20, 24, 28, 32, 36]


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def bind_file(files, path, expected=None):
    path = Path(path).resolve()
    observed = file_sha256(path)
    if expected is not None and observed != expected:
        raise ValueError("Frozen input changed: " + str(path))
    if str(path) in files and files[str(path)] != observed:
        raise ValueError("Conflicting artifact identities: " + str(path))
    files[str(path)] = observed
    return observed


def historical_development(root):
    """Validate immutable input data without importing its old source validator."""
    from diagnose_audio_b_reference import collect_locks
    root = Path(root).resolve()
    prep, lock = read_json(root / "preparation.json"), read_json(root / "runtime_lock.json")
    if prep.get("phase") != "development" or prep.get("template") != "repeat_v1":
        raise ValueError("Use the completed four-source development root, not confirmation")
    if prep.get("deadline") != lock.get("deadline"):
        raise ValueError("Historical preparation/runtime deadlines differ")
    locks, historical = collect_locks(root)
    files = {}
    for name in ("preparation.json", "directions.npz"):
        path = root / name
        expected = historical.get(str(path))
        if expected is None:
            raise ValueError("Historical runtime did not bind " + name)
        bind_file(files, path, expected)
    for path, data in locks.items():
        bind_file(files, path, data["sha256"])
    native = next((data["document"] for data in locks.values()
                   if "owner" in data["document"] and "environments" in data["document"]), None)
    if native is None:
        raise ValueError("Missing original native interpreter/environment identities")
    admission = native.get("admission", {})
    if (native.get("arithmetic") != lock.get("arithmetic")
            or admission.get("admitted") is not True):
        raise ValueError("Missing matching original arithmetic qualification")
    qualification = Path(admission["qualification_path"])
    bind_file(files, qualification, admission["qualification_sha256"])
    qualified = read_json(qualification)
    if (not qualified.get("passed") or not qualified["plan"].get("float32_diagnostic")
            or qualified["plan"].get("matmul_mode") != "reference_single_token_diagnostic"):
        raise ValueError("Original FP32-reference qualification is not valid")
    amendment = Path(admission["approved_protocol_amendment_path"])
    bind_file(files, amendment, admission["approved_protocol_amendment_sha256"])
    decision = read_json(amendment)
    if decision.get("approved_by_user") is not True or decision.get("arithmetic") != lock["arithmetic"]:
        raise ValueError("Original approved arithmetic amendment changed")
    return prep, lock, native, historical, files


def bind_assets(prep, lock, historical, files):
    """Reuse local snapshots only; do not download or silently accept new assets."""
    official = prep["config"]["official_glm"]
    roots = [prep["config"]["model"]["name"], official["repo_root"],
             official["decoder_path"], official["speech_tokenizer_path"],
             lock["evaluation"]["asr_model_path"]]
    for name in dict.fromkeys(roots):
        root = Path(name)
        if not root.is_absolute() or not root.is_dir():
            raise ValueError("Expected a pre-existing local asset directory: " + name)
        count = 0
        for path in sorted(root.rglob("*")):
            if (not path.is_file() or any(p in (".git", "__pycache__") for p in path.parts)
                    or path.suffix in (".pyc", ".lock", ".incomplete")):
                continue
            resolved = str(path.resolve())
            if resolved not in historical:
                raise ValueError("Asset was not frozen by the original runtime: " + str(path))
            bind_file(files, path, historical[resolved])
            count += 1
        if not count:
            raise ValueError("Empty asset directory: " + name)
    for name, expected in historical.items():
        if "transformers_modules" in Path(name).parts and Path(name).suffix == ".py":
            bind_file(files, name, expected)


def validate_environment(lock, role):
    expected = lock["environments"][role]
    # Keep the venv executable path: resolving its symlink can erase its identity.
    if Path(sys.executable).absolute() != Path(expected["executable"]).absolute():
        raise ValueError("Wrong native interpreter for " + role)
    versions = expected["versions"]
    if versions.get("python") != sys.version:
        raise ValueError("Native Python version changed")
    for name, value in versions.items():
        if name == "python" or value is None:
            continue
        if importlib.metadata.version(name) != value:
            raise ValueError("Native package version changed: " + name)


def validate_runtime(root):
    from run_source_audio_b_generation import validate_panel
    root = Path(root).resolve()
    prep_path, lock_path = root / "preparation.json", root / "runtime_lock.json"
    lock = read_json(lock_path)
    if lock.get("schema") != SCHEMA or lock.get("intervention_scope") != SCOPE:
        raise ValueError("Not a source-audio-prefill child runtime")
    files = lock["files"]
    for path in (prep_path, root / "directions.npz", Path(__file__).resolve()):
        if str(path) not in files:
            raise ValueError("Required child artifact is not frozen: " + str(path))
    for path, expected in files.items():
        if file_sha256(path) != expected:
            raise ValueError("Frozen child input/source/asset changed: " + path)
    prep = read_json(prep_path)
    if (prep.get("schema") != "source_audio_b_preparation_v1" or prep.get("phase") != PHASE
            or prep.get("intervention_scope") != SCOPE or prep.get("template") != "repeat_v1"):
        raise ValueError("Child preparation contract changed")
    if prep.get("deadline") != lock["deadline"] or prep["axes_metadata"]["layers"] != LAYERS:
        raise ValueError("Inherited deadline or frozen layer order changed")
    parent = Path(lock["development_root"])
    if file_sha256(parent / "runtime_lock.json") != lock["development_runtime_sha256"]:
        raise ValueError("Historical development runtime changed")
    original = read_json(parent / "preparation.json")
    if original["deadline"] != prep["deadline"] or original["config"] != prep["config"]:
        raise ValueError("Child must reuse original deadline and model/decoder settings")
    if (file_sha256(root / "directions.npz") != file_sha256(parent / "directions.npz")
            or prep["axes_source_sha256"] != file_sha256(parent / "directions.npz")):
        raise ValueError("The existing A-derived direction must be reused without refitting")
    validate_panel(prep, lock)
    source_count, repeats = prep["source_count"], prep["repeats"]
    expected_ids = {f"audiob:dev:{i:02d}" for i in range(source_count)}
    if source_count not in (1, 4) or repeats not in (1, 3):
        raise ValueError("Bounded panel size changed")
    if {r["content_id"] for r in prep["items"]} != expected_ids:
        raise ValueError("Only the fixed first development sources are permitted")
    old = {r["item_id"]: r for r in original["items"]}
    reused = ("content_id", "repeat", "seed", "decode_seed", "prompt", "prompt_token_ids",
              "input_audio_token_ids", "source_wav_path", "source_audio_sha256", "target_text")
    for row in prep["items"]:
        source = old[row["parent_item_id"]]
        expected_parent = f"{row['content_id']}::r{row['repeat']}::N"
        if row["parent_item_id"] != expected_parent or source["arm"] != "N":
            raise ValueError("Expected the original paired N source")
        if any(row.get(k) != source.get(k) for k in reused):
            raise ValueError("Source, prompt, reference, or paired seed drift")
        if file_sha256(row["source_wav_path"]) != row["source_audio_sha256"]:
            raise ValueError("Source waveform changed")
    if {r["repeat"] for r in prep["items"]} != set(range(1, repeats + 1)):
        raise ValueError("Repeat count metadata differs from the planned grid")
    return prep, lock, file_sha256(lock_path)
