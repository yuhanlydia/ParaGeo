"""Auditable SpeechParaling prompt/parser adaptation with a single-POST transport.

The upstream evaluation module is never imported: it creates an API client and
contains its own retry/randomization loop.  Only the two verified pure functions
are compiled from its pinned source.  Model and endpoint identity are explicit.
This is a transport adaptation, not a claim to reproduce the historical service.
"""
from __future__ import annotations

import ast
import base64
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import ssl
import subprocess
import threading
import time
from typing import Callable, Mapping
from urllib.parse import quote, urlsplit

from .rebuttal_audio import (StageStore, atomic_json, canonical_hash, file_sha256,
                            read_records, utc_now, verify_declared_audio_hash, wave_information)

SPEECHPARALING_REVISION = "1b70aa7a41520ff8d28d9e395f9f4fd5c1a47775"
NATIVE_SCORER_PATH = "judge_data/judge_code/para_con/para_con_short_sin_en.py"
NATIVE_SCORER_BLOB = "a71a224d61e35d2ba77537d94a4d8a80b4ea985c"
NATIVE_PROMPTS_PATH = "jsonl_prompt_en/para_con/short_sin.jsonl"
NATIVE_PROMPTS_BLOB = "d980f7a4cfdc9514acf2d4879b4896797b9e7ea5"
PAIR_PROTOCOL = "speechparaling-static-native-prompt-parser-rest-v1"
BLIND_PROTOCOL = "supplementary-single-clip-blind-overlapping-attributes-v1"
OFFICIAL_BASE_URL = "https://generativelanguage.googleapis.com"


def git_blob_hash(data: bytes) -> str:
    return hashlib.sha1(b"blob " + str(len(data)).encode("ascii") + b"\0" + data).hexdigest()


def extract_native_functions(source: str) -> tuple[Callable, Callable]:
    tree = ast.parse(source)
    names = {"build_judger_prompts", "normalize_json_output"}
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name in names]
    if {node.name for node in functions} != names or len(functions) != 2:
        raise ValueError("expected exactly the two native prompt/parser functions")
    for function in functions:
        if function.decorator_list:
            raise ValueError("native pure functions must have no decorators")
        if any(isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal))
               for node in ast.walk(function)):
            raise ValueError("native prompt/parser functions must not import or mutate global state")
    module = ast.fix_missing_locations(ast.Module(body=functions, type_ignores=[]))
    namespace = {"json": json, "__builtins__": {"len": len, "str": str, "int": int, "range": range}}
    exec(compile(module, "<verified-native-prompt-parser>", "exec"), namespace)
    return namespace["build_judger_prompts"], namespace["normalize_json_output"]


class NativeStaticScorer:
    def __init__(self, benchmark_root: str | Path):
        root = Path(benchmark_root).resolve()
        source, prompts = root / NATIVE_SCORER_PATH, root / NATIVE_PROMPTS_PATH
        source_bytes, prompt_bytes = source.read_bytes(), prompts.read_bytes()
        if git_blob_hash(source_bytes) != NATIVE_SCORER_BLOB:
            raise ValueError("native judge source does not match the pinned upstream blob")
        if git_blob_hash(prompt_bytes) != NATIVE_PROMPTS_BLOB:
            raise ValueError("native static prompt file does not match the pinned upstream blob")
        self.build_prompt, self.parse = extract_native_functions(source_bytes.decode("utf-8"))
        self.prompts = [json.loads(line) for line in prompt_bytes.decode("utf-8").splitlines() if line.strip()]
        # A verified two-file export can sit inside the caller's repository;
        # its ancestor repository is not a SpeechParaling checkout.
        checkout_head = None
        if (root / ".git").exists():
            git = subprocess.run(["git", "-C", str(root), "rev-parse", "HEAD"], text=True, capture_output=True)
            if git.returncode:
                raise ValueError("cannot verify the native benchmark checkout HEAD")
            checkout_head = git.stdout.strip()
        if checkout_head is not None and checkout_head != SPEECHPARALING_REVISION:
            raise ValueError("benchmark checkout HEAD differs from the pinned upstream commit")
        self.provenance = {"upstream_commit": SPEECHPARALING_REVISION,
                           "checkout_head": checkout_head,
                           "scorer_path": NATIVE_SCORER_PATH, "scorer_git_blob": NATIVE_SCORER_BLOB,
                           "scorer_sha256": hashlib.sha256(source_bytes).hexdigest(),
                           "prompt_path": NATIVE_PROMPTS_PATH, "prompt_git_blob": NATIVE_PROMPTS_BLOB,
                           "prompt_sha256": hashlib.sha256(prompt_bytes).hexdigest(),
                           "native_model_literal": "gemini-3-pro-preview",
                           "native_temperature": 1.0, "adaptation": "single-POST REST; fixed AB/BA; bounded retries"}

    def verify_item(self, row: Mapping) -> tuple[str, list[str]]:
        index = row.get("native_index", row.get("native_prompt_index"))
        if type(index) is not int or not 1 <= index <= len(self.prompts):
            raise ValueError("native_index must be the original one-based static prompt row")
        expected = self.prompts[index - 1]
        if row.get("prompt") != expected["prompt"] or list(row.get("dimensions", [])) != expected["dimensions"]:
            raise ValueError(f"item {row.get('item_id')} does not match native prompt row {index}")
        if row.get("task", "static") != "static":
            raise ValueError("this pinned adapter implements only the planned static task")
        dimensions = [str(value) for value in expected["dimensions"]]
        if not dimensions or len(dimensions) != len(set(dimensions)):
            raise ValueError("native dimensions must be nonempty and unique")
        return expected["prompt"], dimensions


def fixed_ab_mapping(item_id: str, candidate: str, baseline: str, *, seed: int) -> dict[str, int]:
    if not item_id or not candidate or not baseline or candidate == baseline:
        raise ValueError("pair identity must contain distinct method names and a nonempty item ID")
    digest = canonical_hash({"namespace": "judge-order-v1", "seed": int(seed),
                             "item_id": str(item_id), "candidate": candidate, "baseline": baseline})
    first = 1 + int(digest[-1], 16) % 2
    return {"forward": first, "reverse": 3 - first}


def _cluster_id(row: Mapping) -> str:
    value = row.get("cluster_id") or row.get("source_text_id") or row.get("content_id")
    if value is None:
        raise ValueError("explicit cluster_id/source_text_id/content_id is required for independent-unit aggregation")
    return str(value)


def _generation_audio(row: Mapping, role: str, wav_root: str | Path) -> dict:
    status = row.get(f"{role}_generation_status", row.get(f"{role}_status"))
    value = row.get(f"{role}_wav")
    declarations = {"declared_audio_sha256": row.get(f"{role}_audio_sha256"),
                    "declared_output_audio_sha256": row.get(f"{role}_output_audio_sha256")}
    if status == "generation_failed":
        return {**declarations, "state": "generation_failed", "declared_status": status, "wav_path": value,
                "reason": row.get(f"{role}_failure_reason", "upstream_generation_failed")}
    if status != "complete":
        return {**declarations, "state": "artifact_blocked", "declared_status": status,
                "reason": "generation_terminal_status_not_complete_or_failed", "wav_path": value}
    if not value:
        return {**declarations, "state": "artifact_blocked", "declared_status": status, "reason": "missing_output_wav_path"}
    path = Path(str(value)).expanduser()
    if not path.is_absolute():
        path = Path(wav_root) / path
    info = {}
    try:
        info = wave_information(path)
        for suffix in ("audio_sha256", "output_audio_sha256"):
            field = f"{role}_{suffix}"
            verify_declared_audio_hash(info["audio_sha256"], row.get(field), field=field)
        if info["all_zero_audio"]:
            return {**info, **declarations, "state": "generation_failed", "declared_status": status, "reason": "all_zero_waveform"}
        return {**info, **declarations, "state": "valid", "declared_status": status}
    except (OSError, ValueError, RuntimeError) as error:
        return {**info, **declarations, "state": "artifact_blocked", "declared_status": status,
                "reason": f"{type(error).__name__}: {error}", "wav_path": str(path)}


def generation_failure_score(candidate_state: str, baseline_state: str) -> float | None:
    if candidate_state == baseline_state == "generation_failed":
        return 0.5
    if candidate_state == "generation_failed" and baseline_state == "valid":
        return 0.0
    if candidate_state == "valid" and baseline_state == "generation_failed":
        return 1.0
    return None  # Missing artifacts/API outcomes are not model losses or ties.


def prepare_pair_jobs(rows: list[dict], scorer: NativeStaticScorer, *, seed: int,
                      wav_root: str | Path = ".") -> list[dict]:
    jobs, seen = [], set()
    for row in rows:
        demand, dimensions = scorer.verify_item(row)
        item_id = str(row["item_id"])
        candidate, baseline = str(row["candidate_name"]), str(row["baseline_name"])
        comparison = canonical_hash({"candidate": candidate, "baseline": baseline})
        identity = (comparison, item_id)
        if identity in seen:
            raise ValueError(f"duplicate comparison/item: {identity}")
        seen.add(identity)
        audios = {role: _generation_audio(row, role, wav_root) for role in ("candidate", "baseline")}
        before, between = scorer.build_prompt(demand, "、".join(dimensions), dimensions)
        mapping = fixed_ab_mapping(item_id, candidate, baseline, seed=seed)
        pair_hash = canonical_hash({"item_id": item_id, "comparison_id": comparison,
                                    "candidate_audio": audios["candidate"], "baseline_audio": audios["baseline"],
                                    "prompt": demand, "dimensions": dimensions})
        for order in ("forward", "reverse"):
            job = {"protocol": PAIR_PROTOCOL, "item_id": item_id, "cluster_id": _cluster_id(row),
                   "comparison_id": comparison, "candidate_name": candidate, "baseline_name": baseline,
                   "native_index": row.get("native_index", row.get("native_prompt_index")),
                   "dimensions": dimensions, "order": order, "candidate_position": mapping[order],
                   "input_pair_hash": pair_hash, "audios": audios,
                   "before_audio": before, "between_audio": between,
                   "generation_failure_score": generation_failure_score(
                       audios["candidate"]["state"], audios["baseline"]["state"])}
            job["job_id"] = canonical_hash({"protocol": PAIR_PROTOCOL, "item_id": item_id,
                                            "comparison_id": comparison, "order": order})
            jobs.append(job)
    return jobs


def validate_pair_result(parsed: object, dimensions: list[str], candidate_position: int) -> dict:
    if not isinstance(parsed, dict):
        raise ValueError("native judge did not return a JSON object")
    result = {}
    for index, dimension in enumerate(dimensions, 1):
        winner = parsed.get(f"winner_{index}")
        score1, score2 = parsed.get(f"score_1_{index}"), parsed.get(f"score_2_{index}")
        if type(winner) is not int or winner not in (0, 1, 2):
            raise ValueError(f"missing/invalid winner_{index}")
        if any(type(score) is not int or not 0 <= score <= 3 for score in (score1, score2)):
            raise ValueError(f"missing/invalid 0..3 native scores for dimension {index}")
        result[dimension] = 0.5 if winner == 0 else float(winner == candidate_position)
    return {"dimension_preferences": result,
            "order_preference": sum(result.values()) / len(result), "native_judgment": parsed}


def blind_prompt(attributes: list[dict]) -> str:
    names = [value.get("name") for value in attributes]
    if not names or any(not isinstance(name, str) or not name for name in names) or len(names) != len(set(names)):
        raise ValueError("blind attribute definitions need unique, nonempty names")
    if any(not isinstance(value.get("definition"), str) or not value["definition"] for value in attributes):
        raise ValueError("every blind attribute needs a frozen definition")
    return (
        "Listen to the supplied audio. This is a single-clip auditory-delivery assessment. "
        "No target delivery or method identity is supplied. Rate every listed trait independently; "
        "traits can overlap. Judge audible voice, prosody and delivery, not sentiment inferred only "
        "from the words. Do not guess which trait was requested. Use null and uncertain=true when "
        "the audio does not support a reliable judgment. Scores: 0=no audible evidence, 1=weak or "
        "ambiguous evidence, 2=clear but moderate/inconsistent evidence, 3=clear sustained evidence. "
        "Give concise audible evidence with start_s/end_s timestamps. Return only JSON: "
        '{"attributes":[{"name":"exact supplied name","score":0,"uncertain":false,'
        '"evidence":[{"start_s":0.0,"end_s":1.0,"description":"audible observation"}]}],'
        '"notes":"brief quality/uncertainty note"}. Include each supplied trait exactly once. '
        "The following is the same complete trait list for every clip:\n"
        + json.dumps(attributes, ensure_ascii=False, sort_keys=True))


def prepare_blind_jobs(rows: list[dict], attributes: list[dict], *, wav_root: str | Path = ".") -> list[dict]:
    prompt = blind_prompt(attributes)
    jobs, seen = [], set()
    for row in rows:
        item_id = str(row.get("item_id") or row.get("branch_id"))
        if item_id in seen or item_id == "None":
            raise ValueError("blind manifest needs unique item_id/branch_id")
        seen.add(item_id)
        # A decoder record can contain the original upstream failure as an
        # audit annotation while the retained tokens have since decoded.
        effective_status = (row.get("status") if row.get("measurement_stage") == "decode" else
                            row.get("generation_status", row.get("status", "complete")))
        adapted = {"candidate_generation_status": effective_status,
                   "candidate_wav": row.get("wav_path", row.get("output_audio")),
                   "candidate_audio_sha256": row.get("audio_sha256"),
                   "candidate_output_audio_sha256": row.get("output_audio_sha256")}
        audio = _generation_audio(adapted, "candidate", wav_root)
        jobs.append({"protocol": BLIND_PROTOCOL, "job_id": canonical_hash({"protocol": BLIND_PROTOCOL, "item_id": item_id}),
                     "item_id": item_id, "cluster_id": _cluster_id(row), "before_audio": prompt,
                     "attributes": attributes, "audios": {"candidate": audio},
                     # This field is an audit annotation only.  Transport never includes it.
                     "private_requested_attribute": row.get("attribute", row.get("attribute_id"))})
    return jobs


def validate_blind_result(parsed: object, attributes: list[dict], duration_s: float) -> dict:
    if not isinstance(parsed, dict) or not isinstance(parsed.get("attributes"), list):
        raise ValueError("blind result must contain an attributes list")
    expected = [value["name"] for value in attributes]
    values = parsed["attributes"]
    if (len(values) != len(expected) or any(not isinstance(value, dict) for value in values) or
            {value.get("name") for value in values} != set(expected)):
        raise ValueError("blind result must contain exactly the frozen attribute list")
    for value in values:
        score = value.get("score")
        if score is not None and (type(score) is not int or not 0 <= score <= 3):
            raise ValueError("blind score must be 0..3 or null")
        if type(value.get("uncertain")) is not bool or (score is None and not value["uncertain"]):
            raise ValueError("blind uncertainty must be explicit")
        if not isinstance(value.get("evidence"), list):
            raise ValueError("blind evidence must be a list")
        for segment in value["evidence"]:
            if not isinstance(segment, dict):
                raise ValueError("blind evidence segments must be JSON objects")
            start, end = segment.get("start_s"), segment.get("end_s")
            if (isinstance(start, bool) or isinstance(end, bool) or
                    not isinstance(start, (float, int)) or not isinstance(end, (float, int)) or
                    not math.isfinite(start) or not math.isfinite(end) or not 0 <= start <= end <= duration_s + 0.25):
                raise ValueError("blind evidence timestamps are outside the clip")
            if not isinstance(segment.get("description"), str):
                raise ValueError("blind evidence must have a text description")
    return {"blind_judgment": parsed}


@dataclass
class TransportResponse:
    status_code: int
    body: str
    headers: dict
    http_posts: int = 1


class TransportProblem(Exception):
    def __init__(self, message: str, *, ambiguous: bool, http_posts: int):
        super().__init__(message)
        self.ambiguous, self.http_posts = ambiguous, http_posts


class GeminiRESTTransport:
    """Exactly one HTTP POST per call, no SDK or HTTP automatic retries/redirects."""
    def __init__(self, *, api_key: str, model_id: str, base_url: str = OFFICIAL_BASE_URL,
                 api_version: str = "v1beta", timeout_s: float = 120.0,
                 max_output_tokens: int = 8192, max_payload_bytes: int = 18_000_000):
        if not api_key or not model_id:
            raise ValueError("an actual API credential and explicit model ID are required")
        model_id = model_id.removeprefix("models/")
        if not re.fullmatch(r"[A-Za-z0-9._-]+", model_id) or not re.fullmatch(r"v[0-9][A-Za-z0-9]*", api_version):
            raise ValueError("invalid Gemini model ID or API version")
        parsed = urlsplit(base_url)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password or
                parsed.query or parsed.fragment):
            raise ValueError("base URL must be an explicit HTTPS endpoint without credentials/query/fragment")
        if not math.isfinite(timeout_s) or timeout_s <= 0 or max_output_tokens <= 0 or max_payload_bytes <= 0:
            raise ValueError("transport bounds must be positive")
        self._api_key = api_key
        self.model_id, self.base_url, self.api_version = model_id, base_url.rstrip("/"), api_version
        self.host, self.port = parsed.hostname, parsed.port or 443
        prefix = parsed.path.rstrip("/")
        if not prefix.endswith("/" + api_version):
            prefix += "/" + api_version
        self.path = prefix + "/models/" + quote(model_id, safe="") + ":generateContent"
        self.timeout_s, self.max_output_tokens, self.max_payload_bytes = timeout_s, max_output_tokens, max_payload_bytes

    @property
    def provenance(self) -> dict:
        return {"transport": "stdlib-https-single-post", "model_id": self.model_id,
                "base_url": self.base_url, "api_version": self.api_version, "temperature": 1.0,
                "timeout_s": self.timeout_s, "max_output_tokens": self.max_output_tokens,
                "max_payload_bytes": self.max_payload_bytes, "automatic_retries": 0,
                "follow_redirects": False, "sdk_requests_per_attempt": 1}

    def make_payload(self, job: Mapping) -> dict:
        def audio_part(audio: Mapping) -> dict:
            data = Path(audio["wav_path"]).read_bytes()
            if hashlib.sha256(data).hexdigest() != audio["audio_sha256"]:
                raise ValueError("WAV changed after job was frozen")
            if data[:4] not in (b"RIFF", b"RF64") or data[8:12] != b"WAVE":
                raise ValueError("audio/wav payload is not a WAV file")
            return {"inlineData": {"mimeType": "audio/wav", "data": base64.b64encode(data).decode("ascii")}}
        if job["protocol"] == PAIR_PROTOCOL:
            first = "candidate" if job["candidate_position"] == 1 else "baseline"
            second = "baseline" if first == "candidate" else "candidate"
            parts = [{"text": job["before_audio"]}, audio_part(job["audios"][first]),
                     {"text": job["between_audio"]}, audio_part(job["audios"][second])]
        else:
            parts = [{"text": job["before_audio"]}, audio_part(job["audios"]["candidate"])]
        # No method names, file names, target label annotations or references are
        # inserted beyond the original native pairwise prompt / blind trait list.
        return {"contents": [{"role": "user", "parts": parts}],
                "generationConfig": {"temperature": 1.0, "maxOutputTokens": self.max_output_tokens}}

    def post(self, payload: dict) -> TransportResponse:
        body = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
        if len(body) > self.max_payload_bytes:
            raise ValueError("inline request exceeds fixed payload limit; do not truncate or upload silently")
        connection = http.client.HTTPSConnection(self.host, self.port, timeout=self.timeout_s,
                                                 context=ssl.create_default_context())
        dispatch_started = False
        try:
            connection.connect()
            dispatch_started = True  # Partial writes are ambiguous, not safe automatic repeats.
            connection.request("POST", self.path, body=body,
                               headers={"Content-Type": "application/json", "x-goog-api-key": self._api_key})
            response = connection.getresponse()
            raw = response.read().decode("utf-8", errors="replace")
            headers = {key.lower(): value for key, value in response.getheaders()
                       if key.lower() in {"retry-after", "x-request-id", "x-goog-request-id", "content-type", "date"}}
            return TransportResponse(response.status, raw, headers)
        except (OSError, http.client.HTTPException) as error:
            # Deliberately exclude credentials and request bodies from errors.
            raise TransportProblem(type(error).__name__, ambiguous=dispatch_started,
                                   http_posts=int(dispatch_started)) from error
        finally:
            connection.close()


def parse_response_text(response: TransportResponse) -> tuple[str, dict]:
    body = json.loads(response.body)
    if not isinstance(body, dict):
        raise ValueError("provider response must be a JSON object")
    candidates = body.get("candidates", [])
    if not isinstance(candidates, list) or not candidates or not isinstance(candidates[0], dict):
        raise ValueError("provider returned no candidate (possibly safety/blocking)")
    content = candidates[0].get("content", {})
    if not isinstance(content, dict):
        raise ValueError("provider candidate has invalid content")
    parts = content.get("parts", [])
    if not isinstance(parts, list) or any(not isinstance(part, dict) for part in parts):
        raise ValueError("provider candidate has invalid parts")
    text = "".join(part["text"] for part in parts if isinstance(part.get("text"), str) and not part.get("thought", False))
    if not text.strip():
        raise ValueError("provider returned no evaluable text")
    metadata = {"model_version": body.get("modelVersion"), "response_id": body.get("responseId"),
                "usage_metadata": body.get("usageMetadata"), "finish_reason": candidates[0].get("finishReason")}
    return text, metadata


def retry_delay(headers: Mapping, attempt: int) -> float:
    value = headers.get("retry-after")
    if value:
        try:
            seconds = float(value)
            if math.isfinite(seconds):
                return max(0.0, seconds)
        except (ValueError, TypeError):
            try:
                stamp = parsedate_to_datetime(str(value))
                if stamp.tzinfo is None:
                    stamp = stamp.replace(tzinfo=timezone.utc)
                return max(0.0, stamp.timestamp() - time.time())
            except (ValueError, TypeError):
                pass
    return float(min(2**attempt, 30))


class RequestBudget:
    def __init__(self, store: StageStore, *, max_calls: int, requests_per_minute: float):
        if max_calls <= 0 or not math.isfinite(requests_per_minute) or requests_per_minute <= 0:
            raise ValueError("request budgets must be positive")
        self.max_calls, self.used = max_calls, len(list((store.root / "attempts").glob("*/*.start.json")))
        self.interval, self.next_slot = 60.0 / requests_per_minute, time.monotonic()
        self._lock = threading.Lock()

    def reserve(self, deadline_epoch: float | None = None) -> str:
        with self._lock:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                return "deadline"
            if self.used >= self.max_calls:
                return "budget"
            slot = max(self.next_slot, time.monotonic())
            if deadline_epoch is not None and time.time() + slot - time.monotonic() >= deadline_epoch:
                return "deadline"
            self.used += 1
            self.next_slot = slot + self.interval
        while time.monotonic() < slot:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                return "deadline"
            time.sleep(max(0.0, min(slot - time.monotonic(), 1.0)))
        return "reserved"


def _result_base(job: Mapping, request_hash: str) -> dict:
    fields = ("job_id", "protocol", "item_id", "cluster_id", "comparison_id", "candidate_name",
              "baseline_name", "order", "candidate_position", "dimensions", "native_index",
              "input_pair_hash", "generation_failure_score", "private_requested_attribute")
    return {**{key: job[key] for key in fields if key in job}, "request_hash": request_hash,
            "audio_states": {key: value["state"] for key, value in job["audios"].items()},
            "audio_sha256": {key: value.get("audio_sha256") for key, value in job["audios"].items()}}


def process_judge_job(job: dict, *, store: StageStore, transport: GeminiRESTTransport,
                      budget: RequestBudget, parse_native: Callable | None,
                      max_attempts: int = 3, max_inline_retry_wait_s: float = 30.0,
                      deadline_epoch: float | None = None) -> dict:
    if not 1 <= max_attempts <= 3:
        raise ValueError("max_attempts must count all actual attempts and be <=3")
    key = job["job_id"]
    request_hash = store.bind_request(key, {"job": job})
    existing = store.result(key)
    if existing:
        return existing
    base = _result_base(job, request_hash)
    states = list(base["audio_states"].values())
    if any(state != "valid" for state in states):
        status = "artifact_blocked" if "artifact_blocked" in states else "generation_failed"
        return store.commit(key, {**base, "status": status, "reason": "see frozen request audio states"})
    attempts = store.attempts(key)
    # A receipt is durable before parsing; a crash after HTTP response does not
    # justify another paid request.  Re-parse it locally below.
    if attempts and attempts[-1]["finish"] and attempts[-1]["finish"].get("result"):
        return store.commit(key, {**base, **attempts[-1]["finish"]["result"]})
    if attempts and attempts[-1]["finish"] is None and attempts[-1]["receipt"] is None:
        return store.commit(key, {**base, "status": "unknown", "reason": "dispatch_without_receipt_requires_reconciliation",
                                  "attempts": len(attempts)})
    if attempts and attempts[-1]["finish"]:
        prior = attempts[-1]["finish"]
        if prior.get("retryable") is False:
            return store.commit(key, {**base, "status": prior.get("status", "api_failed"),
                                      "reason": prior.get("reason"), "attempts": len(attempts)})
        if float(prior.get("retry_not_before_unix") or 0) > time.time():
            return {**base, "status": "deferred", "retry_not_before_unix": prior["retry_not_before_unix"]}
    if len(attempts) >= max_attempts and not (attempts[-1]["finish"] is None and attempts[-1]["receipt"]):
        return store.commit(key, {**base, "status": "api_failed", "reason": "attempt_budget_exhausted", "attempts": len(attempts)})
    replay_receipt = bool(attempts and attempts[-1]["finish"] is None and attempts[-1]["receipt"])
    number = len(attempts) if replay_receipt else len(attempts) + 1
    while number <= max_attempts:
        if deadline_epoch is not None and time.time() >= deadline_epoch and not replay_receipt:
            return {**base, "status": "deferred", "reason": "deadline"}
        response = None
        started = time.monotonic()
        try:
            if replay_receipt:
                receipt = attempts[-1]["receipt"]
                response = TransportResponse(receipt["status_code"], receipt["body"], receipt["headers"], receipt.get("http_posts", 1))
                replay_receipt = False
            else:
                payload = transport.make_payload(job)
                # Validate/size/hash locally before reserving a dispatch.
                payload_bytes = json.dumps(payload, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
                if len(payload_bytes) > transport.max_payload_bytes:
                    raise ValueError("audio request exceeds frozen inline payload limit")
                reservation = budget.reserve(deadline_epoch)
                if reservation == "deadline":
                    return {**base, "status": "deferred", "reason": "deadline"}
                if reservation == "budget":
                    return store.commit(key, {**base, "status": "unscored_budget_exhausted", "attempts": number - 1})
                store.start_attempt(key, number, {"request_hash": request_hash,
                                                 "payload_sha256": hashlib.sha256(payload_bytes).hexdigest(),
                                                 "payload_bytes": len(payload_bytes),
                                                 "candidate_position": job.get("candidate_position"),
                                                 "automatic_retries": 0})
                response = transport.post(payload)
                store.receipt(key, number, {"status_code": response.status_code, "body": response.body,
                                            "headers": response.headers, "http_posts": response.http_posts,
                                            "received_at": utc_now()})
            if not 200 <= response.status_code < 300:
                retryable = response.status_code in (408, 429, 500, 502, 503, 504)
                finish = {"status": "api_failed", "reason": f"HTTP {response.status_code}",
                          "retryable": retryable, "http_posts": response.http_posts,
                          "elapsed_s": time.monotonic() - started}
            else:
                text, service_metadata = parse_response_text(response)
                if job["protocol"] == PAIR_PROTOCOL:
                    parsed, parse_status = parse_native(text)
                    if parse_status != "Success":
                        raise ValueError("native JSON parser rejected provider response")
                    measurement = validate_pair_result(parsed, job["dimensions"], job["candidate_position"])
                else:
                    cleaned = text.strip()
                    if cleaned.startswith("```json") and cleaned.endswith("```"):
                        cleaned = cleaned[7:-3].strip()
                    measurement = validate_blind_result(json.loads(cleaned), job["attributes"],
                                                        job["audios"]["candidate"]["duration_s"])
                result = {"status": "complete", "attempts": number, "raw_response_text": text,
                          "service": service_metadata, **measurement}
                store.finish_attempt(key, number, {"status": "complete", "retryable": False,
                                                   "result": result, "http_posts": response.http_posts,
                                                   "elapsed_s": time.monotonic() - started})
                return store.commit(key, {**base, **result})
        except TransportProblem as error:
            finish = {"status": "unknown" if error.ambiguous else "api_failed", "reason": str(error),
                      "retryable": not error.ambiguous, "http_posts": error.http_posts,
                      "elapsed_s": time.monotonic() - started}
        except (ValueError, TypeError, KeyError, OSError) as error:
            # A local preflight failure has no start/receipt and consumes no API call.
            if not (store.root / "attempts" / key / f"{number:02d}.start.json").exists():
                return store.commit(key, {**base, "status": "artifact_blocked", "reason": str(error), "attempts": number - 1})
            finish = {"status": "api_failed", "reason": f"{type(error).__name__}: {error}",
                      "retryable": response is not None and 200 <= response.status_code < 300,
                      "http_posts": response.http_posts if response else None,
                      "elapsed_s": time.monotonic() - started}
        delay = retry_delay(response.headers if response else {}, number)
        finish["retry_not_before_unix"] = time.time() + delay if finish["retryable"] else None
        store.finish_attempt(key, number, finish)
        if not finish["retryable"] or number == max_attempts:
            return store.commit(key, {**base, "status": finish["status"], "reason": finish["reason"], "attempts": number})
        if delay > max_inline_retry_wait_s:
            return {**base, "status": "deferred", "retry_not_before_unix": finish["retry_not_before_unix"]}
        remaining = delay
        while remaining > 0:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                return {**base, "status": "deferred", "reason": "deadline",
                        "retry_not_before_unix": finish["retry_not_before_unix"]}
            step = min(remaining, 1.0)
            time.sleep(step)
            remaining -= step
        number += 1
    raise AssertionError("unreachable attempt state")


def run_judge_jobs(jobs: list[dict], *, store: StageStore, transport: GeminiRESTTransport,
                   parse_native: Callable | None, concurrency: int, max_calls: int,
                   requests_per_minute: float, max_attempts: int = 3,
                   deadline_epoch: float | None = None) -> dict:
    if not 1 <= concurrency <= 8:
        raise ValueError("concurrency must be between 1 and 8")
    if len({job["job_id"] for job in jobs}) != len(jobs):
        raise ValueError("duplicate logical judge job")
    for job in jobs:
        store.bind_request(job["job_id"], {"job": job})
    budget = RequestBudget(store, max_calls=max_calls, requests_per_minute=requests_per_minute)
    todo = iter(job for job in jobs if store.result(job["job_id"]) is None)
    statuses = Counter()
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        pending = {}
        def submit_next() -> None:
            if deadline_epoch is not None and time.time() >= deadline_epoch:
                return
            job = next(todo, None)
            if job is not None:
                future = executor.submit(process_judge_job, job, store=store, transport=transport,
                                         budget=budget, parse_native=parse_native, max_attempts=max_attempts,
                                         deadline_epoch=deadline_epoch)
                pending[future] = job["job_id"]
        for _ in range(concurrency):
            submit_next()
        while pending:
            completed, _ = wait(pending, timeout=30.0, return_when=FIRST_COMPLETED)
            for future in completed:
                job_id = pending.pop(future)
                try:
                    result = future.result()
                    statuses[result["status"]] += 1
                except Exception as error:
                    # Never retry an unexpectedly interrupted request automatically.
                    statuses["worker_error"] += 1
                    atomic_json(store.root / "worker_errors" / f"{job_id}.json",
                                {"job_id": job_id, "error_type": type(error).__name__, "reason": str(error)})
                submit_next()
            atomic_json(store.root / "progress.json", {"updated_at": utc_now(), "active": len(pending),
                                                        "reserved_attempts": budget.used,
                                                        "max_calls": max_calls, "this_pass_statuses": dict(statuses)}, replace=True)
    results = store.export()
    retry_times = []
    for job in jobs:
        if store.result(job["job_id"]) is not None:
            continue
        history = store.attempts(job["job_id"])
        finish = history[-1]["finish"] if history else None
        if finish and finish.get("retryable") and finish.get("retry_not_before_unix"):
            retry_times.append(float(finish["retry_not_before_unix"]))
    return {"requested_logical_jobs": len(jobs), "committed_records": len(results),
            "pending_logical_jobs": sum(store.result(job["job_id"]) is None for job in jobs),
            "resume_not_before_unix": min(retry_times) if retry_times else None,
            "reserved_attempts_all_passes": budget.used, "max_calls": max_calls,
            "deadline_reached": deadline_epoch is not None and time.time() >= deadline_epoch,
            "status_counts": dict(Counter(value["status"] for value in results)),
            "this_pass_statuses": dict(statuses)}


def cluster_summary(items: list[dict], *, repeats: int = 10000, seed: int = 14242424242) -> dict:
    import numpy as np
    if repeats <= 0:
        raise ValueError("bootstrap repeats must be positive")
    groups = defaultdict(list)
    for item in items:
        groups[item["cluster_id"]].append(float(item["score"]))
    cluster_rows = [{"cluster_id": key, "n_items": len(values), "score": float(np.mean(values))}
                    for key, values in sorted(groups.items())]
    scores = np.asarray([row["score"] for row in cluster_rows], dtype=np.float64)
    if not len(scores):
        return {"n_items": 0, "n_clusters": 0, "score": None, "lower_95": None, "upper_95": None, "clusters": []}
    rng = np.random.default_rng(seed)
    bootstrap = np.empty(repeats)
    for offset in range(0, repeats, 1000):
        count = min(1000, repeats - offset)
        bootstrap[offset:offset + count] = scores[rng.integers(0, len(scores), size=(count, len(scores)))].mean(axis=1)
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    return {"n_items": len(items), "n_clusters": len(scores), "score": float(scores.mean()),
            "item_weighted_score_descriptive": float(np.mean([item["score"] for item in items])),
            "lower_95": float(lower), "upper_95": float(upper), "bootstrap_repeats": repeats,
            "bootstrap_seed": seed, "weighting": "dimensions then AB/BA within item; equal weight per text/source cluster",
            "clusters": cluster_rows}


def aggregate_pairwise(planned_jobs: list[dict], results: list[dict], *, repeats: int = 10000,
                       seed: int = 14242424242) -> dict:
    result_map = {row["job_id"]: row for row in results if row.get("protocol") == PAIR_PROTOCOL}
    if len(result_map) != sum(row.get("protocol") == PAIR_PROTOCOL for row in results):
        raise ValueError("duplicate logical results")
    grouped = defaultdict(dict)
    for job in planned_jobs:
        if job["protocol"] == PAIR_PROTOCOL:
            key = (job["comparison_id"], job["item_id"])
            if job["order"] in grouped[key]:
                raise ValueError("duplicate planned item/order")
            grouped[key][job["order"]] = job
    comparisons = defaultdict(list)
    for (comparison, item_id), orders in grouped.items():
        if set(orders) != {"forward", "reverse"}:
            raise ValueError("each planned pair requires forward and reverse")
        first, second = orders["forward"], orders["reverse"]
        if first["candidate_position"] == second["candidate_position"] or first["input_pair_hash"] != second["input_pair_hash"]:
            raise ValueError("AB/BA mapping or pair identity mismatch")
        records = [result_map.get(orders[order]["job_id"]) for order in ("forward", "reverse")]
        for order, result in zip(("forward", "reverse"), records):
            if result is not None and result.get("request_hash") != canonical_hash({"job": orders[order]}):
                raise ValueError("result does not belong to the frozen item/order request")
        complete = all(value is not None and value.get("status") == "complete" for value in records)
        item = {"item_id": item_id, "cluster_id": first["cluster_id"],
                "candidate_name": first["candidate_name"], "baseline_name": first["baseline_name"],
                "order_statuses": [value.get("status") if value else "pending" for value in records],
                "score": None, "generation_failure_score": first.get("generation_failure_score")}
        if complete:
            # Recompute from immutable native winners, rather than trust summaries.
            order_scores = [validate_pair_result(value["native_judgment"], first["dimensions"],
                                                orders[order]["candidate_position"])["order_preference"]
                            for value, order in zip(records, ("forward", "reverse"))]
            item["score"] = sum(order_scores) / 2
            item["order_scores"] = order_scores
            item["position_disagreement"] = order_scores[0] != order_scores[1]
        comparisons[comparison].append(item)
    output = {}
    for comparison, items in sorted(comparisons.items()):
        complete = [item for item in items if item["score"] is not None]
        sensitivity = [{**item, "score": item["score"] if item["score"] is not None else item["generation_failure_score"]}
                       for item in items if item["score"] is not None or item["generation_failure_score"] is not None]
        output[comparison] = {"candidate_name": items[0]["candidate_name"], "baseline_name": items[0]["baseline_name"],
                              "planned_items": len(items), "complete_double_orders": len(complete),
                              "unscored_items": len(items) - len(complete),
                              "conditional_valid_pair_preference": cluster_summary(complete, repeats=repeats, seed=seed),
                              "generation_failure_sensitivity": cluster_summary(sensitivity, repeats=repeats, seed=seed),
                              "sensitivity_covers_all_planned": len(sensitivity) == len(items),
                              "api_missing_not_imputed": len(items) - len(sensitivity), "items": items}
    return {"protocol": PAIR_PROTOCOL, "scale": "0..1; win=1 tie=0.5 loss=0", "comparisons": output}


def aggregate_blind(planned_jobs: list[dict], results: list[dict], *, repeats: int = 10000,
                    seed: int = 14242424242) -> dict:
    jobs = {job["job_id"]: job for job in planned_jobs if job["protocol"] == BLIND_PROTOCOL}
    groups = defaultdict(list)
    for job in jobs.values():
        for trait in job["attributes"]:
            groups[trait["name"]]  # Keep even an all-null trait in the report.
    completed = 0
    uncertain = Counter()
    for row in results:
        if row.get("protocol") != BLIND_PROTOCOL or row.get("status") != "complete":
            continue
        job = jobs[row["job_id"]]
        if row.get("request_hash") != canonical_hash({"job": job}):
            raise ValueError("blind result does not belong to the frozen audio request")
        validate_blind_result(row["blind_judgment"], job["attributes"], job["audios"]["candidate"]["duration_s"])
        completed += 1
        for trait in row["blind_judgment"]["attributes"]:
            uncertain[trait["name"]] += int(trait["uncertain"])
            if trait["score"] is not None:
                groups[trait["name"]].append({"item_id": job["item_id"], "cluster_id": job["cluster_id"], "score": trait["score"]})
    return {"protocol": BLIND_PROTOCOL, "supplementary_only": True,
            "planned_clips": len(jobs), "completed_clips": completed,
            "metric_note": "independent overlapping ordinal trait ratings, not native preference or exact-label accuracy",
            "traits": {name: {**cluster_summary(values, repeats=repeats, seed=seed), "uncertain_count": uncertain[name]}
                       for name, values in sorted(groups.items())}}


def aggregate_store(path: str | Path, *, repeats: int = 10000, seed: int = 14242424242) -> dict:
    root = Path(path)
    # A queue may use immutable shards.  Recompute from all item commits, never
    # average shard summaries (which would change weights/independent units).
    stage_dirs = [root] if (root / "requests").is_dir() else sorted(
        {p.parent for p in root.rglob("requests") if p.is_dir()})
    if not stage_dirs:
        raise FileNotFoundError("no judge request directories found for aggregation")
    planned, results = [], []
    scientific_protocols = defaultdict(set)
    for directory in stage_dirs:
        run = json.loads((directory / "run.json").read_text(encoding="utf-8"))
        protocol = run["protocol"]
        if protocol.get("protocol") not in (PAIR_PROTOCOL, BLIND_PROTOCOL):
            continue
        signature = {key: protocol.get(key) for key in (
            "protocol", "transport", "native", "attributes_sha256", "order_seed", "module_sha256", "script_sha256")}
        scientific_protocols[protocol["protocol"]].add(canonical_hash(signature))
        planned.extend(json.loads(p.read_text(encoding="utf-8"))["request"]["job"]
                       for p in sorted((directory / "requests").glob("*.json")))
        results.extend(read_records(directory))
    if any(len(values) > 1 for values in scientific_protocols.values()):
        raise ValueError("shards contain different scientific judge protocols; aggregate them separately")
    if len({job["job_id"] for job in planned}) != len(planned):
        raise ValueError("duplicate logical jobs across shards; do not double-count retried copies")
    service_versions = {protocol: sorted({row.get("service", {}).get("model_version") for row in results
                                         if row.get("protocol") == protocol and
                                         row.get("service", {}).get("model_version")})
                        for protocol in (PAIR_PROTOCOL, BLIND_PROTOCOL)}
    if any(len(versions) > 1 for versions in service_versions.values()):
        raise ValueError("provider returned multiple model versions within a protocol; separate these evaluations")
    output = {"pairwise": aggregate_pairwise(planned, results, repeats=repeats, seed=seed),
              "blind_supplementary": aggregate_blind(planned, results, repeats=repeats, seed=seed),
              "status_counts": dict(Counter(row.get("status") for row in results)),
              "stage_directories": [str(directory.resolve()) for directory in stage_dirs],
              "service_model_versions": service_versions,
              "completed_without_service_version": sum(row.get("status") == "complete" and
                  not row.get("service", {}).get("model_version") for row in results)}
    atomic_json(root / "summary.json", output, replace=True)
    return output
