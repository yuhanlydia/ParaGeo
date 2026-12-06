"""Prospective content admission for all twelve audio-B development baselines.

The original four-source gate checked only repeat 1. Reusing its thresholds on
all three repeats prevents a completed but unreliable development run from
automatically admitting a new 324-output panel. This changes future admission,
not the interpretation or denominators of any completed experiment.
"""
from __future__ import annotations

import math
import statistics


POLICY = {
    "schema": "audio_b_development_content_gate_v1",
    "sources": 4,
    "repeats": [1, 2, 3],
    "mean_wer_max": 0.05,
    "micro_wer_max": 0.05,
    "per_output_wer_max": 0.20,
    "insertions_max": 0,
    "deletions_max": 1,
    "hit_token_limit_allowed": False,
}


def development_content_gate(preparation: dict, records: list[dict]) -> dict:
    """Check every planned N output; never use PG scores or select good seeds.

    Identity/count inconsistencies are data errors and raise. Missing, failed,
    or poor-quality planned N outputs stay in the receipt and fail admission.
    """
    if preparation.get("phase") != "development":
        raise ValueError("Admission requires the four-source development panel")
    planned_rows = preparation.get("items", [])
    planned = {r["item_id"]: r for r in planned_rows}
    if len(planned) != len(planned_rows):
        raise ValueError("Duplicate planned identities")
    baselines = [r for r in planned_rows if r.get("arm") == "N"]
    sources = {r["content_id"] for r in baselines}
    cells = {(r["content_id"], r["repeat"]) for r in baselines}
    expected_cells = {(cid, rep) for cid in sources for rep in POLICY["repeats"]}
    if len(sources) != 4 or len(baselines) != 12 or cells != expected_cells:
        raise ValueError("Expected all four sources x three paired N repeats")
    observed = {}
    for row in records:
        key = row["item_id"]
        if key in observed or key not in planned:
            raise ValueError("Duplicate or foreign ASR identity: " + key)
        for name, value in planned[key].items():
            if row.get(name) != value:
                raise ValueError("ASR identity changed: " + key + "/" + name)
        observed[key] = row

    details, values = [], []
    errors_total = reference_total = 0
    for item in sorted(baselines, key=lambda r: r["item_id"]):
        row = observed.get(item["item_id"])
        reasons, wer = [], None
        counts = {} if row is None else (row.get("asr") or {}).get("normalized_wer") or {}
        if row is None or row.get("status") != "complete":
            reasons.append("missing_or_failed_asr")
        else:
            fields = ["errors", "reference_words", "insertions", "deletions", "substitutions"]
            if any(type(counts.get(k)) is not int or counts[k] < 0 for k in fields):
                raise ValueError("Invalid integer WER counts: " + item["item_id"])
            if counts["reference_words"] <= 0:
                raise ValueError("Empty reference: " + item["item_id"])
            if counts["errors"] != sum(counts[k] for k in ["substitutions", "deletions", "insertions"]):
                raise ValueError("WER count mismatch: " + item["item_id"])
            wer = counts.get("wer")
            if isinstance(wer, bool) or not isinstance(wer, (int, float)) or not math.isfinite(wer):
                raise ValueError("Invalid WER: " + item["item_id"])
            if not math.isclose(wer, counts["errors"] / counts["reference_words"], rel_tol=1e-9, abs_tol=1e-12):
                raise ValueError("WER disagrees with counts: " + item["item_id"])
            values.append(wer)
            errors_total += counts["errors"]
            reference_total += counts["reference_words"]
            if wer > POLICY["per_output_wer_max"]:
                reasons.append("per_output_wer")
            if counts["insertions"] > POLICY["insertions_max"]:
                reasons.append("insertions")
            if counts["deletions"] > POLICY["deletions_max"]:
                reasons.append("deletions")
        if row is None or row.get("stop_trace", {}).get("hit_token_limit") is not False:
            reasons.append("token_limit_or_missing_stop_trace")
        details.append({"item_id": item["item_id"], "content_id": item["content_id"],
                        "repeat": item["repeat"], "wer": wer, "reasons": reasons,
                        "passed": not reasons})
    complete = len(values) == 12
    mean = statistics.mean(values) if complete else None
    micro = errors_total / reference_total if complete else None
    checks = {
        "all_twelve_baselines_measured": complete,
        "every_output_passes": all(row["passed"] for row in details),
        "mean_wer": complete and mean <= POLICY["mean_wer_max"],
        "micro_wer": complete and micro <= POLICY["micro_wer_max"],
    }
    return {"schema": POLICY["schema"], "policy": dict(POLICY),
            "passed": all(checks.values()), "checks": checks,
            "planned_baselines": 12, "measured_baselines": len(values),
            "mean_wer": mean, "micro_wer": micro, "items": details,
            "scope": "Prospective content admission only; no pitch/PG outcome selection and no historical result replacement"}
