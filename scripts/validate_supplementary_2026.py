#!/usr/bin/env python3
"""Check selected invariants in PUBLIC ParaGeo supplementary aggregate files.

This is a saved-report integrity check. It cannot independently reproduce
the scientific results without the original audio, source-token and K/V data.
"""
from __future__ import annotations
import csv
from math import isclose
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results" / "supplementary_2026"


def rows(path, key):
    with (ROOT / path).open(newline="", encoding="utf-8") as stream:
        data = list(csv.DictReader(stream))
    assert data, f"Empty released aggregate: {path}"
    result = {r[key]: r for r in data}
    assert len(result) == len(data), f"Duplicate {key}: {path}"
    return result


def check(actual, expected, label, atol=5e-5):
    assert isclose(float(actual), expected, rel_tol=0.0, abs_tol=atol), (
        f"{label}: observed={actual}; expected={expected}"
    )


def main():
    geom = rows("geometry/LAMBDA_REPRESENTATION_METHODS.csv", "method")
    check(geom["pca16"]["a_original_margin"], 0.26362477, "PCA held-out margin")
    check(geom["parageo16"]["a_original_margin"], 0.26457386, "ParaGeo held-out margin")
    check(geom["pca16"]["a1_alignment"], 0.37907675, "PCA alignment")
    check(geom["parageo16"]["a1_alignment"], 0.41920584, "ParaGeo alignment")
    check(100*float(geom["parageo16"]["sentence_energy_retention"]), 5.1903, "ParaGeo sentence-energy %")

    c1 = rows("components/METHODS.csv", "method")
    for k, expected in (("pg_within_k", 0.42353409), ("pg_within_kv", 0.47591356),
                        ("pg_within_v", 0.49699242), ("pg_global_kv", 0.49898667)):
        check(c1[k]["margin"], expected, k + " cosine margin")
    check(float(c1["pg_within_v"]["margin"]) - float(c1["pg_within_kv"]["margin"]),
          0.02107886, "V-minus-joint margin")

    b1 = rows("intervention/METHODS.csv", "method")
    check(b1["L000"]["mean_odd_nats_per_audio_token"], 0.01089826, "PCA odd")
    check(b1["L100"]["mean_odd_nats_per_audio_token"], 0.01441108, "ParaGeo odd")
    check(b1["L100"]["both_signs_correct_percent"], 100.0, "ParaGeo both signs")
    check(b1["R1"]["both_signs_correct_percent"], 70.0, "Random 1 both signs")
    check(float(b1["L100"]["mean_odd_nats_per_audio_token"])
          -float(b1["L000"]["mean_odd_nats_per_audio_token"]), 0.00351282, "ParaGeo minus PCA odd")

    print("PASS: published supplementary aggregates match their expected numeric checkpoints")
    print("NOTE: this checks released CSV summaries; raw-trajectory scientific reruns require original inputs")


if __name__ == "__main__":
    main()
