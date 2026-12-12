#!/usr/bin/env python3
"""Paired six-scene statistical tests for the frozen AAAI27 comparison.

The independent experimental unit is a scene.  This utility deliberately
does not treat held-out views as independent samples.  It evaluates the two
predeclared summary endpoints used in the paper:

* expected-depth median absolute error (lower is better), and
* thermal PSNR (higher is better).

For each endpoint it reports a Friedman omnibus test across Ours and the five
external methods, followed by one exact two-sided Wilcoxon signed-rank test
against the strongest external scene-equal mean.  The two paired p-values are
Holm-adjusted as one family.  No training, rendering, or metric recomputation
is performed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
from typing import Any, Iterable

import numpy as np
from scipy.stats import friedmanchisquare, rankdata, wilcoxon


SCHEMA = "uav-tgs-aaai27-paired-scene-statistics-v1"
OURS = "SCSP-Refit+F3"
EXTERNAL_METHOD_PREFIXES = (
    "ThermalGaussian-OMMG",
    "MMOne",
    "Thermal3D-GS",
    "ThermoNeRF",
    "PhysIR-Splat-SH",
)
ENDPOINTS = (
    {
        "column": "depth_median_abs_error_m",
        "label": "Expected-depth MedAE (m)",
        "higher_is_better": False,
    },
    {
        "column": "thermal_psnr",
        "label": "Thermal PSNR (dB)",
        "higher_is_better": True,
    },
)


class StatisticsInputError(ValueError):
    """Raised when the frozen per-scene table violates the paired contract."""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _resolve_external_methods(methods: Iterable[str]) -> tuple[str, ...]:
    available = tuple(sorted(set(methods)))
    resolved: list[str] = []
    for prefix in EXTERNAL_METHOD_PREFIXES:
        matches = [name for name in available if name.startswith(prefix)]
        if len(matches) != 1:
            raise StatisticsInputError(
                f"expected one method beginning with {prefix!r}, found {matches}"
            )
        resolved.append(matches[0])
    return tuple(resolved)


def _holm_adjust(p_values: list[float]) -> list[float]:
    """Return Holm step-down adjusted p-values in original order."""

    if not p_values:
        return []
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted_sorted: list[float] = []
    running = 0.0
    total = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (total - rank) * float(p_values[index]))
        running = max(running, candidate)
        adjusted_sorted.append(running)
    adjusted = [0.0] * total
    for index, value in zip(order, adjusted_sorted):
        adjusted[index] = value
    return adjusted


def _rank_biserial(benefit: np.ndarray) -> float:
    """Paired rank-biserial effect; positive values favor Ours."""

    nonzero = np.asarray(benefit, dtype=np.float64)
    nonzero = nonzero[nonzero != 0]
    if nonzero.size == 0:
        return 0.0
    ranks = rankdata(np.abs(nonzero))
    positive = float(ranks[nonzero > 0].sum())
    negative = float(ranks[nonzero < 0].sum())
    return (positive - negative) / (positive + negative)


def _read_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    required = {"scene", "display_name"} | {
        endpoint["column"] for endpoint in ENDPOINTS
    }
    if not rows:
        raise StatisticsInputError("input table is empty")
    missing = required - set(rows[0])
    if missing:
        raise StatisticsInputError(f"input table lacks columns: {sorted(missing)}")
    return rows


def analyze(path: Path) -> dict[str, Any]:
    rows = _read_rows(path)
    external = _resolve_external_methods(row["display_name"] for row in rows)
    methods = (OURS,) + external

    by_method_scene: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        method = row["display_name"]
        if method not in methods:
            continue
        key = (method, row["scene"])
        if key in by_method_scene:
            raise StatisticsInputError(f"duplicate method-scene row: {key}")
        by_method_scene[key] = row

    scene_sets = {
        method: {
            scene for (candidate, scene) in by_method_scene if candidate == method
        }
        for method in methods
    }
    common_scenes = set.intersection(*(scene_sets[method] for method in methods))
    if any(scene_sets[method] != common_scenes for method in methods):
        raise StatisticsInputError(
            f"methods do not share one paired scene set: {scene_sets}"
        )
    if len(common_scenes) != 6:
        raise StatisticsInputError(
            f"the formal comparison requires exactly six scenes, got "
            f"{sorted(common_scenes)}"
        )
    scenes = tuple(sorted(common_scenes))

    results: list[dict[str, Any]] = []
    raw_pairwise_p: list[float] = []
    for endpoint in ENDPOINTS:
        column = endpoint["column"]
        values: dict[str, np.ndarray] = {}
        for method in methods:
            vector = np.asarray(
                [
                    float(by_method_scene[(method, scene)][column])
                    for scene in scenes
                ],
                dtype=np.float64,
            )
            if not np.isfinite(vector).all():
                raise StatisticsInputError(
                    f"non-finite {column} values for {method}: {vector.tolist()}"
                )
            values[method] = vector

        omnibus = friedmanchisquare(*(values[method] for method in methods))
        external_means = {
            method: float(values[method].mean()) for method in external
        }
        if endpoint["higher_is_better"]:
            strongest = max(external, key=lambda method: external_means[method])
            benefit = values[OURS] - values[strongest]
        else:
            strongest = min(external, key=lambda method: external_means[method])
            benefit = values[strongest] - values[OURS]

        paired = wilcoxon(
            values[OURS],
            values[strongest],
            alternative="two-sided",
            method="exact",
        )
        raw_pairwise_p.append(float(paired.pvalue))
        results.append(
            {
                "endpoint": column,
                "endpoint_label": endpoint["label"],
                "higher_is_better": endpoint["higher_is_better"],
                "scene_count": len(scenes),
                "friedman_chi_square": float(omnibus.statistic),
                "friedman_degrees_of_freedom": len(methods) - 1,
                "friedman_p_value": float(omnibus.pvalue),
                "strongest_external_method": strongest,
                "ours_scene_equal_mean": float(values[OURS].mean()),
                "strongest_external_scene_equal_mean": external_means[strongest],
                "paired_median_benefit": float(np.median(benefit)),
                "paired_benefit_definition": (
                    "ours_minus_external"
                    if endpoint["higher_is_better"]
                    else "external_minus_ours"
                ),
                "wilcoxon_w": float(paired.statistic),
                "wilcoxon_exact_two_sided_p_value": float(paired.pvalue),
                "paired_rank_biserial": float(_rank_biserial(benefit)),
                "ours_better_scene_count": int((benefit > 0).sum()),
                "external_better_scene_count": int((benefit < 0).sum()),
                "tie_scene_count": int((benefit == 0).sum()),
                "scene_values": {
                    scene: {
                        "ours": float(values[OURS][index]),
                        "strongest_external": float(values[strongest][index]),
                        "benefit": float(benefit[index]),
                    }
                    for index, scene in enumerate(scenes)
                },
            }
        )

    adjusted = _holm_adjust(raw_pairwise_p)
    for result, adjusted_p in zip(results, adjusted):
        result["wilcoxon_holm_adjusted_p_value"] = float(adjusted_p)
        result["paired_significant_at_0p05"] = bool(adjusted_p < 0.05)

    return {
        "schema": SCHEMA,
        "source": {
            # Keep the portable receipt free of machine-specific absolute paths.
            "path": path.name,
            "sha256": _sha256(path),
        },
        "independent_unit": "scene",
        "paired_scenes": list(scenes),
        "methods": list(methods),
        "multiple_testing": {
            "family": [endpoint["column"] for endpoint in ENDPOINTS],
            "procedure": "Holm step-down",
            "alpha": 0.05,
        },
        "results": results,
    }


def _write_csv(payload: dict[str, Any], path: Path) -> None:
    fieldnames = (
        "endpoint",
        "scene_count",
        "friedman_chi_square",
        "friedman_degrees_of_freedom",
        "friedman_p_value",
        "strongest_external_method",
        "ours_scene_equal_mean",
        "strongest_external_scene_equal_mean",
        "paired_median_benefit",
        "wilcoxon_w",
        "wilcoxon_exact_two_sided_p_value",
        "wilcoxon_holm_adjusted_p_value",
        "paired_rank_biserial",
        "ours_better_scene_count",
        "external_better_scene_count",
        "tie_scene_count",
        "paired_significant_at_0p05",
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for result in payload["results"]:
            writer.writerow({name: result[name] for name in fieldnames})


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    args = parser.parse_args()

    payload = analyze(args.input)
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(payload, args.output_csv)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
