#!/usr/bin/env python3
"""Resolve and lock the RGB anchor used by the incremental Stage-1 ablation."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Any


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _artifact(path: Path) -> dict[str, Any]:
    if not path.is_file():
        raise FileNotFoundError(path)
    return {
        "path": str(path.resolve()),
        "sha256": _sha256(path),
        "size_bytes": path.stat().st_size,
    }


def _assert_ssp_profile(profile_path: Path, expected_enabled: bool) -> None:
    profile = _load_json(profile_path)
    args = profile.get("meta", {}).get("args", {})
    actual = bool(args.get("ss_enable_rgb")) and bool(
        args.get("ss_prune_after_rgb")
    )
    if actual != expected_enabled:
        raise RuntimeError(
            f"SSP profile mismatch in {profile_path}: "
            f"expected={expected_enabled} actual={actual}"
        )
    if not expected_enabled and (
        bool(args.get("ss_enable"))
        or bool(args.get("ss_enable_rgb"))
        or bool(args.get("ss_prune_after_rgb"))
    ):
        raise RuntimeError(f"No-Stage-1 anchor retained SSP flags: {profile_path}")


def resolve_anchor(
    root: Path,
    scene: str,
    mode: str,
    *,
    stage1_model_override: Path | None = None,
    stage1_reconstruction_receipt: Path | None = None,
) -> dict[str, Any]:
    formal = root / "experiments/aaai27_hold8_v2_native" / scene
    no_stage1 = (
        root
        / "experiments/aaai27_hold8_v2_native_no_stage1_support"
        / scene
    )

    if mode == "no_stage1":
        experiment = no_stage1
        model = experiment / "rgb_anchor/Model_RGB"
        policy_path = experiment / "protocol/stage1_support_policy.json"
        policy = _load_json(policy_path)
        if policy.get("stage1_support_mode") != "off":
            raise RuntimeError(f"Unexpected no-Stage-1 policy: {policy}")
        _assert_ssp_profile(
            experiment / "rgb_anchor/pipeline_profile.json",
            expected_enabled=False,
        )
        iteration = 30000
        components = {
            "ssp": False,
            "scsp": False,
            "rgb_sh_refit": False,
        }
        evidence = {
            "stage1_support_policy": _artifact(policy_path),
            "pipeline_profile": _artifact(
                experiment / "rgb_anchor/pipeline_profile.json"
            ),
        }
        source_kind = "rgb_3dgs_without_stage1"
        scsp_modified_count = None
    elif mode == "stage1":
        experiment = formal
        raw_model = experiment / "rgb_anchor/Model_RGB"
        profile_path = experiment / "rgb_anchor/pipeline_profile.json"
        scsp_root = experiment / "methods/scsp_refit_f3"
        scsp_manifest_path = (
            scsp_root / "scsp_anchor/adaptive_scale_manifest.json"
        )
        scsp_manifest = _load_json(scsp_manifest_path)
        if profile_path.is_file():
            _assert_ssp_profile(profile_path, expected_enabled=True)
            ssp_evidence = {"pipeline_profile": _artifact(profile_path)}
        else:
            # Phase-1 results produced on the scratch host were intentionally
            # synchronized to 900 without reconstructible pipeline caches.
            # The locked SCSP manifest still binds the exact formal SSP RGB
            # checkpoint/PLY, so verify those hashes instead of retraining RGB.
            completion_path = experiment / "rgb_anchor/completion.json"
            input_record = scsp_manifest.get("input", {})
            checkpoint = raw_model / "chkpnt30000.pth"
            ply = raw_model / "point_cloud/iteration_30000/point_cloud.ply"
            if input_record.get("checkpoint_sha256") != _sha256(checkpoint):
                raise RuntimeError(
                    f"Formal RGB checkpoint does not match locked SCSP input: {scene}"
                )
            if input_record.get("ply_sha256") != _sha256(ply):
                raise RuntimeError(
                    f"Formal RGB PLY does not match locked SCSP input: {scene}"
                )
            ssp_evidence = {
                "formal_rgb_completion": _artifact(completion_path),
                "locked_scsp_input_manifest": _artifact(scsp_manifest_path),
            }
        scsp_modified_count = int(
            scsp_manifest.get("counts", {}).get("modified_gaussians", -1)
        )
        if scsp_modified_count < 0:
            raise RuntimeError(
                f"Invalid SCSP modified count in {scsp_manifest_path}"
            )
        if scsp_modified_count == 0:
            alias_path = scsp_root / "alias_to_raw_f3.json"
            _load_json(alias_path)
            model = raw_model
            iteration = 30000
            source_kind = "stage1_ssp_scsp_noop"
            evidence = {
                **ssp_evidence,
                "scsp_manifest": _artifact(scsp_manifest_path),
                "scsp_noop_alias": _artifact(alias_path),
            }
            rgb_refit = False
        else:
            if stage1_model_override is not None:
                if stage1_reconstruction_receipt is None:
                    raise RuntimeError(
                        "A reconstructed Stage-1 model requires its receipt"
                    )
                model = stage1_model_override.resolve()
                reconstruction_evidence = {
                    "stage1_reconstruction_receipt": _artifact(
                        stage1_reconstruction_receipt
                    )
                }
                source_kind = "stage1_ssp_scsp_rgb_refit_reconstructed"
            else:
                model = scsp_root / "rgb_refit"
                reconstruction_evidence = {}
                source_kind = "stage1_ssp_scsp_rgb_refit"
            iteration = 35000
            evidence = {
                **ssp_evidence,
                "scsp_manifest": _artifact(scsp_manifest_path),
                "rgb_refit_audit": _artifact(
                    model / "rgb_appearance_refit_freeze_audit.json"
                ),
                **reconstruction_evidence,
            }
            rgb_refit = True
        components = {
            "ssp": True,
            "scsp": True,
            "rgb_sh_refit": rgb_refit,
        }
    else:
        raise ValueError(f"Unsupported anchor mode: {mode}")

    checkpoint = model / f"chkpnt{iteration}.pth"
    ply = model / f"point_cloud/iteration_{iteration}/point_cloud.ply"
    results = model / "results.json"
    per_view = model / "per_view.json"
    return {
        "schema": "uav-tgs-aaai27-incremental-ablation-anchor-v1",
        "scene": scene,
        "anchor_mode": mode,
        "source_kind": source_kind,
        "source_experiment": str(experiment.resolve()),
        "source_model": str(model.resolve()),
        "source_iteration": iteration,
        "stage1_components": components,
        "scsp_modified_gaussians": scsp_modified_count,
        "artifacts": {
            "checkpoint": _artifact(checkpoint),
            "ply": _artifact(ply),
            "rgb_results": _artifact(results),
            "rgb_per_view": _artifact(per_view),
            **evidence,
        },
    }


def _write_atomic(path: Path, value: dict[str, Any]) -> None:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    value["payload_sha256"] = hashlib.sha256(payload).hexdigest()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f"{path.name}.tmp-{os.getpid()}")
    temporary.write_text(
        json.dumps(value, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--scene", required=True)
    parser.add_argument(
        "--mode", choices=("no_stage1", "stage1"), required=True
    )
    parser.add_argument("--stage1-model-override", type=Path)
    parser.add_argument("--stage1-reconstruction-receipt", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.mode != "stage1" and (
        args.stage1_model_override is not None
        or args.stage1_reconstruction_receipt is not None
    ):
        parser.error("Stage-1 override options require --mode stage1")
    value = resolve_anchor(
        args.root.resolve(),
        args.scene,
        args.mode,
        stage1_model_override=args.stage1_model_override,
        stage1_reconstruction_receipt=args.stage1_reconstruction_receipt,
    )
    _write_atomic(args.output, value)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "source_kind": value["source_kind"],
                "source_iteration": value["source_iteration"],
                "scsp_modified_gaussians": value[
                    "scsp_modified_gaussians"
                ],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
