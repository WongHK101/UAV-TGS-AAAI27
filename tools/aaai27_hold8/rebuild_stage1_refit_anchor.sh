#!/usr/bin/env bash
set -Eeuo pipefail

if [[ $# -ne 2 ]]; then
  echo "usage: $0 Scene output_root" >&2
  exit 2
fi

SCENE="$1"
OUTPUT_ROOT="$2"
ROOT="${UAV_TGS_ROOT:-$(pwd)}"
CODE="$ROOT/code"
PY="$ROOT/environments/uav-tgs/bin/python"
FORMAL="$ROOT/experiments/aaai27_hold8_v2_native/$SCENE"
DERIVED="$ROOT/derived/aaai27_hold8_v2/$SCENE"
WORK="$DERIVED/workspace"
RUNTIME="$DERIVED/runtime_lists"
RGB_MODEL="$FORMAL/rgb_anchor/Model_RGB"
RGB_CKPT="$RGB_MODEL/chkpnt30000.pth"
RGB_PLY="$RGB_MODEL/point_cloud/iteration_30000/point_cloud.ply"
LOCKED_MANIFEST="$FORMAL/methods/scsp_refit_f3/scsp_anchor/adaptive_scale_manifest.json"
ANCHOR="$OUTPUT_ROOT/scsp_anchor"
REFIT="$OUTPUT_ROOT/rgb_refit"
SEQUENCE="$OUTPUT_ROOT/camera_sequence.json"
LOG_ROOT="$OUTPUT_ROOT/logs"
RECEIPT="$OUTPUT_ROOT/reconstruction_receipt.json"
STATUS="$OUTPUT_ROOT/STATUS"

sha() { sha256sum "$1" | awk '{print $1}'; }
require_file() { [[ -f "$1" ]] || { echo "missing required file: $1" >&2; exit 1; }; }

if [[ -f "$STATUS" ]]; then
  test "$(tr -d '\r\n' < "$STATUS")" = passed
  require_file "$REFIT/chkpnt35000.pth"
  require_file "$RECEIPT"
  echo "$SCENE reconstructed Stage-1 anchor already passed"
  exit 0
fi
test ! -e "$OUTPUT_ROOT"
mkdir -p "$OUTPUT_ROOT" "$LOG_ROOT"
test -z "$(git -C "$CODE" status --porcelain=v1 --untracked-files=all)"
require_file "$RGB_CKPT"
require_file "$RGB_PLY"
require_file "$LOCKED_MANIFEST"
require_file "$WORK/sparse/0/points3D.bin"
require_file "$RUNTIME/train_list.txt"
require_file "$RUNTIME/test_list.txt"

HEAD="$(git -C "$CODE" rev-parse HEAD)"
"$PY" "$CODE/tools/build_adaptive_scale_anchor.py" \
  --scene-name "$SCENE" --method scsp \
  --input-model-dir "$RGB_MODEL" --output-model-dir "$ANCHOR" \
  --anchor-iteration 30000 --sparse-root "$WORK/sparse/0" \
  --support-voxel-size 1.5 --support-max-voxel-radius 2 \
  --locked-manifest "$LOCKED_MANIFEST" \
  --expected-checkpoint-sha256 "$(sha "$RGB_CKPT")" \
  --expected-ply-sha256 "$(sha "$RGB_PLY")" --code-commit "$HEAD" \
  > "$LOG_ROOT/scsp_projection.jsonl"

"$PY" - "$LOCKED_MANIFEST" "$ANCHOR/adaptive_scale_manifest.json" <<'PY'
import json, sys
from pathlib import Path
locked_path, rebuilt_path = map(Path, sys.argv[1:])
locked = json.loads(locked_path.read_text(encoding="utf-8"))
rebuilt = json.loads(rebuilt_path.read_text(encoding="utf-8"))
if locked["modified_indices_sha256"] != rebuilt["modified_indices_sha256"]:
    raise RuntimeError("Rebuilt SCSP candidate set differs from the locked manifest")
if locked["counts"]["modified_gaussians"] != rebuilt["counts"]["modified_gaussians"]:
    raise RuntimeError("Rebuilt SCSP modified count differs from the locked manifest")
replay = rebuilt.get("locked_projection_replay")
if not isinstance(replay, dict) or not replay.get("candidate_set_revalidated"):
    raise RuntimeError("Rebuilt SCSP manifest does not prove locked projection replay")
if replay.get("expected_output_scaling_sha256") != locked["tensor_hashes"]["output"]["scaling"]:
    raise RuntimeError("Rebuilt SCSP replay target differs from the locked scaling hash")
if rebuilt["tensor_hashes"]["output"] != locked["tensor_hashes"]["output"]:
    raise RuntimeError("Rebuilt SCSP model tensors differ from the locked anchor")
left = locked["modified_rows"]
right = rebuilt["modified_rows"]
if len(left) != len(right):
    raise RuntimeError("Rebuilt SCSP row count differs from the locked manifest")
for expected, actual in zip(left, right):
    for key in ("gaussian_index", "maximum_axis", "support_source"):
        if expected[key] != actual[key]:
            raise RuntimeError(f"SCSP row mismatch for {key}")
    for key in (
        "local_support_distance",
        "row_threshold",
        "activated_scale_before",
        "activated_scale_after",
    ):
        if expected[key] != actual[key]:
            raise RuntimeError(f"SCSP locked replay mismatch for {key}")
PY

TRAIN_SHA="$(sha "$RUNTIME/train_list.txt")"
TEST_SHA="$(sha "$RUNTIME/test_list.txt")"
ANCHOR_CKPT="$ANCHOR/chkpnt30000.pth"
"$PY" "$CODE/tools/build_fixed_camera_sequence.py" \
  --camera-names "$RUNTIME/train_list.txt" --output "$SEQUENCE" \
  --seed 0 --steps 5000 --scene "$SCENE" \
  --split-sha256 "$TRAIN_SHA" --anchor-sha256 "$(sha "$ANCHOR_CKPT")"

cd "$CODE"
"$PY" train.py -s "$WORK" --images images -r -1 --eval -m "$REFIT" \
  --train_list "$RUNTIME/train_list.txt" --test_list "$RUNTIME/test_list.txt" \
  --train_list_sha256 "$TRAIN_SHA" --test_list_sha256 "$TEST_SHA" \
  --start_checkpoint "$ANCHOR_CKPT" --iterations 35000 \
  --save_iterations 35000 --checkpoint_iterations 35000 --test_iterations 35000 \
  --position_lr_max_steps 30000 --rgb_continuation_anchor_iteration 30000 \
  --rgb_continuation_scheduler_horizon 30000 --rgb_continuation_updates 5000 \
  --rgb_continuation_recipe appearance_only --rgb_optimizer_state fresh \
  --fixed_camera_sequence "$SEQUENCE" --artifact_save_semantics aligned \
  --optimizer_step_at_final_iteration --disable_viewer --benchmark_efficiency \
  --efficiency_output "$OUTPUT_ROOT/rgb_refit_efficiency.json" \
  --efficiency_stage rgb_sh_only_refit 2>&1 | tee "$LOG_ROOT/rgb_refit.log"

"$PY" render.py -s "$WORK" --images images -m "$REFIT" -r 1 --eval \
  --train_list "$RUNTIME/train_list.txt" --test_list "$RUNTIME/test_list.txt" \
  --train_list_sha256 "$TRAIN_SHA" --test_list_sha256 "$TEST_SHA" \
  --iteration 35000 --skip_train --save_by_image_name \
  2>&1 | tee "$LOG_ROOT/render.log"
"$PY" metrics.py -m "$REFIT" 2>&1 | tee "$LOG_ROOT/metrics.log"

require_file "$REFIT/chkpnt35000.pth"
require_file "$REFIT/point_cloud/iteration_35000/point_cloud.ply"
require_file "$REFIT/rgb_appearance_refit_freeze_audit.json"
require_file "$REFIT/results.json"
require_file "$REFIT/per_view.json"

"$PY" - "$RECEIPT" "$SCENE" "$HEAD" "$LOCKED_MANIFEST" \
  "$ANCHOR/adaptive_scale_manifest.json" "$REFIT/chkpnt35000.pth" \
  "$REFIT/point_cloud/iteration_35000/point_cloud.ply" \
  "$REFIT/rgb_appearance_refit_freeze_audit.json" "$REFIT/results.json" \
  "$REFIT/per_view.json" "$OUTPUT_ROOT/rgb_refit_efficiency.json" <<'PY'
import hashlib, json, os, sys
from datetime import datetime, timezone
from pathlib import Path
out, scene, commit, *paths = sys.argv[1:]
def artifact(path):
    path = Path(path)
    return {
        "path": str(path.resolve()),
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
    }
names = (
    "locked_scsp_manifest", "rebuilt_scsp_manifest", "checkpoint", "ply",
    "freeze_audit", "results", "per_view", "efficiency",
)
value = {
    "schema": "uav-tgs-stage1-refit-reconstruction-v1",
    "status": "passed",
    "scene": scene,
    "code_commit": commit,
    "created_at_utc": datetime.now(timezone.utc).isoformat(),
    "artifacts": {name: artifact(path) for name, path in zip(names, paths)},
}
payload = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
value["payload_sha256"] = hashlib.sha256(payload).hexdigest()
target = Path(out)
temporary = target.with_name(target.name + f".tmp-{os.getpid()}")
temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")
os.replace(temporary, target)
PY
printf 'passed\n' > "$STATUS"
echo "$SCENE reconstructed Stage-1 anchor passed"
