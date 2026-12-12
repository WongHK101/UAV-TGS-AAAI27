#!/usr/bin/env bash
set -Eeuo pipefail

if [[ ! "${OMP_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then export OMP_NUM_THREADS=16; fi
if [[ ! "${MKL_NUM_THREADS:-}" =~ ^[1-9][0-9]*$ ]]; then export MKL_NUM_THREADS=16; fi

if [[ $# -ne 3 ]]; then
  echo "usage: $0 Scene smoke|formal|evaluate rgb_3dgs_unfrozen_t_3dgs|rgb_3dgs_stage1_unfrozen_t_3dgs" >&2
  exit 2
fi

SCENE="$1"
STAGE="$2"
METHOD="$3"
ROOT="${UAV_TGS_ROOT:-$(pwd)}"
CODE="$ROOT/code"
PY="$ROOT/environments/uav-tgs/bin/python"
EXPERIMENT_ID=aaai27_hold8_v2_native_incremental_ablation
PROTOCOL_ID=uav-tgs-aaai27-hold8-v2-incremental-ablation-v1
RESOLUTION=-1

case "$SCENE" in
  Building) TOTAL=614; TRAIN=537; TEST=77 ;;
  InternalRoad) TOTAL=559; TRAIN=489; TEST=70 ;;
  PVpanel) TOTAL=289; TRAIN=252; TEST=37 ;;
  TransmissionTower) TOTAL=673; TRAIN=588; TEST=85 ;;
  Urban20K) TOTAL=748; TRAIN=654; TEST=94 ;;
  Orchard) TOTAL=588; TRAIN=514; TEST=74 ;;
  *) echo "unsupported representative scene: $SCENE" >&2; exit 2 ;;
esac
case "$STAGE" in smoke|formal|evaluate) ;; *) echo "unsupported stage: $STAGE" >&2; exit 2 ;; esac
case "$METHOD" in
  rgb_3dgs_unfrozen_t_3dgs) ANCHOR_MODE=no_stage1 ;;
  rgb_3dgs_stage1_unfrozen_t_3dgs) ANCHOR_MODE=stage1 ;;
  *) echo "unsupported method: $METHOD" >&2; exit 2 ;;
esac

DERIVED="$ROOT/derived/aaai27_hold8_v2/$SCENE"
THERMAL="$DERIVED/thermal_benchmark"
RUNTIME="$DERIVED/runtime_lists"
if [[ "$STAGE" == smoke ]]; then
  EXP="$ROOT/experiments/${EXPERIMENT_ID}_smoke/$SCENE"
  ITERATIONS=200
  DENSIFY_FROM=20
  DENSIFY_UNTIL=180
  DENSIFY_INTERVAL=20
  OPACITY_RESET=100
else
  EXP="$ROOT/experiments/$EXPERIMENT_ID/$SCENE"
  ITERATIONS=30000
  DENSIFY_FROM=500
  DENSIFY_UNTIL=15000
  DENSIFY_INTERVAL=100
  OPACITY_RESET=3000
fi
METHOD_ROOT="$EXP/$METHOD"
MODEL="$METHOD_ROOT/model"
ANCHOR_BINDING="$METHOD_ROOT/anchor_binding.json"
LOG_ROOT="$ROOT/logs/experiments/$(basename "$(dirname "$EXP")")/$SCENE/$METHOD"
STATUS="$METHOD_ROOT/STATUS"

sha() { sha256sum "$1" | awk '{print $1}'; }
require_file() { [[ -f "$1" ]] || { echo "missing required file: $1" >&2; exit 1; }; }
require_clean_code() {
  test -x "$PY"
  test -z "$(git -C "$CODE" status --porcelain=v1 --untracked-files=all)"
}

binding_value() {
  "$PY" - "$ANCHOR_BINDING" "$1" <<'PY'
import json,sys
path,key=sys.argv[1:]
value=json.load(open(path,encoding="utf-8"))
for part in key.split("."):
    value=value[part]
print(value)
PY
}

write_endpoint_receipt() {
  "$PY" - "$METHOD_ROOT/endpoint.json" "$SCENE" "$METHOD" "$PROTOCOL_ID" \
    "$(git -C "$CODE" rev-parse HEAD)" "$ITERATIONS" "$ANCHOR_BINDING" \
    "$MODEL/chkpnt${ITERATIONS}.pth" \
    "$MODEL/point_cloud/iteration_${ITERATIONS}/point_cloud.ply" \
    "$MODEL/results.json" "$MODEL/per_view.json" \
    "$METHOD_ROOT/train_efficiency.json" "$METHOD_ROOT/render_efficiency.json" <<'PY'
import hashlib,json,os,sys
from datetime import datetime,timezone
from pathlib import Path
(
    output,scene,method,protocol,commit,iteration,binding,checkpoint,ply,
    results,per_view,train_eff,render_eff
)=sys.argv[1:]
def artifact(path):
    path=Path(path)
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    return {"path":str(path.resolve()),"sha256":digest,"size_bytes":path.stat().st_size}
value={
    "schema":"uav-tgs-aaai27-incremental-ablation-endpoint-v1",
    "status":"passed",
    "scene":scene,
    "method":method,
    "protocol_id":protocol,
    "code_commit":commit,
    "thermal_endpoint_iteration":int(iteration),
    "created_at_utc":datetime.now(timezone.utc).isoformat(),
    "artifacts":{
        "anchor_binding":artifact(binding),
        "checkpoint":artifact(checkpoint),
        "ply":artifact(ply),
        "results":artifact(results),
        "per_view":artifact(per_view),
        "train_efficiency":artifact(train_eff),
        "render_efficiency":artifact(render_eff),
    },
}
payload=json.dumps(value,sort_keys=True,separators=(",",":")).encode()
value["payload_sha256"]=hashlib.sha256(payload).hexdigest()
target=Path(output);target.parent.mkdir(parents=True,exist_ok=True)
temporary=target.with_name(target.name+f".tmp-{os.getpid()}")
temporary.write_text(json.dumps(value,indent=2,sort_keys=True)+"\n",encoding="utf-8")
os.replace(temporary,target)
PY
}

write_failure() {
  local rc="$1" line="$2"
  set +e
  mkdir -p "$METHOD_ROOT"
  printf 'failed\n' > "$STATUS"
  "$PY" - "$METHOD_ROOT/failure.json" "$rc" "$line" "$SCENE" "$METHOD" "$STAGE" <<'PY'
import json,sys
from datetime import datetime,timezone
from pathlib import Path
out,rc,line,scene,method,stage=sys.argv[1:]
value={"schema":"uav-tgs-aaai27-incremental-ablation-failure-v1",
       "status":"failed","scene":scene,"method":method,"stage":stage,
       "exit_code":int(rc),"shell_line":int(line),
       "created_at_utc":datetime.now(timezone.utc).isoformat()}
Path(out).write_text(json.dumps(value,indent=2,sort_keys=True)+"\n",encoding="utf-8")
PY
}
trap 'rc=$?; line=$LINENO; write_failure "$rc" "$line"; exit "$rc"' ERR

preflight() {
  require_clean_code
  require_file "$RUNTIME/thermal_train_list.txt"
  require_file "$RUNTIME/thermal_test_list.txt"
  require_file "$THERMAL/sparse/0/cameras.bin"
  require_file "$THERMAL/sparse/0/images.bin"
  require_file "$THERMAL/sparse/0/points3D.bin"
  test "$(wc -l < "$RUNTIME/thermal_train_list.txt")" -eq "$TRAIN"
  test "$(wc -l < "$RUNTIME/thermal_test_list.txt")" -eq "$TEST"
  local resolver_extra=()
  if [[ "$ANCHOR_MODE" == stage1 ]]; then
    local formal_refit reconstructed
    formal_refit="$ROOT/experiments/aaai27_hold8_v2_native/$SCENE/methods/scsp_refit_f3/rgb_refit"
    reconstructed="$EXP/_stage1_reconstructed"
    if [[ ! -f "$formal_refit/chkpnt35000.pth" \
          || ! -f "$formal_refit/point_cloud/iteration_35000/point_cloud.ply" \
          || ! -f "$formal_refit/results.json" \
          || ! -f "$formal_refit/per_view.json" ]]; then
      "$CODE/tools/aaai27_hold8/rebuild_stage1_refit_anchor.sh" \
        "$SCENE" "$reconstructed"
      resolver_extra=(
        --stage1-model-override "$reconstructed/rgb_refit"
        --stage1-reconstruction-receipt "$reconstructed/reconstruction_receipt.json"
      )
    fi
  fi
  "$PY" "$CODE/tools/aaai27_hold8/resolve_incremental_ablation_anchor.py" \
    --root "$ROOT" --scene "$SCENE" --mode "$ANCHOR_MODE" \
    "${resolver_extra[@]}" --output "$ANCHOR_BINDING"
  require_file "$(binding_value artifacts.checkpoint.path)"
  require_file "$(binding_value artifacts.ply.path)"
}

render_and_measure() {
  local train_list="$RUNTIME/thermal_train_list.txt"
  local test_list="$RUNTIME/thermal_test_list.txt"
  local train_sha test_sha
  train_sha="$(sha "$train_list")"; test_sha="$(sha "$test_list")"
  cd "$CODE"
  "$PY" render.py -s "$THERMAL" --images images -m "$MODEL" -r 1 --eval \
    --train_list "$train_list" --test_list "$test_list" \
    --train_list_sha256 "$train_sha" --test_list_sha256 "$test_sha" \
    --iteration "$ITERATIONS" --skip_train --save_by_image_name \
    --benchmark_efficiency --benchmark_warmup_views 10 --benchmark_repeats 3 \
    --benchmark_output "$METHOD_ROOT/render_efficiency.json" \
    2>&1 | tee "$LOG_ROOT/render.log"
  "$PY" metrics.py -m "$MODEL" 2>&1 | tee "$LOG_ROOT/metrics.log"
}

run_training() {
  if [[ -f "$STATUS" ]]; then
    test "$(tr -d '\r\n' < "$STATUS")" = passed
    echo "$SCENE/$METHOD/$STAGE already passed"
    return
  fi
  test ! -e "$METHOD_ROOT"
  mkdir -p "$METHOD_ROOT" "$LOG_ROOT"
  preflight
  local train_list="$RUNTIME/thermal_train_list.txt"
  local test_list="$RUNTIME/thermal_test_list.txt"
  local train_sha test_sha checkpoint
  train_sha="$(sha "$train_list")"; test_sha="$(sha "$test_list")"
  checkpoint="$(binding_value artifacts.checkpoint.path)"
  local common=(
    -s "$THERMAL" --images images -r "$RESOLUTION" -m "$MODEL"
    --train_list "$train_list" --test_list "$test_list"
    --train_list_sha256 "$train_sha" --test_list_sha256 "$test_sha"
    --iterations "$ITERATIONS" --checkpoint_iterations "$ITERATIONS"
    --save_iterations "$ITERATIONS" --test_iterations "$ITERATIONS"
    --position_lr_init 0.00016 --position_lr_final 0.0000016
    --position_lr_delay_mult 0.01 --position_lr_max_steps 30000
    --feature_lr 0.0025 --opacity_lr 0.025 --scaling_lr 0.005 --rotation_lr 0.001
    --lambda_dssim 0.2 --densify_from_iter "$DENSIFY_FROM"
    --densify_until_iter "$DENSIFY_UNTIL" --densification_interval "$DENSIFY_INTERVAL"
    --densify_grad_threshold 0.0002 --opacity_reset_interval "$OPACITY_RESET"
    --percent_dense 0.01 --temperature_loss_mode none --eval --disable_viewer
    --artifact_save_semantics aligned --benchmark_efficiency
    --efficiency_output "$METHOD_ROOT/train_efficiency.json"
    --efficiency_stage thermal_vanilla
  )
  cd "$CODE"
  "$PY" train.py "${common[@]}" --start_checkpoint "$checkpoint" \
    --checkpoint_restart_mode vanilla_full --thermal_optimizer_state fresh \
    2>&1 | tee "$LOG_ROOT/train.log"
  render_and_measure
  require_file "$MODEL/chkpnt${ITERATIONS}.pth"
  require_file "$MODEL/point_cloud/iteration_${ITERATIONS}/point_cloud.ply"
  require_file "$MODEL/results.json"
  require_file "$MODEL/per_view.json"
  write_endpoint_receipt
  printf 'passed\n' > "$STATUS"
  trap - ERR
  echo "$SCENE/$METHOD/$STAGE training passed"
}

case "$STAGE" in
  smoke|formal) run_training ;;
  evaluate)
    export UAV_TGS_ABLATION_EXPERIMENT="$EXPERIMENT_ID"
    exec "$CODE/tools/aaai27_hold8/evaluate_vanilla_ablation_method.sh" \
      "$SCENE" "$METHOD"
    ;;
esac
