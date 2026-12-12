#!/usr/bin/env bash
set -Eeuo pipefail

# Formal native-resolution internal runner. The underlying Hold-8 runner also
# defaults to native resolution; this wrapper locks the experiment identifier
# and resolution explicitly for paper reproduction.
export UAV_TGS_EXPERIMENT_ID=aaai27_hold8_v2_native
export UAV_TGS_TRAIN_RESOLUTION=-1
export UAV_TGS_APPEARANCE_RESOLUTION=-1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec "$SCRIPT_DIR/run_phase1_internal_scene.sh" "$@"
