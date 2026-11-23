#!/usr/bin/env bash
set -euo pipefail

if (( $# != 2 )); then
    echo "Usage: $0 {stt|dt|at|dt-extra} COLLECTION_ROOT" >&2
    exit 2
fi

profile=$1
output_root=$(realpath -m -- "$2")
case "$profile" in
    stt|dt|at)
        task=$profile
        seed=2
        backoff_distance=1.40
        ;;
    dt-extra)
        task=dt
        seed=100
        backoff_distance=1.35
        ;;
    *)
        echo "Unknown collection profile: $profile" >&2
        exit 2
        ;;
esac

cd "$(dirname -- "${BASH_SOURCE[0]}")"
python_bin=${PYTHON_BIN:-python}
gpu_id=${GPU_ID:-0}
dataset="data/datasets/track/${task^^}/train/train.json.gz"
config="habitat-lab/habitat/config/benchmark/nav/track/track_train_${task}.yaml"
save_path="$output_root/$profile/seed_$seed"
split_size=5

episode_count=$("$python_bin" - "$dataset" <<'PY'
import gzip
import json
import sys

with gzip.open(sys.argv[1], "rt") as handle:
    print(len(json.load(handle)["episodes"]))
PY
)
split_count=$(( (episode_count + split_size - 1) / split_size ))
start=${START_SPLIT:-0}
end=${END_SPLIT:-$split_count}
if [[ ! $start =~ ^(0|[1-9][0-9]*)$ || ! $end =~ ^(0|[1-9][0-9]*)$ ]] ||
    (( start >= end || end > split_count )); then
    echo "Expected 0 <= START_SPLIT < END_SPLIT <= $split_count." >&2
    exit 2
fi

export PYTHONPATH="$PWD/habitat-lab:$PWD${PYTHONPATH:+:$PYTHONPATH}"
mkdir -p "$save_path"
for (( split=start; split<end; split++ )); do
    echo "$profile seed=$seed split=$split/$split_count GPU=$gpu_id"
    "$python_bin" run.py \
        --run-type eval \
        --exp-config "$config" \
        --split-id "$split" --split-num "$split_count" \
        --episodes-per-split "$split_size" --full-coverage-splits \
        --save-path "$save_path" \
        habitat.task.actions.agent_1_oracle_follow_action.follow_distance=1.2 \
        habitat.task.actions.agent_1_oracle_follow_action.slow_down_radius=2.0 \
        habitat.task.actions.agent_1_oracle_follow_action.backoff_distance="$backoff_distance" \
        habitat.simulator.seed="$seed" \
        habitat.simulator.habitat_sim_v0.gpu_device_id="$gpu_id" \
        habitat/dataset/track="track-train-$task"
done
