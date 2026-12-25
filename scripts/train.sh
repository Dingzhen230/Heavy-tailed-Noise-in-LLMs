#!/usr/bin/env bash
set -euo pipefail

usage() {
    echo "Usage: bash scripts/train.sh [--dry-run|--check|--run] [all|adamw|nsgd|signum|lion|muon|muonlight]"
    echo "       bash scripts/noise.sh [--dry-run|--check|--run] RUN_DIR [all|adamw|nsgd|signum|lion|muon|muonlight]"
}

launch() {
    local opt=$1 lr=$2 clip=$3 wd=$4
    shift 4
    [[ "$optimizer" == all || "$optimizer" == "$opt" ]] || return 0
    local -a cmd=(
        "$launcher" --standalone --nproc_per_node="$workers" src/main.py
        "${common[@]}" --opt "$opt" --lr "$lr" --grad_clip "$clip" --weight_decay "$wd" "$@"
    )
    if [[ "$mode" == --dry-run ]]; then
        printf '%q ' "${cmd[@]}"
        printf '\n'
    elif [[ "$mode" == --run ]]; then
        "${cmd[@]}"
    fi
}

main() {
    local task=$1 mode=${2:---dry-run}
    shift
    if (( $# )); then shift; fi
    case "$mode" in
        -h|--help) usage; return 0 ;;
        --dry-run|--check|--run) ;;
        *) usage >&2; return 2 ;;
    esac

    local results=${RESULTS_DIR:-./results} run_dir=${RUN_DIR:-}
    if [[ "$task" == noise ]]; then
        if (( $# )); then run_dir=$1; shift; fi
        if [[ -z "$run_dir" ]]; then
            [[ "$mode" == --dry-run ]] || { usage >&2; return 2; }
            run_dir="$results/run-XXXXXXXX"
        fi
    fi
    local optimizer=${1:-all}
    if (( $# > 1 )); then usage >&2; return 2; fi
    case "$optimizer" in
        all|adamw|nsgd|signum|lion|muon|muonlight) ;;
        *) usage >&2; return 2 ;;
    esac
    local -a schedule
    case "${SCHEDULER:-wsd}" in
        wsd) schedule=(--scheduler wsd --wsd_fract_decay 0.1 --decay_type linear --wsd_final_lr_scale 0) ;;
        cos) schedule=(--scheduler cos --final_div_factor 1) ;;
        *) echo "SCHEDULER must be wsd or cos" >&2; return 2 ;;
    esac

    cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
    local datasets=${DATASETS_DIR:-./datasets} launcher=${TORCHRUN:-torchrun} workers=${NPROC_PER_NODE:-4}
    if [[ "$mode" != --dry-run ]]; then
        command -v "$launcher" >/dev/null || { echo "Missing launcher: $launcher" >&2; return 1; }
        local file
        for file in src/main.py "$datasets/c4/train.bin" "$datasets/c4/val.bin"; do
            [[ -f "$file" && -r "$file" && -s "$file" ]] || { echo "Missing or unreadable: $file" >&2; return 1; }
        done
        if [[ "$task" == noise ]]; then
            [[ -d "$run_dir/nanoGPT-124m" ]] || { echo "Missing training run: $run_dir" >&2; return 1; }
        fi
        if [[ "$mode" == --run && "$task" == train && -z "$run_dir" ]]; then
            mkdir -p "$results"
            run_dir=$(mktemp -d "$results/run-XXXXXXXX")
        fi
    fi
    run_dir=${run_dir:-$results/run-XXXXXXXX}
    if [[ "$mode" == --run ]]; then printf 'RUN_DIR=%q\n' "$run_dir"; fi

    local -a common=(
        --config_format base --mode "$task" --distributed_backend nccl
        --experiment_name nanoGPT-124m --results_base_folder "$run_dir"
        --dataset c4 --datasets_dir "$datasets" --seed 42 --data_seed 42
        --model base --n_layer 12 --n_head 12 --n_embd 768 --vocab_size 50304
        --batch_size 128 --acc_steps 4 --sequence_length 512 --dtype bfloat16
        --iterations 10000 --warmup_steps 1000 "${schedule[@]}"
        --dropout 0.0 --log_interval 50 --eval_interval 100 --eval_batches 64
        --latest_ckpt_interval 1000 --checkpoint_steps 0 2500 4000 5000 7500 10000
    )
    if [[ "$task" == train ]]; then
        common+=(--compile)
    else
        common+=(--layer_type "${LAYER_TYPE:-attention}" --sample_itr "${SAMPLE_ITR:-100}")
        common+=(--calibration_samples "${CALIBRATION_SAMPLES:-2048}")
        if [[ -n "${NOISE_P:-}" ]]; then common+=(--noise_p "$NOISE_P"); fi
        if [[ -n "${NOISE_STEPS:-}" ]]; then
            local -a steps
            read -r -a steps <<< "$NOISE_STEPS"
            common+=(--noise_steps "${steps[@]}")
        fi
    fi
    if [[ "${USE_WANDB:-0}" == 1 ]]; then common+=(--wandb); fi

    launch adamw     1e-3 0.5 0.1 --beta1 0.9 --beta2 0.999
    launch nsgd      1e-3 0.5 0.1 --momentum 0.9
    launch signum    1e-3 0.5 0.1 --momentum 0.9
    launch lion      1e-3 0.5 0.1 --beta1 0.92 --beta2 0.95
    launch muon      2e-3 1.0 0.0 --beta1 0.9 --beta2 0.99 --momentum 0.95 --muon_ns_steps 5 --nesterov False
    launch muonlight 2e-3 0.5 0.1 --beta1 0.9 --beta2 0.99 --momentum 0.95 --muon_ns_steps 5 --nesterov True
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    main train "$@"
fi
