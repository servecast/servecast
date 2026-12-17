#!/usr/bin/env bash
# Qwen3-8B on an A100-SXM4-40GB, scored the way vLLM pull request 61506 scores a timing model (README.md here).
# Each subcommand runs one vLLM command with this experiment's files; this script computes nothing else.
#
#   bash tools/vllm_sim/qwen3_8b_a100/run.sh install               # GPU host: vLLM from the PR, and ServeCast, in $VENV
#   bash tools/vllm_sim/qwen3_8b_a100/run.sh preflight             # GPU host: every check before the first run
#   bash tools/vllm_sim/qwen3_8b_a100/run.sh saturation            # real GPU: all 400 requests at once
#   bash tools/vllm_sim/qwen3_8b_a100/run.sh rates <req/s>         # rates.json from the saturated request throughput
#   bash tools/vllm_sim/qwen3_8b_a100/run.sh sweep                 # real GPU: the six rates, steps recorded
#   bash tools/vllm_sim/qwen3_8b_a100/run.sh simulate servecast    # no GPU: ServeCast's timing provider
#   bash tools/vllm_sim/qwen3_8b_a100/run.sh simulate linear       # no GPU: vLLM's linear provider, linear.json
#   bash tools/vllm_sim/qwen3_8b_a100/run.sh simulate replay       # no GPU: replay of the recorded steps
#
# Environment:
#   CLOCK=locked1200|default  the real sweep a run belongs to; its files live in $OUT/$CLOCK (required)
#   OUT=<dir>                 where results go (default: results/ beside this script)
#   KV_BYTES=<n>              the KV cache in bytes, the same for the real and the simulated server (default 16 GiB)
#   FRONTEND_MS=<ms>          simulate: --frontend-latency-ms (default 0; the experiment's arms used 9.775)
#   CALIBRATION=<name>        simulate servecast: the calibration (default a100_sxm_40gb/staircase); another one
#                             is added to the arm's name
#   SERVECAST_SPEC=<spec>     install: what pip installs as ServeCast (default servecast, from PyPI)
#   VENV=<dir>, VLLM_SRC=<dir>  install: the environment and the vLLM checkout (default: in $HOME)
#   DRY_RUN=1                 print the commands and start nothing (vLLM's --dry-run for the sweeps)
# Rerun on an existing experiment, a subcommand passes --resume, so vLLM runs only what is missing; install, rerun,
# skips what is already in place.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODEL="Qwen/Qwen3-8B"
CALIBRATION="${CALIBRATION:-a100_sxm_40gb/staircase}"   # the plug-in's default; the 12-03 arms used a100_sxm_40gb/c62ebe75
VLLM_REPO="https://github.com/lucifer1004/vllm.git"
VLLM_COMMIT="a772dcc2fc59a838d5ec3f3f56b9588aa0929d98"
# vLLM publishes no CUDA build of the main commit the PR merged (2b85d9cb). The nearest one, 3 commits older, exists
# for CUDA 13 only, and between the two no compiled source moved, only pyproject.toml's typos-checker exclude list
# (checked on GitHub and wheels.vllm.ai, 2026-12-03); naming the commit skips setup.py's own check, which that list
# would fail
WHEEL_COMMIT="f98ae6a9fd2c73a2f80dd9fe4c534676f689394d"
WHEEL_VARIANT="cu130"
VENV="${VENV:-$HOME/venv-pr61506}"
VLLM_SRC="${VLLM_SRC:-$HOME/vllm-pr61506}"
# vLLM's own defaults for `vllm serve` on an A100 (vllm/engine/arg_utils.py:2993-3000 at a772dcc), written out because
# a CPU's are 128 sequences (:3023-3031) and the simulated server has to match the real one
# and the KV cache given to both servers alike, so that they hold the same tokens by construction. 16 GiB is 116,508
# tokens of Qwen3-8B (147,456 bytes each) and fits beside its 16.4 GB of weights on the 40 GB card
KV_BYTES="${KV_BYTES:-17179869184}"
[[ "$KV_BYTES" =~ ^[0-9]+$ ]] || { echo "run.sh: KV_BYTES must be a number of bytes" >&2; exit 2; }
SERVE="vllm serve $MODEL --max-num-seqs 256 --max-num-batched-tokens 2048 --kv-cache-memory-bytes $KV_BYTES"
BENCH="vllm bench serve --model $MODEL --dataset-name random --random-input-len 1024 --random-output-len 256"
BENCH="$BENCH --num-prompts 400 --ignore-eos"
# the loads of pull request 61506's sensitivity table, as fractions of the saturated throughput
LOADS="0.3 0.6 0.8 0.9 0.96 1.0"

die() { echo "run.sh: $*" >&2; exit 2; }
usage() { awk 'NR > 1 && /^#/ { sub(/^# ?/, ""); print; next } NR > 1 { exit }' "${BASH_SOURCE[0]}"; }
# a command, or with DRY_RUN=1 only its printout
run() { if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "+ $*"; else "$@"; fi; }
# the environment `install` built comes first, when there is one
if [[ -x "$VENV/bin/vllm" ]]; then PATH="$VENV/bin:$PATH"; fi

need_clock() {
    case "${CLOCK:-}" in
        locked1200|default) ;;
        *) die "set CLOCK=locked1200 or CLOCK=default, the real sweep this run belongs to" ;;
    esac
    DIR="${OUT:-$HERE/results}/$CLOCK"
    mkdir -p "$DIR"
}

need_vllm() {
    command -v vllm >/dev/null || die "vllm is not on PATH: install the branch of pull request 61506 (README.md)"
}

# one vLLM sweep, with --dry-run when DRY_RUN=1 and --resume when the experiment already exists
sweep() {  # sweep <serve|simulate> <experiment name> <vLLM arguments...>
    local kind="$1" name="$2"
    shift 2
    local extra=()
    if [[ "${DRY_RUN:-0}" == 1 ]]; then extra+=(--dry-run); fi
    if [[ -d "$DIR/$name" ]]; then extra+=(--resume); fi
    vllm bench sweep "$kind" -o "$DIR" -e "$name" "$@" ${extra[@]+"${extra[@]}"}
}

cmd_install() {
    if [[ "${DRY_RUN:-0}" != 1 ]]; then
        [[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] || die "install runs on the Linux x86-64 GPU host"
        command -v nvidia-smi >/dev/null || die "no nvidia-smi: install runs on the GPU host"
        command -v git >/dev/null || die "git is missing"
        command -v uv >/dev/null || die "uv is missing: python3 -m pip install --user uv"
    fi
    local spec="${SERVECAST_SPEC:-servecast}"
    if [[ "$(git -C "$VLLM_SRC" rev-parse HEAD 2>/dev/null)" != "$VLLM_COMMIT" ]]; then
        [[ -d "$VLLM_SRC/.git" ]] || run git init -q "$VLLM_SRC"
        git -C "$VLLM_SRC" remote get-url origin >/dev/null 2>&1 || run git -C "$VLLM_SRC" remote add origin "$VLLM_REPO"
        run git -C "$VLLM_SRC" fetch -q --depth 1 origin "$VLLM_COMMIT"
        run git -C "$VLLM_SRC" checkout -q FETCH_HEAD
    fi
    [[ -x "$VENV/bin/python" ]] || run uv venv -q --python 3.12 "$VENV"
    # [bench] is vLLM's own extra for `vllm bench` (pandas, matplotlib, seaborn, datasets, scipy, plotly); without it
    # `vllm bench sweep` runs the benchmarks and then fails writing its summary (it did on the GPU host, 2026-12-03)
    run env VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT="$WHEEL_COMMIT" \
        VLLM_PRECOMPILED_WHEEL_VARIANT="$WHEEL_VARIANT" \
        uv pip install --python "$VENV/bin/python" --torch-backend "$WHEEL_VARIANT" --editable "$VLLM_SRC[bench]"
    run uv pip install --python "$VENV/bin/python" "$spec"
    run uv pip check --python "$VENV/bin/python"
}

# one line per check, and exit 1 if any failed
cmd_preflight() {
    local failed=0
    check() {  # check <what> <command...>
        local what="$1"
        shift
        if out="$("$@" 2>&1)"; then printf '  ok    %-34s %s\n' "$what" "${out%%$'\n'*}"
        else printf '  FAIL  %-34s %s\n' "$what" "${out%%$'\n'*}"; failed=1; fi
    }
    py="$VENV/bin/python"
    check "Linux on x86-64" bash -c '[[ "$(uname -s)/$(uname -m)" == Linux/x86_64 ]] && echo "$(uname -sm)"'
    check "one A100-SXM4-40GB" bash -c 'n=$(nvidia-smi --query-gpu=name --format=csv,noheader); echo "$n"; [[ "$n" == *"A100-SXM4-40GB"* ]] && (( $(wc -l <<< "$n") == 1 ))'
    check "driver for CUDA 13 (the cu130 build)" bash -c 'v=$(nvidia-smi | grep -o "CUDA Version: [0-9.]*"); echo "$v"; [[ "${v##*: }" == 1[3-9]* ]]'
    check "vLLM from the PR at a772dcc" "$py" -c 'import vllm; v = vllm.__version__; print(v); assert "a772dcc" in v'
    check "vLLM's bench extra (vllm bench sweep)" "$py" -c 'import pandas, matplotlib, seaborn, datasets, plotly; print("pandas", pandas.__version__)'
    check "torch sees the GPU" "$py" -c 'import torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.is_available()'
    check "ServeCast's provider importable" "$py" -c 'import servecast.vllm as s; print(s.__file__)'
    check "40 GiB free for weights and results" bash -c 'k=$(df -Pk "$HOME" | awk "NR==2 {print \$4}"); echo "$((k / 1048576)) GiB free"; (( k > 40 * 1048576 ))'
    check "SM clock now (MHz)" nvidia-smi --query-gpu=clocks.sm,clocks.max.sm --format=csv,noheader
    return "$failed"
}

cmd_saturation() {
    need_clock
    need_vllm
    sweep serve saturation --serve-cmd "$SERVE" --bench-cmd "$BENCH" \
        --bench-params "$HERE/saturation.json" --num-runs 1 --server-ready-timeout 1800
}

cmd_rates() {  # rates <saturated request throughput in req/s>
    need_clock
    local x="${1:-}" out="$DIR/rates.json"
    [[ "$x" =~ ^[0-9]+(\.[0-9]+)?$ ]] \
        || die "rates needs the saturated request throughput in req/s, read from the saturation run's summary"
    [[ ! -e "$out" ]] || die "$out exists; it fixes the sweep's rates, so remove it by hand to change them"
    # the C locale, or a locale with a decimal comma reads 0.3 as 0 and writes 0,3 (it did, in testing)
    LC_ALL=C awk -v x="$x" -v loads="$LOADS" 'BEGIN {
        n = split(loads, f, " ")
        printf "["
        for (i = 1; i <= n; i++)
            printf "%s\n    {\"_benchmark_name\": \"load-%s\", \"request_rate\": %.4f}", (i > 1 ? "," : ""), f[i], f[i] * x
        print "\n]"
    }' > "$out"
    cat "$out"
}

cmd_sweep() {
    need_clock
    need_vllm
    [[ -f "$DIR/rates.json" ]] || die "$DIR/rates.json is missing: run 'saturation', then 'rates <req/s>'"
    local record="{\"record_step_timing\": true, \"log_path\": \"$DIR/steps.jsonl\"}"
    sweep serve sweep --serve-cmd "$SERVE --simulation-config '$record'" --bench-cmd "$BENCH" \
        --bench-params "$DIR/rates.json" --server-ready-timeout 1800
}

cmd_simulate() {  # simulate <servecast|linear|replay>
    need_clock
    need_vllm
    local provider="${1:-}" fe="${FRONTEND_MS:-0}" config name
    [[ -f "$DIR/rates.json" ]] || die "$DIR/rates.json is missing: the simulated sweep takes the real sweep's rates"
    case "$provider" in
        servecast)
            python3 -c 'import servecast.vllm' 2>/dev/null \
                || die "servecast is not importable next to vllm: install it in the same environment"
            config="{\"timing\": \"servecast.vllm.TimingProvider\", \"timing_args\": {\"calibration\": \"$CALIBRATION\"}}"
            ;;
        linear)
            [[ -f "$HERE/linear.json" ]] || die "$HERE/linear.json is missing: fit_linear.py writes it"
            config="$(cat "$HERE/linear.json")"
            ;;
        replay)
            [[ -f "$DIR/steps.jsonl" || "${DRY_RUN:-0}" == 1 ]] \
                || die "$DIR/steps.jsonl is missing: 'sweep' writes it on the GPU"
            config="{\"timing\": \"replay\", \"timing_args\": {\"path\": \"$DIR/steps.jsonl\"}}"
            ;;
        *) die "simulate takes servecast, linear or replay" ;;
    esac
    # the arm names score.py reads: sim-servecast, sim-linear, sim-replay, and replay without the frontend time
    name="sim-$provider"
    if [[ "$provider" == servecast && "$CALIBRATION" != a100_sxm_40gb/staircase ]]; then
        name="$name-${CALIBRATION##*/}"
    fi
    if [[ "$provider" == replay && "$fe" == 0 ]]; then name="sim-replay-no-frontend"; fi
    sweep simulate "$name" --serve-cmd "$SERVE" --bench-cmd "$BENCH" \
        --bench-params "$DIR/rates.json" --simulation-config "$config" --frontend-latency-ms "$fe"
}

case "${1:-}" in
    install) shift; cmd_install "$@" ;;
    preflight) shift; cmd_preflight "$@" ;;
    saturation) shift; cmd_saturation "$@" ;;
    rates) shift; cmd_rates "$@" ;;
    sweep) shift; cmd_sweep "$@" ;;
    simulate) shift; cmd_simulate "$@" ;;
    -h|--help|help) usage ;;
    "") usage; exit 2 ;;
    *) die "unknown subcommand '$1' (run with --help)" ;;
esac
