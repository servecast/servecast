# In vLLM's simulator

vLLM's simulated execution (pull request 61506) runs vLLM's own scheduler and KV cache with no forward pass, and asks a
timing provider how long each step takes. ServeCast is such a provider. It prices each step from the LLM's
config.json and a calibration of the GPU, so the LLM needs no GPU run and no recording.

## Install

Simulated execution is in vLLM pull request 61506 (head `a772dcc`), not yet in a vLLM release. Without a GPU, vLLM's
CPU build runs it on an x86-64 Linux host. These commands follow vLLM's CPU installation guide, add the `bench` extra
that `vllm bench` needs, and were checked on Ubuntu 24.04.

```bash
sudo apt-get update -y && sudo apt-get install -y git curl gcc-12 g++-12 libnuma-dev libtcmalloc-minimal4
sudo update-alternatives --install /usr/bin/gcc gcc /usr/bin/gcc-12 10 --slave /usr/bin/g++ g++ /usr/bin/g++-12
curl -LsSf https://astral.sh/uv/install.sh | sh && source $HOME/.local/bin/env
git clone https://github.com/vllm-project/vllm.git vllm_source && cd vllm_source
git fetch origin pull/61506/head && git checkout FETCH_HEAD
uv venv --python 3.12 --seed --managed-python && source .venv/bin/activate
uv pip install -r requirements/build/cpu.txt --torch-backend cpu --index-strategy unsafe-best-match
uv pip install -r requirements/cpu.txt --torch-backend cpu --index-strategy unsafe-best-match
MAX_JOBS=8 VLLM_TARGET_DEVICE=cpu uv pip install ".[bench]" --no-build-isolation --torch-backend cpu --index-strategy unsafe-best-match
uv pip install servecast
export TRITON_CPU_BACKEND=1
```

`TRITON_CPU_BACKEND=1` runs the simulator's Triton kernels on the CPU, as the pull request's guide does. On a GPU host,
install vLLM from the branch with its `bench` extra, then ServeCast in the same environment.

## Simulate

`vllm bench sweep simulate` runs the files of a `vllm bench sweep serve` sweep without a GPU, here with ServeCast as
the timing model.

```bash
vllm bench sweep simulate \
    --serve-cmd "vllm serve Qwen/Qwen3-8B --max-num-seqs 256 --max-num-batched-tokens 2048 --kv-cache-memory-bytes 17179869184" \
    --bench-cmd "vllm bench serve --model Qwen/Qwen3-8B --dataset-name random --random-input-len 1024 --random-output-len 256 --num-prompts 400 --ignore-eos" \
    --bench-params rates.json \
    --simulation-config '{"timing": "servecast.vllm.TimingProvider"}' \
    -o results -e servecast
```

The scheduler limits and the KV cache are written out so that the simulated server matches the GPU's, since vLLM's
defaults differ on a CPU. Each run writes vLLM's `summary.json`, so `vllm bench sweep plot` draws it beside a real
sweep. The calibration is `a100_sxm_40gb/staircase` unless `timing_args` names another, a shipped one or a file.

```json
{"timing": "servecast.vllm.TimingProvider", "timing_args": {"calibration": "a100_sxm_40gb/staircase"}}
```

## Find the highest rate that meets an SLO

With `--slo`, the sweep searches for the highest request rate that meets every bound, the configuration search of the
pull request. With ServeCast as the timing model, the search needs no recording of the LLM.

```bash
vllm bench sweep simulate \
    --serve-cmd "vllm serve Qwen/Qwen3-8B --max-num-seqs 256 --max-num-batched-tokens 2048 --kv-cache-memory-bytes 17179869184" \
    --bench-cmd "vllm bench serve --model Qwen/Qwen3-8B --dataset-name random --random-input-len 1024 --random-output-len 256 --num-prompts 400 --ignore-eos" \
    --simulation-config '{"timing": "servecast.vllm.TimingProvider"}' \
    --slo p99_ttft_ms=500,mean_tpot_ms=30 \
    -o results -e servecast-slo
```

Each configuration's `result.json` holds the highest rate as `max_request_rate`.

## Reproduce the A100 experiment

ServeCast's repository holds, in `tools/vllm_sim/qwen3_8b_a100`, a real sweep of Qwen3-8B on an A100-SXM4-40GB, made
with `vllm bench sweep serve` with the SM clock locked at 1200 MHz. Its workload is the one of the pull request's
sensitivity table, 400 requests, random 1024/256, Poisson arrivals, at six loads. The step log recorded during the
sweep is a file of the v0.2.0 release. These commands simulate the sweep three times, with ServeCast, with vLLM's
`linear` fitted to the recording and with vLLM's `replay` of it, and compare each with the real runs.

```bash
git clone https://github.com/servecast/servecast.git && cd servecast/tools/vllm_sim/qwen3_8b_a100
curl -LO https://github.com/servecast/servecast/releases/download/v0.2.0/qwen3-8b-a100-locked1200-steps.jsonl.gz
sha256sum -c recording.sha256 && gunzip -k qwen3-8b-a100-locked1200-steps.jsonl.gz
python fit_linear.py qwen3-8b-a100-locked1200-steps.jsonl.gz > linear.json
export SERVE="vllm serve Qwen/Qwen3-8B --max-num-seqs 256 --max-num-batched-tokens 2048 --kv-cache-memory-bytes 17179869184"
export BENCH="vllm bench serve --model Qwen/Qwen3-8B --dataset-name random --random-input-len 1024 --random-output-len 256 --num-prompts 400 --ignore-eos"
vllm bench sweep simulate --serve-cmd "$SERVE" --bench-cmd "$BENCH" --bench-params results/locked1200/rates.json --frontend-latency-ms 9.775 -o rerun -e sim-servecast --simulation-config '{"timing": "servecast.vllm.TimingProvider"}'
vllm bench sweep simulate --serve-cmd "$SERVE" --bench-cmd "$BENCH" --bench-params results/locked1200/rates.json --frontend-latency-ms 9.775 -o rerun -e sim-linear --simulation-config "$(cat linear.json)"
vllm bench sweep simulate --serve-cmd "$SERVE" --bench-cmd "$BENCH" --bench-params results/locked1200/rates.json --frontend-latency-ms 9.775 -o rerun -e sim-replay --simulation-config '{"timing": "replay", "timing_args": {"path": "qwen3-8b-a100-locked1200-steps.jsonl"}}'
python score.py rerun
```

`fit_linear.py` writes the same fit that `linear.json` already holds. The frontend latency, 9.775 ms, follows the pull
request's rule, the real minus the simulated median TTFT at the lowest load, simulated by replay without it.
`python score.py` prints the committed runs, and `--markdown` prints the table for a GitHub comment.

## What it covers

- The A100-SXM4-40GB, calibrated with its SM clock locked at 1200 MHz.
- One GPU, with no tensor, pipeline or data parallelism, and no speculative decoding.
- Dense decoder-only LLMs with 16-bit weights.
- The device time of each step. The host time is 0, as in vLLM's `linear` provider without a host-time model.
- Another GPU needs its own calibration, and the code that measures one is not in this release.
