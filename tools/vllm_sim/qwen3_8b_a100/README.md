# Qwen3-8B on an A100-SXM4-40GB, scored the way vLLM pull request 61506 scores a timing model

The real sweep ran on a rented A100-SXM4-40GB on 2026-12-03, with the SM clock locked at 1200 MHz, the clock the A100
calibration was made at. Its workload is the one of the pull request's sensitivity table, 400 requests, random
1024/256, Poisson arrivals, at 0.3, 0.6, 0.8, 0.9, 0.96 and 1.0 times the saturated throughput. The same files were then
simulated three times with `vllm bench sweep simulate`, with ServeCast, with vLLM's `linear` fitted to the step log
recorded during the sweep, and with vLLM's `replay` of that log.

```bash
python score.py
```

The scorer prints each simulated sweep against the real one, and `python score.py --markdown` prints the table for a
GitHub comment. The guide [vLLM timing provider](../../../docs/guides/vllm.md) gives the commands that rerun the three
simulations from the release's recording.

## What is here

- `results/locked1200/sweep`, the real sweep, three runs at each load, and `results/locked1200/saturation`, the run with
  every request sent at once, whose throughput set the loads in `rates.json`.
- `results/locked1200/sim-servecast`, `sim-linear` and `sim-replay`, the simulated sweeps, each with a frontend latency
  of 9.775 ms, and `sim-replay-no-frontend`, replay without it, from which that latency comes.
- `linear.json`, vLLM's `linear` provider fitted to the recording by `fit_linear.py`.
- `recording.sha256`, the checksum of the recording, `qwen3-8b-a100-locked1200-steps.jsonl.gz`, a file of the v0.2.0
  release.
- `run.sh`, the commands of the real sweep on the GPU host, and of the simulated ones.

vLLM's date stamps in these files are cut to the day, since the repository's privacy check refuses run timestamps.

## The LLM and the load

Qwen3-8B is the model of the pull request's validation and of the sweep example in `docs/benchmarking/sweeps.md`. It is
none of the 11 synthetic models the A100 staircase calibration was fitted on, which have 4 to 32 layers. Qwen3-8B has 36 layers,
width 4096, FFN width 12288, and 32 query heads with 8 KV heads of 128.

```bash
SERVE='vllm serve Qwen/Qwen3-8B --max-num-seqs 256 --max-num-batched-tokens 2048 --kv-cache-memory-bytes 17179869184'
BENCH='vllm bench serve --model Qwen/Qwen3-8B --dataset-name random --random-input-len 1024 --random-output-len 256 --num-prompts 400 --ignore-eos'
```

The two limits are vLLM's own defaults for `vllm serve` on an A100 (`vllm/engine/arg_utils.py:2993-3000`). They are
written out because on a CPU the defaults are 2048 tokens and 128 sequences (`:3023-3031`), and the simulated server has
to match the real one. The KV cache is set the same way on both servers, so that they hold the same tokens by
construction. 16 GiB is 116,508 tokens of Qwen3-8B (147,456 bytes each) and fits beside its 16.4 GB of weights on the
40 GB card.

## How the real sweep was made

1. Saturation, on the GPU. One run with every request sent at once, through `vllm bench sweep serve` with
   `saturation.json`, `[{"_benchmark_name": "saturation", "request_rate": "inf"}]`, and `--num-runs 1`. Its request
   throughput, 5.779 requests per second, gives the six rates of `rates.json`.

2. The sweep, recorded. Three runs per rate, the default of `vllm bench sweep serve`, with the server writing its step
   log as the pull request's docs show.

   ```bash
   vllm bench sweep serve \
       --serve-cmd "$SERVE --simulation-config '{\"record_step_timing\": true, \"log_path\": \"steps.jsonl\"}'" \
       --bench-cmd "$BENCH" --bench-params rates.json \
       --output-dir results/real --experiment-name qwen3-8b-a100
   ```

`run.sh` holds these commands and the GPU host's install, and `--dry-run` prints them before anything runs.

## Decided (researcher)

- The clock (2026-12-03). The sweep ran with the SM clock locked at 1200 MHz, the calibration's clock, a fair test of
  the cost law. The pull request's own runs were not locked.
- The frontend latency (2026-12-03). `--frontend-latency-ms` follows the pull request's rule, the real minus the
  simulated median TTFT at the lowest load, simulated by replay without it. That gives 9.775 ms, and every simulated
  sweep uses it.
- The linear baseline (2026-12-15). vLLM's `linear` provider is fitted in sample, to this sweep's own recording, the most
  favourable case for it, by least squares on the relative error. Like ServeCast, it prices device time only.
- vLLM on the GPU host (2026-12-03). A rented A100-SXM4-40GB (root, so the clock can be locked), with the pull
  request's branch over vLLM's precompiled binaries (`VLLM_USE_PRECOMPILED=1`) and with vLLM's own `bench` extra,
  which `vllm bench sweep` needs to write its summaries. The pull request changes 43 files, all Python, so the binaries
  match.
