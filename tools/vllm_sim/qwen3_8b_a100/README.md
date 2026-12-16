# Qwen3-8B on an A100-SXM4-40GB, scored the way vLLM pull request 61506 scores a timing model

The real sweeps ran on a rented A100-SXM4-40GB on 2026-12-03. `results/locked1200` holds the sweep with the SM
clock locked at 1200 MHz and the simulated sweeps scored against it. Its arms named `servecast-c62ebe75` priced the
steps with the law `c62ebe75`, the plug-in's default on that day; the plug-in now uses the staircase law. vLLM's
date stamps in these files are cut to the day, since the repository's privacy check refuses run timestamps.

The pull request validates a timing model by running the same `vllm bench sweep` files twice, once on the real GPU and
once with `vllm bench sweep simulate`, and comparing the two metric by metric. Its reference is `replay`, which plays
back the step log recorded during the real runs. This experiment does the same for ServeCast's provider, with vLLM's
own commands and no other code.

## What is simulated

- An A100-SXM4-40GB with its SM clock locked at 1200 MHz, the clock both A100 calibrations were made at.
- vLLM built from the pull request's head, `a772dcc`, on one GPU, with vLLM's defaults.
- Qwen3-8B, the model of the pull request's validation and of the sweep example in `docs/benchmarking/sweeps.md`. It
  is not one of the six LLMs the calibration was checked on. Its geometry (36 layers, width 4096, FFN ratio 3.0, 8 KV
  heads of 128) lies inside the calibration's range, and ServeCast's config reader accepts it (checked 2026-12-03).

## The load

The sweep example's commands, at six request rates. The rates are the loads of the pull request's sensitivity table,
0.3, 0.6, 0.8, 0.9, 0.96 and 1.0 times the saturated throughput. The saturated throughput is that of a run with all
400 requests sent at once, which is also how `--slo` brackets its search.

```bash
SERVE='vllm serve Qwen/Qwen3-8B --max-num-seqs 256 --max-num-batched-tokens 2048 --kv-cache-memory-bytes 17179869184'
BENCH='vllm bench serve --model Qwen/Qwen3-8B --dataset-name random --random-input-len 1024 --random-output-len 256 --num-prompts 400 --ignore-eos'
```

The two limits are vLLM's own defaults for `vllm serve` on an A100 (`vllm/engine/arg_utils.py:2993-3000`). They are
written out because on a CPU the defaults are 2048 tokens and 128 sequences (`:3023-3031`), and the simulated server
has to match the real one. The KV cache is set the same way on both servers, so that they hold the same tokens by
construction. 16 GiB is 116,508 tokens of Qwen3-8B (147,456 bytes each) and fits beside its 16.4 GB of weights on the
40 GB card.

## Steps, one at a time

1. **Saturation, on the GPU.** One run with every request sent at once, through `vllm bench sweep serve` with
   `saturation.json`, `[{"_benchmark_name": "saturation", "request_rate": "inf"}]`, and `--num-runs 1`. It gives the
   saturated request throughput, hence the six rates of `rates.json`.

2. **The real sweep, recorded.** Three runs per rate, the default of `vllm bench sweep serve`, with the server
   writing its step log as the pull request's docs show.

   ```bash
   vllm bench sweep serve \
       --serve-cmd "$SERVE --simulation-config '{\"record_step_timing\": true, \"log_path\": \"steps.jsonl\"}'" \
       --bench-cmd "$BENCH" --bench-params rates.json \
       --output-dir results/real --experiment-name qwen3-8b-a100
   ```

3. **The simulated sweeps, from the same files.** One with ServeCast's provider, one with the pull request's
   reference.

   ```bash
   vllm bench sweep simulate \
       --serve-cmd "$SERVE" --bench-cmd "$BENCH" --bench-params rates.json \
       --simulation-config '{"timing": "servecast.vllm.TimingProvider", "timing_args": {"calibration": "a100_sxm_40gb/c62ebe75"}}' \
       --output-dir results/sim --experiment-name servecast

   vllm bench sweep simulate \
       --serve-cmd "$SERVE" --bench-cmd "$BENCH" --bench-params rates.json \
       --simulation-config '{"timing": "replay", "timing_args": {"path": "steps.jsonl"}}' \
       --output-dir results/sim --experiment-name replay
   ```

4. **The comparison, as in the pull request's validation table.** For each rate and metric, simulated minus real over
   real, for mean, median and P99 TTFT, mean TPOT, mean end-to-end latency and output throughput, read from the
   `summary.json` files of both sides. `vllm bench sweep plot` draws the curves of both.

`--dry-run` prints every command of steps 1 to 3 before anything runs, so the files can be checked on the Mac first.

## Decided (researcher, 2026-12-03)

- **The clock.** Two real sweeps, one with the SM clock locked at 1200 MHz (the calibration's clock, a fair test of
  the cost law) and one at the default clock (what a vLLM user runs, where ServeCast should come out slow by about
  6-8 % from the clock alone). The pull request's own runs were not locked.
- **The frontend time.** `--frontend-latency-ms` follows the pull request's rule, the real minus the simulated median
  TTFT at the lowest rate, with the simulated value taken from the `replay` run. The same constant goes to both
  providers, and ServeCast's numbers are also reported without it.
- **Where the simulated sweeps run.** On the GPU host right after the real sweeps, as the pull request did, and on the
  Mac in the CPU image, with no GPU. The two must give the same numbers.
- **vLLM on the GPU host.** A rented A100-SXM4-40GB (root, so the clock can be locked), with the pull request's
  branch over vLLM's precompiled binaries (`VLLM_USE_PRECOMPILED=1`) and with vLLM's own `bench` extra, which
  `vllm bench sweep` needs to write its summaries. The pull request changes 43 files, all Python, so the binaries
  should match; that is checked on the box before any measured run.
