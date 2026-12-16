# In vLLM's simulator

vLLM's simulated execution (pull request 61506) runs vLLM's own scheduler and KV cache with no forward pass, and asks a
timing provider how long each step takes. ServeCast is such a provider. It prices each step from the LLM's
config.json and a calibration of the GPU, so the LLM needs no GPU run and no recording.

## Install

Simulated execution is in vLLM pull request 61506 (head `a772dcc`), not yet in a vLLM release. Install vLLM from that
branch, then ServeCast in the same environment.

```bash
pip install servecast
```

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

## Compare with the GPU

Run the same files on the GPU with `vllm bench sweep serve`, with the SM clock locked at the calibration's clock, 1200
MHz for the A100 calibration. In ServeCast's repository, `tools/vllm_sim/qwen3_8b_a100/score.py` then prints, for each
rate and metric, the simulated value minus the real one over the real one, as pull request 61506 reports it. The
Qwen3-8B experiment in that folder is this procedure on an A100, with its results.

## What it covers

- The A100-SXM4-40GB, calibrated with its SM clock locked at 1200 MHz.
- One GPU, with no tensor, pipeline or data parallelism, and no speculative decoding.
- Dense decoder-only LLMs with 16-bit weights.
- Another GPU needs its own calibration, and the code that measures one is not in this release.
