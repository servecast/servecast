"""Smoke test of vLLM's simulator at pull request 61506 with the simulator's own `linear` timing provider.

    docker run --rm --platform linux/amd64 -e TRITON_CPU_BACKEND=1 -v "$PWD/tools/vllm_sim:/work:ro" \\
        -v "$HF_CACHE:/hf" -e HF_HOME=/hf --entrypoint python3 servecast-vllm-sim:pr61506-a772dcc-amd64 \\
        /work/smoke_linear.py

The image is the amd64 one, because the simulator needs Triton's CPU backend and vLLM installs it for x86-64 only. On
an arm64 host the container runs under x86 emulation.

It checks that the simulator times every step as its provider prices it, so that a provider of ours can later be
judged on the same clock. The expected times were written down before the first run, from the provider's formula,
device time = FIXED + PREFILL * P + DECODE_REQ * D + DECODE_KV * K with K the decode requests' KV length after the
step, and from three assumptions about the engine: requests that arrive together are prefilled in one step, which
ends with their first token; each later step adds one token to every request; and under the virtual clock the engine's
own work takes no time, so the gap between two tokens is one step's device time.

Exit status: 0 every gap as expected, 1 a mismatch, which the table shows.
"""

from __future__ import annotations

import json
import sys
from itertools import pairwise
from pathlib import Path

from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.simulated.offline import TimedRequest, simulate

MODEL = "Qwen/Qwen3-0.6B"  # the simulator documentation's example; the simulator reads only its config
FIXED, PREFILL, DECODE_REQ, DECODE_KV = 1000.0, 10.0, 100.0, 1.0  # microseconds
TOLERANCE_US = 0.01
CASES = {"one request": ([100], 10), "two requests": ([100, 50], 5)}  # prompt lengths, output tokens


def expected(prompts: list[int], outputs: int) -> list[list[float]]:
    """Each request's gaps between tokens in microseconds, the first one from its arrival."""
    first = FIXED + PREFILL * sum(prompts)
    gaps = [[first] for _ in prompts]
    for j in range(1, outputs):
        step = FIXED + DECODE_REQ * len(prompts) + DECODE_KV * sum(p + j for p in prompts)
        for g in gaps:
            g.append(step)
    return gaps


def simulated(name: str, prompts: list[int], outputs: int) -> tuple[list[list[float]], Path]:
    log = Path("/tmp") / f"steps_{name.replace(' ', '_')}.jsonl"
    params = SamplingParams(max_tokens=outputs, ignore_eos=True, detokenize=False)
    # distinct token ids, so that no request finds another's prompt in the prefix cache
    requests = [TimedRequest(prompt_token_ids=list(range(10_000 * i, 10_000 * i + p)), sampling_params=params)
                for i, p in enumerate(prompts)]
    args = EngineArgs(
        model=MODEL,
        skip_tokenizer_init=True,
        max_model_len=1024,  # the model's own 40,960 would need 4.4 GiB of KV cache for a single request
        kv_cache_memory_bytes=1 << 30,
        simulation_config={
            "simulate_forward": True,
            "clock": "virtual",
            "timing": "linear",
            "timing_args": {"fixed_us": FIXED, "prefill_us_per_token": PREFILL, "decode_us_per_req": DECODE_REQ,
                            "decode_us_per_kv_token": DECODE_KV},
            "log_path": str(log),
        },
    )
    result = simulate(args, requests)
    gaps = []
    for r in result.requests:
        if r.num_output_tokens != outputs or len(r.token_times) != outputs:
            raise SystemExit(f"{name}: {r.num_output_tokens} tokens in {len(r.token_times)} chunks, not {outputs}")
        times = [r.arrival_time, *r.token_times]
        gaps.append([(b - a) * 1e6 for a, b in pairwise(times)])
    return gaps, log


def main() -> int:
    bad = 0
    print(f"{'case':14s} {'req':>3s} {'gap':>3s} {'expected us':>12s} {'simulated us':>13s} {'diff us':>9s}")
    for name, (prompts, outputs) in CASES.items():
        got, log = simulated(name, prompts, outputs)
        for i, (exp_r, got_r) in enumerate(zip(expected(prompts, outputs), got, strict=True)):
            for k, (e, g) in enumerate(zip(exp_r, got_r, strict=True)):
                diff = g - e
                bad += abs(diff) > TOLERANCE_US
                flag = "" if abs(diff) <= TOLERANCE_US else "  MISMATCH"
                print(f"{name:14s} {i:3d} {k:3d} {e:12.2f} {g:13.2f} {diff:9.2f}{flag}")
        if bad and log.exists():
            for line in log.read_text(encoding="utf-8").splitlines():
                print("  step", json.dumps(json.loads(line), ensure_ascii=False))
    print("PASS" if not bad else f"FAIL: {bad} gaps differ from the provider's formula")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
