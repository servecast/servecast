"""ServeCast's timing provider inside vLLM's simulator at pull request 61506: every step priced as ServeCast prices it.

    docker run --rm --platform linux/amd64 -e TRITON_CPU_BACKEND=1 -e PYTHONPATH=/servecast/src \\
        -v "$PWD:/servecast:ro" -v "$HF_CACHE:/hf" -e HF_HOME=/hf --entrypoint python3 \\
        servecast-vllm-sim:pr61506-a772dcc-amd64 /servecast/tools/vllm_sim/plugin_timing.py

The image runs ServeCast from the mounted source. Two checks, with the expected values written before the first run.

1. Token times. Each case's tokens arrive when ServeCast's clock says, given the beats the engine should run. Requests
   that arrive together and fit the token budget are prefilled in one step, a longer prompt in chunks of the budget,
   and the first token comes at the end of the last chunk. After that, every step decodes one token per request, with
   the context equal to the prompt plus the tokens generated so far.
2. The step log. The cost of every step vLLM logged equals ServeCast's clock for that step's beat.

The LLM is Llama-3-8B, whose configuration is read from NousResearch/Meta-Llama-3-8B, a public copy of Meta's gated
repository. The script checks its numbers against ServeCast's registry entry for meta-llama/Meta-Llama-3-8B.

Exit status: 0 everything as expected, 1 a mismatch, which the output shows.

Under x86 emulation on an arm64 Mac the first run took 4 hours, nearly all of it in the engine's start, which
compiles the step's Triton kernels: 7,512 s for the first case, 4,788 s for the second and 0.03 s for the third, once
the kernels were compiled in the process. Each container starts with an empty Triton cache.
"""

from __future__ import annotations

import dataclasses
import sys
from collections.abc import Callable
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace

from transformers import AutoConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.simulated.offline import TimedRequest, simulate
from vllm.v1.worker.simulated.timing import StepDescriptor, load_step_log

from servecast import vllm as SV
from servecast.model import geometry
from servecast.model import predict as P
from servecast.model.population.v2026_10 import Beat

MODEL = "NousResearch/Meta-Llama-3-8B"
REGISTRY = "meta-llama/Meta-Llama-3-8B"
BUDGET = 2048
TOLERANCE_S = 1e-8


def pf(*chunks: tuple[int, int]) -> Beat:
    return Beat(prefill=tuple(chunks), decode=())


def dec(*contexts: int) -> Beat:
    return Beat(prefill=(), decode=tuple((c, 1) for c in sorted(contexts)))


#: case -> (prompt lengths, output tokens, the beats the engine should run, and after which beats each request gets
#: a token)
CASES: dict[str, tuple[list[int], int, list[Beat], list[list[int]]]] = {
    "one request": ([100], 10, [pf((100, 0))] + [dec(100 + k) for k in range(1, 10)], [list(range(10))]),
    "a chunked prompt": ([3000], 5, [pf((2048, 0)), pf((952, 2048))] + [dec(3000 + k) for k in range(1, 5)],
                         [list(range(1, 6))]),
    "two requests": ([100, 50], 5, [pf((100, 0), (50, 0))] + [dec(100 + k, 50 + k) for k in range(1, 5)],
                     [list(range(5)), list(range(5))]),
}


def expected_token_times(beats: list[Beat], emits: list[list[int]], seconds: Callable[[Beat], float]
                         ) -> list[list[float]]:
    ends = list(accumulate(seconds(b) for b in beats))
    return [[ends[i] for i in e] for e in emits]


def engine_args(log: Path) -> EngineArgs:
    return EngineArgs(
        model=MODEL, skip_tokenizer_init=True, max_model_len=4096, kv_cache_memory_bytes=1 << 30,
        max_num_batched_tokens=BUDGET, max_num_seqs=512, enable_prefix_caching=False,
        simulation_config={"simulate_forward": True, "clock": "virtual",
                           "timing": "servecast.vllm.TimingProvider",
                           "timing_args": {"calibration": SV.DEFAULT_CALIBRATION}, "log_path": str(log)})


def main() -> int:
    llm = SV.llm_of(SimpleNamespace(model=MODEL, hf_config=AutoConfig.from_pretrained(MODEL)))
    same = dataclasses.replace(llm, name=REGISTRY) == geometry.KNOWN[REGISTRY]
    print(f"{MODEL} has the numbers of ServeCast's {REGISTRY}: {same}")
    seconds = P.clock(P.load_calibration(SV.DEFAULT_CALIBRATION), llm)
    bad = 0 if same else 1
    print(f"{'case':17s} {'req':>3s} {'tok':>3s} {'expected ms':>12s} {'simulated ms':>13s} {'diff us':>9s}")
    for name, (prompts, outputs, beats, emits) in CASES.items():
        log = Path("/tmp") / f"steps_{name.replace(' ', '_')}.jsonl"
        params = SamplingParams(max_tokens=outputs, ignore_eos=True, detokenize=False)
        requests = [TimedRequest(prompt_token_ids=list(range(10_000 * i, 10_000 * i + p)), sampling_params=params)
                    for i, p in enumerate(prompts)]
        result = simulate(engine_args(log), requests)
        for i, (want, r) in enumerate(zip(expected_token_times(beats, emits, seconds), result.requests, strict=True)):
            got = [t - r.arrival_time for t in r.token_times]
            if len(got) != len(want):
                print(f"{name:17s} {i:3d} {len(got)} token times, expected {len(want)}")
                bad += 1
                continue
            for k, (w, g) in enumerate(zip(want, got, strict=True)):
                miss = abs(g - w) > TOLERANCE_S
                bad += miss
                print(f"{name:17s} {i:3d} {k:3d} {w * 1e3:12.4f} {g * 1e3:13.4f} {(g - w) * 1e6:9.3f}"
                      + ("  MISMATCH" if miss else ""))
        logged = [StepDescriptor.from_json_dict(rec["step"]) for rec in load_step_log(str(log))]
        costs = [float(rec["cost"]["device_s"]) for rec in load_step_log(str(log))]
        ran = [SV.beat_of(s.requests) for s in logged if s.requests]
        priced = [abs(c - (seconds(SV.beat_of(s.requests)) if s.requests else 0.0)) <= TOLERANCE_S
                  for s, c in zip(logged, costs, strict=True)]
        print(f"{name}: {len(logged)} steps logged, every cost ServeCast's: {all(priced)}; "
              f"the beats expected: {ran == beats}")
        if not all(priced) or ran != beats:
            bad += 1
            for b in ran:
                print("  ran", b)
    print("PASS" if not bad else f"FAIL: {bad} mismatches")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
