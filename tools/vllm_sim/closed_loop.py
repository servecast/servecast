"""Closed-loop clients for vLLM's simulator at pull request 61506: each client sends a request, waits for its last
token, thinks, and sends the next one, a new request with its own prompt.

    docker run --rm --platform linux/amd64 -e TRITON_CPU_BACKEND=1 -e PYTHONPATH=/servecast/src \\
        -e TRITON_CACHE_DIR=/triton -v "$TRITON_CACHE:/triton" \\
        -v "$PWD:/servecast:ro" -v "$HF_CACHE:/hf" -e HF_HOME=/hf --entrypoint python3 \\
        servecast-vllm-sim:pr61506-a772dcc-amd64 /servecast/tools/vllm_sim/closed_loop.py

The simulator's own sessions grow one conversation turn after turn, so a closed loop of independent requests needs
this driver. It follows the simulator's offline driver: a request enters the engine at the first step boundary after
its arrival, and an idle engine's virtual clock jumps to the next arrival.

Run as a script, it checks itself on two cases whose times were written before the first run, from ServeCast's clock
and two rules: a request arrives when its client's think time after the previous completion ends, and requests that
arrive together are scheduled as in tools/vllm_sim/plugin_timing.py. One engine serves both cases, so its Triton
kernels are compiled once; mount TRITON_CACHE_DIR to keep them for the next run.

Exit status: 0 everything as expected, 1 a mismatch, which the output shows.
"""

from __future__ import annotations

import heapq
import math
import sys
import time
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from itertools import accumulate
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from transformers import AutoConfig
from vllm.engine.arg_utils import EngineArgs
from vllm.sampling_params import RequestOutputKind, SamplingParams
from vllm.v1.worker.simulated.offline import add_token_request, engine_clock, make_engine
from vllm.v1.worker.simulated.timing import StepDescriptor, load_step_log

from servecast import vllm as SV
from servecast.model import predict as P
from servecast.model.population.v2026_10 import Beat

#: engine steps without progress after which a run is aborted, as in the simulator's own driver
MAX_STALLED_STEPS = 10_000


@dataclass(frozen=True)
class Job:
    """One request of a client: the client thinks `think_s` seconds (after the start of the run for its first
    request, after the previous request's last token otherwise), then sends `prompt_tokens` and asks for
    `output_tokens`."""

    prompt_tokens: int
    output_tokens: int
    think_s: float


@dataclass
class Record:
    client: int
    index: int
    arrival: float
    prompt_tokens: int
    output_tokens: int = 0
    token_times: list[float] = field(default_factory=list)
    finish: float | None = None


def prompt_ids(client: int, index: int, n: int) -> list[int]:
    """Token ids of a prompt, different for every request (prefix caching stays off)."""
    base = 1 + (client * 7919 + index * 104_729) % 50_000
    return [base + j for j in range(n)]


def run_closed_loop(engine: Any, clients: Sequence[Sequence[Job]]) -> list[Record]:
    """Serve every client's jobs in order on `engine` (from `make_engine()`); one record per request, by client and
    index, with times in seconds of the engine's clock from the start of the run."""
    clock = engine_clock(engine)
    clock.horizon = math.inf
    t0 = clock.now()
    pending = [(jobs[0].think_s, c, 0) for c, jobs in enumerate(clients) if jobs]
    heapq.heapify(pending)
    records: dict[str, Record] = {}
    stalled = 0
    while pending or engine.has_unfinished_requests():
        now = clock.now()
        while pending and t0 + pending[0][0] <= now:
            arrival, c, k = heapq.heappop(pending)
            job = clients[c][k]
            params = SamplingParams(max_tokens=job.output_tokens, ignore_eos=True, detokenize=False)
            params.output_kind = RequestOutputKind.DELTA
            request_id = f"c{c}.{k}"
            add_token_request(engine, request_id, prompt_ids(c, k, job.prompt_tokens), params)
            records[request_id] = Record(c, k, arrival, job.prompt_tokens)
        if not engine.has_unfinished_requests():
            clock.sleep_until(t0 + pending[0][0])
            continue
        clock.horizon = t0 + pending[0][0] if pending else math.inf
        before = clock.now()
        outputs = engine.step()
        t = clock.now() - t0
        for out in outputs:
            rec = records[out.request_id]
            n = sum(len(o.token_ids) for o in out.outputs)
            if n:
                rec.output_tokens += n
                rec.token_times.append(t)
            if out.finished:
                rec.finish = t
                if rec.index + 1 < len(clients[rec.client]):
                    nxt = clients[rec.client][rec.index + 1]
                    heapq.heappush(pending, (t + nxt.think_s, rec.client, rec.index + 1))
        if outputs or clock.now() != before:
            stalled = 0
        else:
            stalled += 1
            if stalled > MAX_STALLED_STEPS:
                raise RuntimeError(f"no progress in {stalled} engine steps at {t:.6f} s")
    return sorted(records.values(), key=lambda r: (r.client, r.index))


# ---- the self-check -------------------------------------------------------------------------------------------------

MODEL = "NousResearch/Meta-Llama-3-8B"
TOLERANCE_S = 1e-8


def pf(*chunks: tuple[int, int]) -> Beat:
    return Beat(prefill=tuple(sorted(chunks, reverse=True)), decode=())


def dec(*contexts: int) -> Beat:
    return Beat(prefill=(), decode=tuple(sorted(Counter(contexts).items())))


def request_beats(prompts: Sequence[int], outputs: int) -> list[Beat]:
    """The beats of requests that arrive together on an idle engine and fit the token budget."""
    return [pf(*((p, 0) for p in prompts))] + [dec(*(p + k for p in prompts)) for k in range(1, outputs)]


#: case -> (each client's jobs, the expected token times of each request given ServeCast's clock)
Expectation = Callable[[Callable[[Beat], float]], list[list[float]]]


def one_client(seconds: Callable[[Beat], float]) -> list[list[float]]:
    first = list(accumulate(seconds(b) for b in request_beats([100], 5)))
    second = list(accumulate(seconds(b) for b in request_beats([50], 3)))
    arrival = first[-1] + 0.5
    return [first, [arrival + s for s in second]]


def two_clients(seconds: Callable[[Beat], float]) -> list[list[float]]:
    rnd = list(accumulate(seconds(b) for b in request_beats([100, 100], 4)))
    arrival = rnd[-1] + 0.25
    return [rnd, [arrival + s for s in rnd]] * 2


CASES: dict[str, tuple[list[list[Job]], Expectation]] = {
    "one client, two requests": ([[Job(100, 5, 0.0), Job(50, 3, 0.5)]], one_client),
    "two clients in step": ([[Job(100, 4, 0.0), Job(100, 4, 0.25)]] * 2, two_clients),
}


def main() -> int:
    log = Path("/tmp/closed_loop_steps.jsonl")
    args = EngineArgs(
        model=MODEL, skip_tokenizer_init=True, max_model_len=4096, kv_cache_memory_bytes=1 << 30,
        max_num_batched_tokens=2048, max_num_seqs=512, enable_prefix_caching=False,
        simulation_config={"simulate_forward": True, "clock": "virtual", "timing": "servecast.vllm.TimingProvider",
                           "timing_args": {"calibration": SV.DEFAULT_CALIBRATION}, "log_path": str(log)})
    started = time.perf_counter()
    engine = make_engine(args)
    print(f"engine started in {time.perf_counter() - started:.1f} s", flush=True)
    llm = SV.llm_of(SimpleNamespace(model=MODEL, hf_config=AutoConfig.from_pretrained(MODEL)))
    seconds = P.clock(P.load_calibration(SV.DEFAULT_CALIBRATION), llm)
    bad = 0
    print(f"{'case':25s} {'req':>5s} {'tok':>3s} {'expected ms':>12s} {'simulated ms':>13s} {'diff us':>9s}")
    try:
        for name, (clients, expect) in CASES.items():
            started = time.perf_counter()
            records = run_closed_loop(engine, clients)
            for rec, want in zip(records, expect(seconds), strict=True):
                if len(rec.token_times) != len(want):
                    print(f"{name:25s} c{rec.client}.{rec.index}: {len(rec.token_times)} tokens, expected {len(want)}")
                    bad += 1
                    continue
                for k, (w, g) in enumerate(zip(want, rec.token_times, strict=True)):
                    miss = abs(g - w) > TOLERANCE_S
                    bad += miss
                    print(f"{name:25s} c{rec.client}.{rec.index} {k:3d} {w * 1e3:12.4f} {g * 1e3:13.4f} "
                          f"{(g - w) * 1e6:9.3f}" + ("  MISMATCH" if miss else ""))
            print(f"{name}: ran in {time.perf_counter() - started:.1f} s", flush=True)
    finally:
        engine.engine_core.shutdown()
    steps = [(StepDescriptor.from_json_dict(r["step"]), float(r["cost"]["device_s"])) for r in load_step_log(str(log))]
    priced = all(abs(c - (seconds(SV.beat_of(s.requests)) if s.requests else 0.0)) <= TOLERANCE_S for s, c in steps)
    print(f"{len(steps)} steps logged, every cost ServeCast's: {priced}")
    bad += not priced
    print("PASS" if not bad else f"FAIL: {bad} mismatches")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
