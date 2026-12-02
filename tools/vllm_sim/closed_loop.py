"""Closed-loop clients for vLLM's simulator at pull request 61506, served as ServeCast's closed-loop client serves a
GPU: each client sends a request, waits for its last token, thinks, and sends the next one, a new request with its own
prompt.

    docker run --rm --platform linux/amd64 -e TRITON_CPU_BACKEND=1 -e PYTHONPATH=/servecast/src \\
        -e TRITON_CACHE_DIR=/triton -v "$TRITON_CACHE:/triton" \\
        -v "$PWD:/servecast:ro" -v "$HF_CACHE:/hf" -e HF_HOME=/hf --entrypoint python3 \\
        servecast-vllm-sim:pr61506-a772dcc-amd64 /servecast/tools/vllm_sim/closed_loop.py

The simulator's own sessions grow one conversation turn after turn, so a closed loop of independent requests needs
this driver. It follows the simulator's offline driver: a request enters the engine at the first step boundary after
its arrival, and an idle engine's virtual clock jumps to the next arrival. As in ServeCast's client
(servecast.profile.closed_loop), every client sends its first request at once, a request's lengths are drawn when it
is submitted, in submission order, and a client thinks after each completion.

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
from collections.abc import Callable, Iterable, Sequence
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


@dataclass
class Record:
    """One request: its place in submission order, its client, the think time before it, and its times in seconds of
    the engine's clock from the start of the run."""

    rid: int
    client: int
    think_s: float
    arrival: float
    prompt_tokens: int
    requested_tokens: int
    output_tokens: int = 0
    token_times: list[float] = field(default_factory=list)
    finish: float | None = None


def prompt_ids(rid: int, n: int) -> list[int]:
    """Token ids of a prompt, different for every request (prefix caching stays off)."""
    base = 1 + (rid * 104_729) % 50_000
    return [base + j for j in range(n)]


def run_closed_loop(engine: Any, n_clients: int, next_lengths: Callable[[], tuple[int, int] | None],
                    think: Callable[[int], float], on_complete: Callable[[Record], bool] | None = None,
                    on_submit: Callable[[Record], None] | None = None) -> list[Record]:
    """Serve `n_clients` closed-loop clients on `engine` (from `make_engine()`). Every client sends its first request
    at once; a request's (prompt, output) lengths come from `next_lengths()` when it is submitted, and a client stops
    when it returns None; after a request's last token its client thinks `think(client)` seconds. `on_submit` sees
    every submitted request; `on_complete` sees every completed one and stops the run by returning True, and the
    requests still running are then aborted. Returns the records in submission order."""
    clock = engine_clock(engine)
    clock.horizon = math.inf
    t0 = clock.now()
    pending = [(0.0, c, 0.0) for c in range(n_clients)]  # (arrival, client, the think time before it)
    heapq.heapify(pending)
    records: list[Record] = []
    running: dict[str, Record] = {}
    stalled = 0
    stop = False
    t = 0.0
    while not stop and (pending or running):
        now = clock.now()
        while pending and t0 + pending[0][0] <= now:
            arrival, c, think_s = heapq.heappop(pending)
            lengths = next_lengths()
            if lengths is None:
                continue
            rec = Record(len(records), c, think_s, arrival, *lengths)
            params = SamplingParams(max_tokens=rec.requested_tokens, ignore_eos=True, detokenize=False)
            params.output_kind = RequestOutputKind.DELTA
            request_id = f"r{rec.rid}"
            add_token_request(engine, request_id, prompt_ids(rec.rid, rec.prompt_tokens), params)
            records.append(rec)
            running[request_id] = rec
            if on_submit is not None:
                on_submit(rec)
        if not running:
            if pending:
                clock.sleep_until(t0 + pending[0][0])
            continue
        clock.horizon = t0 + pending[0][0] if pending else math.inf
        before = clock.now()
        outputs = engine.step()
        t = clock.now() - t0
        for out in outputs:
            rec = running[out.request_id]
            n = sum(len(o.token_ids) for o in out.outputs)
            if n:
                rec.output_tokens += n
                rec.token_times.append(t)
            if not out.finished:
                continue
            rec.finish = t
            del running[out.request_id]
            if stop:
                continue
            if on_complete is not None and on_complete(rec):
                stop = True
                continue
            think_s = think(rec.client)
            heapq.heappush(pending, (t + think_s, rec.client, think_s))
        if outputs or clock.now() != before:
            stalled = 0
        else:
            stalled += 1
            if stalled > MAX_STALLED_STEPS:
                raise RuntimeError(f"no progress in {stalled} engine steps at {t:.6f} s")
    if running:
        engine.abort_request(list(running))
    return records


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


def one_client(seconds: Callable[[Beat], float]) -> list[list[float]]:
    first = list(accumulate(seconds(b) for b in request_beats([100], 5)))
    second = list(accumulate(seconds(b) for b in request_beats([50], 3)))
    arrival = first[-1] + 0.5
    return [first, [arrival + s for s in second]]


def two_clients(seconds: Callable[[Beat], float]) -> list[list[float]]:
    rnd = list(accumulate(seconds(b) for b in request_beats([100, 100], 4)))
    arrival = rnd[-1] + 0.25
    return [rnd, rnd, [arrival + s for s in rnd], [arrival + s for s in rnd]]


def stream(items: Iterable[tuple[int, int]]) -> Callable[[], tuple[int, int] | None]:
    it = iter(items)
    return lambda: next(it, None)


#: case -> (clients, the lengths in submission order, the think time, the expected token times of each request in
#: submission order given ServeCast's clock)
CASES: dict[str, tuple[int, list[tuple[int, int]], float, Callable[[Callable[[Beat], float]], list[list[float]]]]] = {
    "one client, two requests": (1, [(100, 5), (50, 3)], 0.5, one_client),
    "two clients in step": (2, [(100, 4)] * 4, 0.25, two_clients),
}


def engine_args(log: Path, **overrides: Any) -> EngineArgs:
    """The engine of these checks and of a paper cell: Llama-3-8B with ServeCast's A100 calibration."""
    kw: dict[str, Any] = {
        "model": MODEL, "skip_tokenizer_init": True, "max_model_len": 4096, "kv_cache_memory_bytes": 1 << 30,
        "max_num_batched_tokens": 2048, "max_num_seqs": 512, "enable_prefix_caching": False,
        "simulation_config": {"simulate_forward": True, "clock": "virtual", "timing": "servecast.vllm.TimingProvider",
                              "timing_args": {"calibration": SV.DEFAULT_CALIBRATION}, "log_path": str(log)}}
    return EngineArgs(**(kw | overrides))


def main() -> int:
    log = Path("/tmp/closed_loop_steps.jsonl")
    started = time.perf_counter()
    engine = make_engine(engine_args(log))
    print(f"engine started in {time.perf_counter() - started:.1f} s", flush=True)
    llm = SV.llm_of(SimpleNamespace(model=MODEL, hf_config=AutoConfig.from_pretrained(MODEL)))
    seconds = P.clock(P.load_calibration(SV.DEFAULT_CALIBRATION), llm)
    bad = 0
    print(f"{'case':25s} {'req':>4s} {'tok':>3s} {'expected ms':>12s} {'simulated ms':>13s} {'diff us':>9s}")
    try:
        for name, (n_clients, lengths, think_s, expect) in CASES.items():
            started = time.perf_counter()
            records = run_closed_loop(engine, n_clients, stream(lengths), lambda _, z=think_s: z)
            for rec, want in zip(records, expect(seconds), strict=True):
                got = rec.token_times
                if len(got) != len(want):
                    print(f"{name:25s} r{rec.rid}: {len(got)} tokens, expected {len(want)}")
                    bad += 1
                    continue
                for k, (w, g) in enumerate(zip(want, got, strict=True)):
                    miss = abs(g - w) > TOLERANCE_S
                    bad += miss
                    print(f"{name:25s} {'r' + str(rec.rid):>4s} {k:3d} {w * 1e3:12.4f} {g * 1e3:13.4f} "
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
