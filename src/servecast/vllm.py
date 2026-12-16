"""ServeCast's cost law as a timing provider for vLLM's simulator (simulated execution, vLLM pull request 61506).

vLLM's own scheduler and KV cache run every step with the forward pass skipped, and a timing provider prices each
step. This one prices it with a ServeCast calibration and its cost law, after describing the step as ServeCast's
population model describes a beat:

    prefill   one chunk (tokens scheduled, tokens already computed) for each request still building its context,
              a prompt or, after a preemption, the whole context again;
    decode    the requests that generate one token, grouped by context, the KV length after the step (the tokens
              computed before it, plus one).

With vLLM's offline simulator:

    EngineArgs(model=..., simulation_config={"simulate_forward": True, "clock": "virtual",
                                             "timing": "servecast.vllm.TimingProvider",
                                             "timing_args": {"calibration": "a100_sxm_40gb/staircase"}})

The calibration's cost law reads the engine's CUDA-graph capture sizes; on a CPU host, where vLLM captures none, the
provider rebuilds the sizes vLLM would capture on the GPU from the scheduler's limits. The whole step is device time,
because ServeCast's beats are measured from one step to the next, host work included.
A ValueError refuses tensor, pipeline or data parallelism above 1 (the cost laws model one GPU), speculative decoding,
and every LLM that ServeCast's config.json reader refuses. vLLM is imported only when vLLM constructs the provider, so
ServeCast still installs without it.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable
from typing import Any, Protocol

from servecast.core import deployment
from servecast.model import geometry
from servecast.model import law as laws
from servecast.model import predict as P
from servecast.model.population.v2026_10 import Beat

#: the plug-in's calibration: the staircase law (2026-12) for the A100; `servecast predict` keeps its own default
DEFAULT_CALIBRATION = "a100_sxm_40gb/staircase"


class ScheduledRequest(Protocol):
    """The fields of vLLM's `SimRequestStep` this module reads."""

    @property
    def num_scheduled_tokens(self) -> int: ...

    @property
    def num_computed_tokens(self) -> int: ...

    @property
    def num_spec_tokens(self) -> int: ...

    @property
    def is_prefill(self) -> bool: ...


def beat_of(requests: Iterable[ScheduledRequest]) -> Beat:
    """The beat ServeCast's population model prices for one step's scheduled requests, in its order: prefill chunks
    descending, decode classes ascending by context."""
    prefill: list[tuple[int, int]] = []
    decode: Counter[int] = Counter()
    for r in requests:
        if r.num_spec_tokens:
            raise ValueError("speculative decoding is not supported: the cost laws price one token per decoding "
                             "request")
        if r.is_prefill or r.num_scheduled_tokens > 1:
            prefill.append((int(r.num_scheduled_tokens), int(r.num_computed_tokens)))
        else:
            decode[int(r.num_computed_tokens) + 1] += 1
    return Beat(prefill=tuple(sorted(prefill, reverse=True)), decode=tuple(sorted(decode.items())))


def gpu_capture_sizes(max_num_seqs: int, max_batched_tokens: int, ceiling: int = 512) -> list[int]:
    """The CUDA-graph sizes vLLM captures on a GPU by default, for a decode query of one token
    (vllm/config/vllm.py `_set_cudagraph_sizes` at pull request 61506's head)."""
    cap = min(2 * max_num_seqs, ceiling)
    uniform = [max_num_seqs] if max_num_seqs <= cap else []
    cap = min(max_batched_tokens, cap)
    sizes = [i for i in (1, 2, 4) if i <= cap]
    if cap >= 8:
        sizes += list(range(8, min(cap + 1, 256), 8))
    if cap >= 256:
        sizes += list(range(256, cap + 1, 16))
    if max_batched_tokens <= cap:
        sizes.append(max_batched_tokens)
    sizes += [x for x in uniform if x <= max_batched_tokens]
    return sorted(set(sizes))


def capture_sizes_of(vllm_config: Any) -> list[int] | None:
    """The engine's CUDA-graph sizes: its own, or, where it captures none (vLLM's CPU platform empties the list), the
    GPU's default for its scheduler limits; None when the configuration gives neither."""
    sizes = getattr(getattr(vllm_config, "compilation_config", None), "cudagraph_capture_sizes", None)
    if sizes:
        return sorted(int(s) for s in sizes)
    sc = getattr(vllm_config, "scheduler_config", None)
    if sc is None:
        return None
    return gpu_capture_sizes(int(sc.max_num_seqs), int(sc.max_num_batched_tokens))


def llm_of(model_config: Any, *, any_query_width: bool = False) -> geometry.Geometry:
    """The geometry of the LLM vLLM serves, read from its config.json with ServeCast's refusals; `any_query_width`
    lets a law that prices the attention projections by their own shapes take a query width other than the width."""
    config = dict(model_config.hf_config.to_dict())
    deployment.architecture_from_config(config, any_query_width=any_query_width)
    return geometry.from_config(str(model_config.model), config)


class TimingProvider:
    """Prices each simulated step with a ServeCast calibration's cost law. vLLM constructs it with its engine
    configuration and the `timing_args`; `calibration` is a shipped calibration's name or a calibration file."""

    def __init__(self, vllm_config: Any, *, calibration: str = DEFAULT_CALIBRATION) -> None:
        from vllm.v1.worker.simulated.timing import StepCost  # only vLLM's simulator constructs this class

        pc = vllm_config.parallel_config
        sizes = {"tensor": pc.tensor_parallel_size, "pipeline": pc.pipeline_parallel_size,
                 "data": pc.data_parallel_size}
        above = [f"{kind} parallelism {size}" for kind, size in sizes.items() if int(size) != 1]
        if above:
            raise ValueError(f"{', '.join(above)} is not supported: the cost laws model one GPU")
        self.calibration = P.load_calibration(calibration)
        law = laws.get(str(self.calibration["law"]["cost_law"]))
        self.llm = llm_of(vllm_config.model_config, any_query_width=bool(getattr(law, "ANY_QUERY_WIDTH", False)))
        self._seconds = P.clock(self.calibration, self.llm, capture_sizes=capture_sizes_of(vllm_config))
        self._step_cost = StepCost

    def estimate(self, step: Any) -> Any:
        """The step's cost: ServeCast's beat time as device time. A step with nothing scheduled runs no forward."""
        if not step.requests:
            return self._step_cost(device_s=0.0)
        return self._step_cost(device_s=self._seconds(beat_of(step.requests)))
