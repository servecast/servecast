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
                                             "timing_args": {"calibration": "a100_sxm_40gb/c62ebe75"}})

The whole step is device time, because ServeCast's beats are measured from one step to the next, host work included.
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
from servecast.model import predict as P
from servecast.model.population.v2026_10 import Beat

#: the calibration of the default cost law, the one ServeCast ships for the A100
DEFAULT_CALIBRATION = "a100_sxm_40gb/c62ebe75"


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


def llm_of(model_config: Any) -> geometry.Geometry:
    """The geometry of the LLM vLLM serves, read from its config.json with ServeCast's refusals."""
    config = dict(model_config.hf_config.to_dict())
    deployment.architecture_from_config(config)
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
        self.llm = llm_of(vllm_config.model_config)
        self.calibration = P.load_calibration(calibration)
        self._seconds = P.clock(self.calibration, self.llm)
        self._step_cost = StepCost

    def estimate(self, step: Any) -> Any:
        """The step's cost: ServeCast's beat time as device time. A step with nothing scheduled runs no forward."""
        if not step.requests:
            return self._step_cost(device_s=0.0)
        return self._step_cost(device_s=self._seconds(beat_of(step.requests)))
