"""The vLLM timing provider prices a step exactly as ServeCast prices the same beat.

The beats expected for the hand-written steps were written before the provider existed, from two conventions: a
prefill chunk is (tokens scheduled, tokens computed before the step), and a decoding request's context is the KV
length after the step, tokens computed plus one (the context of vLLM's own linear provider). The parity test records
every beat of a ServeCast prediction, describes each one as vLLM's scheduler would, and asks the provider to price it.
vLLM is not installed here: a stand-in module gives the provider vLLM's `StepCost`.
"""

from __future__ import annotations

import dataclasses
import json
import sys
import types
from collections.abc import Callable, Iterator
from importlib import resources
from typing import Any

import pytest

from servecast import vllm as SV
from servecast.core import gpus
from servecast.core import versions as V
from servecast.core.manifest import Manifest
from servecast.model import predict as P
from servecast.model import run as R
from servecast.model.law.v2026_10 import CAPTURE_SIZES
from servecast.model.population.v2026_10 import Beat
from tests.test_cli_predict import BASE

LLAMA = "meta-llama/Meta-Llama-3-8B"


@dataclasses.dataclass(frozen=True)
class Req:
    """The fields of vLLM's SimRequestStep the provider reads."""

    num_scheduled_tokens: int
    num_computed_tokens: int
    is_prefill: bool
    num_spec_tokens: int = 0


def prefill(tokens: int, done: int) -> Req:
    return Req(tokens, done, True)


def decode(computed: int) -> Req:
    return Req(1, computed, False)


CASES: dict[str, tuple[list[Req], Beat]] = {
    "decode only": ([decode(100)], Beat(prefill=(), decode=((101, 1),))),
    "a first prefill chunk": ([prefill(512, 0)], Beat(prefill=((512, 0),), decode=())),
    "a later chunk with decodes": ([prefill(488, 512), decode(50), decode(50), decode(70)],
                                   Beat(prefill=((488, 512),), decode=((51, 2), (71, 1)))),
    "two prefills, the larger first": ([prefill(100, 0), prefill(300, 200)],
                                       Beat(prefill=((300, 200), (100, 0)), decode=())),
    "recomputing past the prompt after a preemption": ([Req(30, 1000, False)], Beat(prefill=((30, 1000),), decode=())),
}


@pytest.mark.parametrize("name", CASES)
def test_a_step_becomes_the_beat_servecast_prices(name: str) -> None:
    requests, beat = CASES[name]
    assert SV.beat_of(requests) == beat


def test_speculative_decoding_is_refused() -> None:
    with pytest.raises(ValueError, match="speculative decoding"):
        SV.beat_of([Req(3, 100, False, num_spec_tokens=2)])


@dataclasses.dataclass(frozen=True)
class StepCost:
    """Stands in for vLLM's StepCost."""

    device_s: float
    host_s: float = 0.0


@pytest.fixture
def vllm_stand_in(monkeypatch: pytest.MonkeyPatch) -> None:
    names = ("vllm", "vllm.v1", "vllm.v1.worker", "vllm.v1.worker.simulated", "vllm.v1.worker.simulated.timing")
    for name in names:
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setattr(sys.modules[names[-1]], "StepCost", StepCost, raising=False)


def registry_config(name: str) -> dict[str, Any]:
    doc = json.loads(resources.files("servecast").joinpath("data", "registry", "models.json").read_text("utf-8"))
    return dict(doc["models"][name])


def vllm_config(model: str, config: dict[str, Any], tensor_parallel: int = 1) -> Any:
    hf = types.SimpleNamespace(to_dict=lambda: dict(config))
    return types.SimpleNamespace(
        model_config=types.SimpleNamespace(model=model, hf_config=hf),
        parallel_config=types.SimpleNamespace(tensor_parallel_size=tensor_parallel, pipeline_parallel_size=1,
                                              data_parallel_size=1))


@pytest.mark.usefixtures("vllm_stand_in")
def test_tensor_parallelism_is_refused() -> None:
    with pytest.raises(ValueError, match="tensor parallelism 2"):
        SV.TimingProvider(vllm_config(LLAMA, registry_config(LLAMA), tensor_parallel=2))


@pytest.mark.usefixtures("vllm_stand_in")
def test_a_mixture_of_experts_is_refused() -> None:
    with pytest.raises(ValueError, match="mixture-of-experts"):
        SV.TimingProvider(vllm_config(LLAMA, {**registry_config(LLAMA), "num_local_experts": 8}))


@pytest.mark.usefixtures("vllm_stand_in")
def test_a_step_with_nothing_scheduled_takes_no_time() -> None:
    provider = SV.TimingProvider(vllm_config(LLAMA, registry_config(LLAMA)))
    assert provider.estimate(types.SimpleNamespace(requests=())).device_s == 0.0


#: clients and completions of the recorded predictions: a light load, and one with batches of up to 158 decoding
#: requests where most beats mix prefill and decode, prompts are chunked and several prompts share a beat
LOADS = {"8 clients": (8, 200), "160 clients": (160, 600)}


@pytest.fixture(scope="module", params=list(LOADS))
def servecast_beats(request: pytest.FixtureRequest) -> Iterator[tuple[str, Any, list[tuple[Beat, float]]]]:
    """Every beat, with its price, of a short ServeCast prediction with the plug-in's calibration and otherwise the
    default components."""
    clients, completions = LOADS[request.param]
    llm = R.resolve_llm(LLAMA)
    engine, _, _ = R.resolve_engine(Manifest.model_validate(BASE), gpus.get("a100_sxm_40gb"), llm)
    recorded: list[tuple[Beat, float]] = []
    real = P.clock

    def recording(calibration: Any, spec: Any) -> Callable[[Beat], float]:
        seconds = real(calibration, spec)

        def priced(beat: Beat) -> float:
            s = seconds(beat)
            recorded.append((beat, s))
            return s

        return priced

    calibration = P.load_calibration(SV.DEFAULT_CALIBRATION)
    law = calibration["law"]["cost_law"]  # the plug-in's law, which ServeCast's own default need not be
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(P, "clock", recording)
        P.predict_point(calibration, llm, P.load_workload_law("azure-conversation"), engine, clients, 1.0,
                        components={**V.resolve(None), "cost_law": law, "calibration_procedure": law},
                        targets=P.PAPER_TARGETS, seed=0, max_completions=completions)
    yield request.param, llm, recorded


def as_vllm_requests(beat: Beat) -> list[Req]:
    """The beat as vLLM's scheduler describes the step: one request per prefill chunk and per decoding request."""
    out = [prefill(tokens, done) for tokens, done in beat.prefill]
    out += [decode(context - 1) for context, count in beat.decode for _ in range(count)]
    return out


@pytest.mark.usefixtures("vllm_stand_in")
def test_the_provider_prices_servecasts_own_beats_exactly(
        servecast_beats: tuple[str, Any, list[tuple[Beat, float]]]) -> None:
    load, llm, recorded = servecast_beats
    provider = SV.TimingProvider(vllm_config(LLAMA, registry_config(LLAMA)))
    assert provider.llm == llm
    assert any(b.prefill and b.decode for b, _ in recorded), "no mixed beat in the run"
    assert any(b.decode and not b.prefill for b, _ in recorded), "no decode-only beat in the run"
    if load == "160 clients":
        assert any(len(b.prefill) > 1 for b, _ in recorded), "no beat with several prefills"
        assert any(done > 0 for b, _ in recorded for _, done in b.prefill), "no chunked prefill"
    for beat, seconds in recorded:
        requests = as_vllm_requests(beat)
        assert SV.beat_of(requests) == beat
        assert provider.estimate(types.SimpleNamespace(requests=requests)).device_s == seconds


@pytest.mark.parametrize(("seqs", "tokens", "want"), [
    (256, 2048, list(CAPTURE_SIZES)),                        # vLLM's default for 256 sequences
    (8, 2048, [1, 2, 4, 8, 16]),                              # twice the sequences, below the graph ceiling
    (256, 100, [1, 2, 4, *range(8, 97, 8), 100]),             # the token budget caps the graph and is captured
])
def test_the_gpu_capture_sizes_follow_vllms_default_rule(seqs: int, tokens: int, want: list[int]) -> None:
    assert SV.gpu_capture_sizes(seqs, tokens) == want


def test_the_capture_sizes_are_the_engines_or_else_the_gpus_default() -> None:
    ns = types.SimpleNamespace
    assert SV.capture_sizes_of(ns(compilation_config=ns(cudagraph_capture_sizes=[8, 1, 4]))) == [1, 4, 8]
    cpu = ns(compilation_config=ns(cudagraph_capture_sizes=[]),
             scheduler_config=ns(max_num_seqs=8, max_num_batched_tokens=2048))
    assert SV.capture_sizes_of(cpu) == [1, 2, 4, 8, 16]
    assert SV.capture_sizes_of(ns()) is None


@pytest.mark.usefixtures("vllm_stand_in")
def test_on_a_cpu_host_the_provider_prices_with_the_gpus_capture_sizes() -> None:
    ns = types.SimpleNamespace
    gpu = vllm_config(LLAMA, registry_config(LLAMA))
    gpu.compilation_config = ns(cudagraph_capture_sizes=list(CAPTURE_SIZES))
    cpu = vllm_config(LLAMA, registry_config(LLAMA))
    cpu.compilation_config = ns(cudagraph_capture_sizes=[])
    cpu.scheduler_config = ns(max_num_seqs=256, max_num_batched_tokens=2048)
    step = ns(requests=[decode(300 + i) for i in range(41)])          # 41 decodes run the graph of 48
    assert SV.TimingProvider(cpu).estimate(step) == SV.TimingProvider(gpu).estimate(step)
    eager = vllm_config(LLAMA, registry_config(LLAMA))
    eager.compilation_config = ns(cudagraph_capture_sizes=[1, 2, 4, 8, 16, 32])
    assert SV.TimingProvider(eager).estimate(step) != SV.TimingProvider(gpu).estimate(step)


#: a Qwen3-4B-like config: 32 query heads of 128 give a query width of 4096 on a hidden size of 2560
WIDER_QUERY = {**registry_config(LLAMA), "num_hidden_layers": 36, "hidden_size": 2560, "intermediate_size": 9728,
               "num_attention_heads": 32, "num_key_value_heads": 8, "head_dim": 128, "vocab_size": 151936}


@pytest.mark.usefixtures("vllm_stand_in")
def test_the_staircase_law_takes_a_query_width_other_than_the_hidden_size() -> None:
    provider = SV.TimingProvider(vllm_config("Qwen/Qwen3-4B", WIDER_QUERY))
    assert provider.llm.n_heads * provider.llm.d_kv // provider.llm.h_kv == 4096 != provider.llm.d_model
    assert provider.estimate(types.SimpleNamespace(requests=[decode(500)])).device_s > 0


@pytest.mark.usefixtures("vllm_stand_in")
def test_a_law_that_counts_hidden_size_projections_still_refuses_it() -> None:
    with pytest.raises(ValueError, match="query width"):
        SV.TimingProvider(vllm_config("Qwen/Qwen3-4B", WIDER_QUERY), calibration="a100_sxm_40gb/c62ebe75")
