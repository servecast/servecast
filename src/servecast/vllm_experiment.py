"""The A100 experiment of ServeCast's vLLM plug-in, rerun in vLLM's simulator and scored as vLLM pull request 61506
scores a timing model (`servecast vllm reproduce`).

The package ships a real sweep of Qwen3-8B on one A100-SXM4-40GB with its SM clock locked at 1200 MHz, made with
`vllm bench sweep serve` on 2026-12-03: the workload of the pull request's sensitivity table (400 requests, random
1024/256, Poisson arrivals) at 0.3, 0.6, 0.8, 0.9, 0.96 and 1.0 times the saturated throughput, three runs at each
load. The step log recorded during that sweep is a file of the v0.2.0 release. `vllm bench sweep simulate` runs the
same files three times, with ServeCast's timing provider (no recording of Qwen3-8B), with vLLM's `linear` provider
fitted to the recording, and with vLLM's `replay` of it, and each run is scored against the real one. For each load
and metric the error is the simulated value minus the mean of the real runs, over that mean, in %; the last column is
the mean |error| over the loads.

vLLM runs in its own processes, so this module needs only the standard library, numpy and scipy.
"""

from __future__ import annotations

import gzip
import json
import statistics as st
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls

#: the experiment's files in the package: rates.json, the real sweep, and replay run without the frontend latency
DATA = Path(str(resources.files("servecast").joinpath("data", "vllm", "qwen3-8b-a100")))
TITLE = "Qwen3-8B on one A100-SXM4-40GB, SM clock locked at 1200 MHz"
WORKLOAD = "400 requests, random 1024/256, Poisson arrivals"
#: the real sweep's server and benchmark. The scheduler limits are vLLM's defaults for an A100, written out because a
#: CPU's differ, and the KV cache, 16 GiB, is set alike on the real and the simulated server
SERVE_CMD = ("vllm serve Qwen/Qwen3-8B --max-num-seqs 256 --max-num-batched-tokens 2048 "
             "--kv-cache-memory-bytes 17179869184")
BENCH_CMD = ("vllm bench serve --model Qwen/Qwen3-8B --dataset-name random --random-input-len 1024 "
             "--random-output-len 256 --num-prompts 400 --ignore-eos")
#: by the pull request's rule, the real minus the simulated median TTFT at the lowest load, simulated by replay
#: without a frontend latency (the run in DATA / NO_FRONTEND)
FRONTEND_LATENCY_MS = 9.775
#: names in the output directory: the loads, vLLM's linear fit, and vLLM's output directory (-o) for the runs
RATES = "rates.json"
LINEAR = "linear.json"
RUNS = "runs"
NO_FRONTEND = "sim-replay-no-frontend"


@dataclass(frozen=True)
class Recording:
    """The step log recorded during the real sweep, a file of a ServeCast release."""

    name: str
    url: str
    size: int
    sha256: str

    @property
    def log(self) -> str:
        """The plain step log, which vLLM's replay reads (it reads no gzip)."""
        return self.name.removesuffix(".gz")


RECORDING = Recording(
    name="qwen3-8b-a100-locked1200-steps.jsonl.gz",
    url="https://github.com/servecast/servecast/releases/download/v0.2.0/qwen3-8b-a100-locked1200-steps.jsonl.gz",
    size=10_501_629,
    sha256="394a529e81197a23d02c7a73dd58dfdc5603b9c33658ace63749fc1db4fec98d",
)


@dataclass(frozen=True)
class Arm:
    """One simulated sweep: vLLM's experiment name (-e), its name in the table, and its --simulation-config (None for
    linear, whose config is the fit in linear.json)."""

    name: str
    label: str
    config: str | None


ARMS = (
    Arm("sim-servecast", "ServeCast (no recording)", json.dumps({"timing": "servecast.vllm.TimingProvider"})),
    Arm("sim-linear", "linear (fitted to the recording)", None),
    Arm("sim-replay", "replay (the recording)",
        json.dumps({"timing": "replay", "timing_args": {"path": RECORDING.log}})),
)


def argv(arm: Arm, linear_config: str) -> list[str]:
    """The vLLM command that simulates an arm, run in the output directory."""
    return ["vllm", "bench", "sweep", "simulate", "--serve-cmd", SERVE_CMD, "--bench-cmd", BENCH_CMD,
            "--bench-params", RATES, "--frontend-latency-ms", f"{FRONTEND_LATENCY_MS:g}", "-o", RUNS, "-e", arm.name,
            "--simulation-config", arm.config if arm.config is not None else linear_config]


def shell_line(arm: Arm) -> str:
    """The same command as a line of shell, linear's config read from linear.json."""
    config = f"'{arm.config}'" if arm.config is not None else f'"$(cat {LINEAR})"'
    return (f'vllm bench sweep simulate --serve-cmd "{SERVE_CMD}" --bench-cmd "{BENCH_CMD}" --bench-params {RATES} '
            f"--frontend-latency-ms {FRONTEND_LATENCY_MS:g} -o {RUNS} -e {arm.name} --simulation-config {config}")


# vLLM's linear provider, fitted to the recording -------------------------------------------------------------

#: the provider prices a step as fixed_us + prefill_us_per_token P + decode_us_per_req D + decode_us_per_kv_token K
NAMES = ("fixed_us", "prefill_us_per_token", "decode_us_per_req", "decode_us_per_kv_token")


def features(step: dict[str, Any]) -> tuple[float, float, float, float]:
    """(1, P, D, K) of a step, as vLLM's LinearTimingProvider.estimate counts them: P the prefill tokens, D the
    decoding requests and K their KV tokens after the step."""
    k = sum(r["num_computed_tokens"] + r["num_scheduled_tokens"] for r in step["requests"] if not r["is_prefill"])
    return 1.0, float(step["num_prefill_tokens"]), float(step["num_decode_reqs"]), float(k)


def records(path: Path) -> Iterator[dict[str, Any]]:
    """The step log's records, from a plain or a gzipped file."""
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


@dataclass(frozen=True)
class LinearFit:
    """vLLM's linear provider fitted to a step log, and its error on the steps it was fitted to."""

    coefficients: dict[str, float]
    steps: int
    median_abs_error_pct: float

    def config(self) -> str:
        """The --simulation-config for vLLM's linear provider. The host time is 0, as in ServeCast's provider."""
        return json.dumps({"timing": "linear", "timing_args": self.coefficients | {"host_us": 0.0}})


def fit(rows: Sequence[tuple[tuple[float, ...], float]]) -> dict[str, float]:
    """The coefficients, from (features, device time in microseconds) of each step, by least squares on the relative
    error with coefficients that cannot be negative."""
    x = np.array([f for f, _ in rows], dtype=float)
    y = np.array([t for _, t in rows], dtype=float)
    if (y <= 0).any():
        raise ValueError("a step's recorded device time is not positive")
    coef, _ = nnls(x / y[:, None], np.ones(len(y)))
    return {name: float(c) for name, c in zip(NAMES, coef, strict=True)}


def fit_linear(path: Path) -> LinearFit:
    """vLLM's linear provider fitted in sample to a step log recorded with `record_step_timing`, the most favourable
    case for it. Steps that schedule no request are left out."""
    rows = [(features(r["step"]), 1e6 * r["cost"]["device_s"]) for r in records(path) if r["step"]["requests"]]
    if not rows:
        raise ValueError(f"{path}: no step schedules a request")
    coef = fit(rows)
    x = np.array([f for f, _ in rows])
    y = np.array([t for _, t in rows])
    err = 100 * (x @ np.array([coef[n] for n in NAMES]) - y) / y
    return LinearFit(coef, len(rows), float(np.median(np.abs(err))))


# the score --------------------------------------------------------------------------------------------------

#: the metrics both sides' summaries carry, by vLLM's key, named as `vllm bench serve` names them
METRICS = (
    ("mean_ttft_ms", "Mean TTFT"),
    ("median_ttft_ms", "Median TTFT"),
    ("p99_ttft_ms", "P99 TTFT"),
    ("mean_tpot_ms", "Mean TPOT"),
    ("request_throughput", "Request throughput"),
)
#: the metrics the pull request's validation and sensitivity tables report, for the GitHub table
POSTED = ("mean_ttft_ms", "p99_ttft_ms", "mean_tpot_ms")
LABEL = 36


def load_name(rate: str) -> str:
    """The load of a BENCH--load-X directory as its name writes it, such as 1.0."""
    return rate.rsplit("-", 1)[-1]


def real(sweep: Path) -> dict[str, list[dict[str, Any]]]:
    """Each load's real runs."""
    out = {}
    for rate in sorted(sweep.glob("BENCH--*")):
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(rate.glob("run=*.json"))]
        if runs:
            out[rate.name.removeprefix("BENCH--")] = runs
    return out


def simulated(arm: Path) -> dict[str, dict[str, Any]]:
    """Each load's simulated summary."""
    out = {}
    for rate in sorted(arm.glob("BENCH--*")):
        found = next(rate.glob("request_rate=*/summary.json"), None)
        if found is not None:
            doc = json.loads(found.read_text(encoding="utf-8"))
            out[rate.name.removeprefix("BENCH--")] = doc[0] if isinstance(doc, list) else doc
    return out


def loads() -> list[str]:
    """The loads of rates.json, by their benchmark name, such as load-0.3."""
    return [str(p["_benchmark_name"]) for p in json.loads((DATA / RATES).read_text(encoding="utf-8"))]


def complete(arm: Path) -> bool:
    """Whether vLLM wrote an arm's summary at every load."""
    return set(simulated(arm)) >= set(loads())


class Score:
    """The real sweep, the simulated runs in a directory (vLLM's -o), and their errors."""

    def __init__(self, runs: Path, shown: str, real_dir: Path = DATA / "sweep",
                 no_frontend: Path = DATA / NO_FRONTEND) -> None:
        self.shown = shown
        self.no_frontend = no_frontend
        self.runs = real(real_dir)
        self.loads = sorted(self.runs, key=lambda r: float(load_name(r)))
        self.ref = {r: {k: st.mean(float(x[k]) for x in self.runs[r]) for k, _ in METRICS} for r in self.loads}
        self.arms = {arm.label: simulated(runs / arm.name) for arm in ARMS}
        self.err = {
            label: {k: {r: 100 * (float(sim[r][k]) - self.ref[r][k]) / self.ref[r][k] for r in self.loads if r in sim}
                    for k, _ in METRICS}
            for label, sim in self.arms.items()
        }

    def cells(self, label: str, key: str) -> list[str]:
        """An arm's error at each load, then its mean |error| over the loads, as text ('-' where not run)."""
        done = self.err[label][key]
        out = [f"{done[r]:+.1f}" if r in done else "-" for r in self.loads]
        return [*out, f"{st.mean(abs(e) for e in done.values()):.1f}" if len(done) == len(self.loads) else "-"]

    def frontend(self) -> str:
        """The frontend latency the simulated runs were given, from their summaries."""
        values = {float(s["frontend_latency_ms"]) for sim in self.arms.values() for s in sim.values()
                  if "frontend_latency_ms" in s}
        return f"{values.pop():.3f} ms" if len(values) == 1 else "several values" if values else "not recorded"

    def setup(self) -> list[str]:
        """What was compared, in the pull request's words."""
        counts = "-".join(map(str, sorted({len(self.runs[r]) for r in self.loads})))
        return [
            f"{TITLE}; {WORKLOAD}",
            f"real: vllm bench sweep serve, the mean of {counts} runs at each load, shipped with ServeCast",
            f"simulated: vllm bench sweep simulate on the same files, frontend latency {self.frontend()}, "
            f"in {self.shown}",
        ]

    def rule(self) -> str | None:
        """The frontend latency by the pull request's rule, from the shipped replay run without it."""
        nofe = simulated(self.no_frontend)
        low = self.loads[0] if self.loads else None
        if low is None or low not in nofe:
            return None
        r_ms, s_ms = self.ref[low]["median_ttft_ms"], float(nofe[low]["median_ttft_ms"])
        return (f"frontend latency by the pull request's rule, real minus replay median TTFT at load {load_name(low)}: "
                f"{r_ms:.3f} - {s_ms:.3f} = {r_ms - s_ms:.3f} ms")

    def notes(self) -> list[str]:
        """Runs not done, requests not completed, and replay's lookups outside the recording."""
        out = []
        for arm, sim in zip(ARMS, self.arms.values(), strict=True):
            if not sim:
                out.append(f"{arm.label}: not run, no summaries in {arm.name}")
                continue
            for r in self.loads:
                want = int(self.runs[r][0]["completed"])
                if r in sim and (int(sim[r].get("completed", 0)) != want or sim[r].get("failed")):
                    out.append(f"{arm.label}: {sim[r].get('completed')} of {want} requests completed at load "
                               f"{load_name(r)}, {sim[r].get('failed')} failed")
            looked = sum(int(s.get("timing_lookups", 0)) for s in sim.values())
            outside = sum(int(s.get("timing_lookups_outside_range", 0)) for s in sim.values())
            if looked:
                out.append(f"{arm.label}: {outside:,} of {looked:,} step lookups outside the recorded range")
        return out

    def text(self) -> list[str]:
        """The table for a terminal."""
        rates = [f"{float(self.runs[r][0]['request_rate']):.3f}" for r in self.loads]
        lines = [*self.setup(), "simulated vs real, %", ""]
        lines.append(f"{'Load (fraction of saturated throughput)':<{LABEL}}"
                     + "".join(f"{load_name(r):>8}" for r in self.loads) + f"{'mean |err|':>12}")
        lines.append(f"{'  request rate, req/s':<{LABEL}}" + "".join(f"{x:>8}" for x in rates))
        for key, metric in METRICS:
            lines.append(metric)
            for label in self.arms:
                *each, mean = self.cells(label, key)
                lines.append(f"  {label:<{LABEL - 2}}" + "".join(f"{c:>8}" for c in each) + f"{mean:>12}")
        rule = self.rule()
        notes = self.notes()
        return [*lines, *(["", rule] if rule else []), *(["", *notes] if notes else [])]

    def markdown(self) -> list[str]:
        """The table for a GitHub comment, in the pull request's layout and with its metrics."""
        head = ["Load ρ (fraction of saturated throughput)", *(load_name(r) for r in self.loads), "mean \\|err\\|"]
        lines = [*self.setup(), "", "Simulated vs real, %:", "",
                 "| " + " | ".join(head) + " |", "|" + " --- |" * len(head)]
        for key, metric in (m for m in METRICS if m[0] in POSTED):
            for label in self.arms:
                lines.append(f"| {metric}, {label} | " + " | ".join(self.cells(label, key)) + " |")
        return lines
