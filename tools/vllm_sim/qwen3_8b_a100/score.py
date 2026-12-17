"""The Qwen3-8B experiment's simulated runs against the real A100 sweep, in the layout of vLLM pull request 61506's
sensitivity table: the same 400 requests (random 1024/256, Poisson arrivals) at each load, a column per load. For each
load and metric the error is the simulated value minus the real one, over the real one, in %, the real value being the
mean of its runs; the last column is the mean |error| over the loads.

    python tools/vllm_sim/qwen3_8b_a100/score.py                # the committed runs, in results/locked1200
    python tools/vllm_sim/qwen3_8b_a100/score.py rerun          # runs simulated into rerun/ (vLLM's -o rerun)
    python tools/vllm_sim/qwen3_8b_a100/score.py --markdown     # mean TTFT, P99 TTFT and TPOT for a GitHub comment

A directory of runs holds sim-servecast (ServeCast's provider, with no recording of Qwen3-8B), sim-linear (vLLM's
linear provider fitted to the recording, linear.json) and sim-replay (vLLM's replay of the recording), each with
request_rate=<r>/summary.json for each load. The real sweep is its sweep/, with run=<i>.json for each load, or
results/locked1200/sweep when it has none. sim-replay-no-frontend, replay run without the frontend latency, gives
that latency by the pull request's rule. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
#: the committed real sweep and the committed simulated runs
RESULTS = HERE / "results" / "locked1200"
#: the simulated runs, by directory, and their name in the table
ARMS = (
    ("sim-servecast", "ServeCast (no recording)"),
    ("sim-linear", "linear (fitted to the recording)"),
    ("sim-replay", "replay (the recording)"),
)
#: replay without the frontend latency, from which the pull request's rule takes that latency
NO_FRONTEND = "sim-replay-no-frontend"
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
#: what each sweep directory measured
CLOCKS = {"locked1200": "SM clock locked at 1200 MHz", "default": "default SM clock"}
LABEL = 36


def load_name(rate: str) -> str:
    """The load of a BENCH--load-<x> directory as its name writes it, such as 1.0."""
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


class Score:
    """The real sweep, the simulated runs and their errors."""

    def __init__(self, d: Path) -> None:
        self.dir = d
        self.real_dir = d / "sweep" if (d / "sweep").is_dir() else RESULTS / "sweep"
        self.runs = real(self.real_dir)
        self.loads = sorted(self.runs, key=lambda r: float(load_name(r)))
        self.ref = {r: {k: st.mean(float(x[k]) for x in self.runs[r]) for k, _ in METRICS} for r in self.loads}
        self.arms = {label: simulated(d / name) for name, label in ARMS}
        self.err = {
            label: {k: {r: 100 * (float(sim[r][k]) - self.ref[r][k]) / self.ref[r][k] for r in self.loads if r in sim}
                    for k, _ in METRICS}
            for label, sim in self.arms.items()
        }

    def cells(self, label: str, key: str, sign: str = "+") -> list[str]:
        """An arm's error at each load, then its mean |error| over the loads, as text ('-' where not run)."""
        done = self.err[label][key]
        out = [f"{done[r]:{sign}.1f}" if r in done else "-" for r in self.loads]
        return [*out, f"{st.mean(abs(e) for e in done.values()):.1f}" if len(done) == len(self.loads) else "-"]

    def frontend(self) -> str:
        """The frontend latency the simulated runs were given, from their summaries."""
        values = {float(s["frontend_latency_ms"]) for sim in self.arms.values() for s in sim.values()
                  if "frontend_latency_ms" in s}
        return f"{values.pop():.3f} ms" if len(values) == 1 else "several values" if values else "not recorded"

    def setup(self) -> list[str]:
        """What was compared, in the pull request's words."""
        counts = "-".join(map(str, sorted({len(self.runs[r]) for r in self.loads})))
        clock = CLOCKS.get(self.real_dir.parent.name, self.real_dir.parent.name)
        return [
            f"Qwen3-8B on one A100-SXM4-40GB, {clock}; 400 requests, random 1024/256, Poisson arrivals",
            f"real: vllm bench sweep serve, the mean of {counts} runs at each load, in {shown(self.real_dir)}",
            f"simulated: vllm bench sweep simulate on the same files, frontend latency {self.frontend()}, "
            f"in {shown(self.dir)}",
        ]

    def rule(self) -> str | None:
        """The frontend latency by the pull request's rule, from replay without it, if that run is there."""
        here = self.dir / NO_FRONTEND
        nofe = simulated(here if here.is_dir() else self.real_dir.parent / NO_FRONTEND)
        low = self.loads[0] if self.loads else None
        if low is None or low not in nofe:
            return None
        r_ms, s_ms = self.ref[low]["median_ttft_ms"], float(nofe[low]["median_ttft_ms"])
        return (f"frontend latency by the pull request's rule, real minus replay median TTFT at load {load_name(low)}: "
                f"{r_ms:.3f} - {s_ms:.3f} = {r_ms - s_ms:.3f} ms")

    def notes(self) -> list[str]:
        """Runs not done, requests not completed, and replay's lookups outside the recording."""
        out = []
        for (name, label), sim in zip(ARMS, self.arms.values(), strict=True):
            if not sim:
                out.append(f"{label}: not run yet, no summaries in {name}")
                continue
            for r in self.loads:
                want = int(self.runs[r][0]["completed"])
                if r in sim and (int(sim[r].get("completed", 0)) != want or sim[r].get("failed")):
                    out.append(f"{label}: {sim[r].get('completed')} of {want} requests completed at load "
                               f"{load_name(r)}, {sim[r].get('failed')} failed")
            looked = sum(int(s.get("timing_lookups", 0)) for s in sim.values())
            outside = sum(int(s.get("timing_lookups_outside_range", 0)) for s in sim.values())
            if looked:
                out.append(f"{label}: {outside:,} of {looked:,} step lookups outside the recorded range")
        return out

    def text(self) -> list[str]:
        """The table for a terminal."""
        rates = " ".join(f"{float(self.runs[r][0]['request_rate']):.3f}" for r in self.loads)
        lines = [*self.setup(), "simulated vs real, %", ""]
        lines.append(f"{'Load (fraction of saturated throughput)':<{LABEL}}"
                     + "".join(f"{load_name(r):>8}" for r in self.loads) + f"{'mean |err|':>12}")
        lines.append(f"{'  request rate, req/s':<{LABEL}}" + "".join(f"{x:>8}" for x in rates.split()))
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
                lines.append(f"| {metric}, {label} | " + " | ".join(self.cells(label, key, "+")) + " |")
        return lines


def shown(path: Path) -> str:
    """A directory as the tables name it, relative to this script's folder when it is inside it."""
    try:
        return str(path.resolve().relative_to(HERE))
    except ValueError:
        return str(path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="?", default=str(RESULTS),
                    help="the directory of the simulated runs (default: the committed ones, results/locked1200)")
    ap.add_argument("--markdown", action="store_true", help="print the table as GitHub markdown")
    a = ap.parse_args(argv)
    d = Path(a.runs)
    if not d.is_dir():
        print(f"{d}: no such directory of simulated runs", file=sys.stderr)
        return 2
    score = Score(d)
    if not score.runs:
        print(f"{score.real_dir}: no real sweep (BENCH--*/run=*.json) to compare with", file=sys.stderr)
        return 2
    print("\n".join(score.markdown() if a.markdown else score.text()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
