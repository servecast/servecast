"""Each simulated arm of a sweep against the real one, as vLLM pull request 61506's validation table compares them: for
each rate and metric, simulated minus real over real, in %, the real value being the mean of its runs; then each arm's
mean |error| over the rates.

    python tools/vllm_sim/qwen3_8b_a100/score.py locked1200     # results/locked1200 beside this script
    python tools/vllm_sim/qwen3_8b_a100/score.py <directory>    # any sweep directory with the same layout

Standard library only. The real sweep is <directory>/sweep, run=<i>.json for each rate; every <directory>/sim-* is a
simulated arm, request_rate=<r>/summary.json for each rate.
"""

from __future__ import annotations

import argparse
import json
import statistics as st
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
#: the metrics both sides' summaries carry, by vLLM's key (a simulated sweep's summary has no end-to-end latency)
METRICS = (("mean_ttft_ms", "TTFT mean"), ("median_ttft_ms", "TTFT median"), ("p99_ttft_ms", "TTFT P99"),
           ("mean_tpot_ms", "TPOT mean"), ("request_throughput", "throughput, requests per second"),
           ("output_throughput", "output tokens per second"))


def real(sweep: Path) -> dict[str, dict[str, float]]:
    """Each rate's metrics, the mean of its runs."""
    out = {}
    for rate in sorted(sweep.glob("BENCH--*")):
        runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(rate.glob("run=*.json"))]
        if runs:
            out[rate.name.removeprefix("BENCH--")] = {k: st.mean(float(r[k]) for r in runs) for k, _ in METRICS}
    return out


def simulated(arm: Path) -> dict[str, dict[str, float]]:
    """Each rate's metrics, from its summary."""
    out = {}
    for rate in sorted(arm.glob("BENCH--*")):
        found = next(rate.glob("request_rate=*/summary.json"), None)
        if found is not None:
            doc = json.loads(found.read_text(encoding="utf-8"))
            out[rate.name.removeprefix("BENCH--")] = doc[0] if isinstance(doc, list) else doc
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("sweep", help="a sweep directory, or the name of one under results/ beside this script")
    a = ap.parse_args(argv)
    d = Path(a.sweep) if Path(a.sweep).is_dir() else HERE / "results" / a.sweep
    if not (d / "sweep").is_dir():
        print(f"{d}: no real sweep (sweep/) to compare with", file=sys.stderr)
        return 2
    ref = real(d / "sweep")
    rates = sorted(ref, key=lambda r: float(r.rsplit("-", 1)[-1]))
    arms = {p.name.removeprefix("sim-"): simulated(p) for p in sorted(d.glob("sim-*")) if p.is_dir()}
    width = max(len(a) for a in arms) + 2 if arms else 10
    for key, label in METRICS:
        print(f"\n{label}: simulated minus real over real, %")
        print(f"{'arm':<{width}}" + "".join(f"{r.rsplit('-', 1)[-1]:>8}" for r in rates) + f"{'mean |e|':>10}")
        for arm, sim in arms.items():
            errors = [100 * (float(sim[r][key]) - ref[r][key]) / ref[r][key] if r in sim else None for r in rates]
            done = [abs(e) for e in errors if e is not None]
            cells = "".join(f"{e:>+8.1f}" if e is not None else f"{'-':>8}" for e in errors)
            mean = f"{st.mean(done):>10.1f}" if len(done) == len(rates) else f"{'(' + str(len(done)) + ' rates)':>10}"
            print(f"{arm:<{width}}{cells}{mean}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
