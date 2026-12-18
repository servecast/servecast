"""A stand-in for `vllm bench sweep simulate`, for tests/test_cli_vllm.py: it parses the options ServeCast passes and
writes each load's summary.json where vLLM writes it, with the mean of the real runs at that load scaled by a factor
that depends on the timing provider. It refuses an existing experiment directory without --resume
and a missing one with it, as vLLM does.

    FAKE_VLLM_CALLS=<file>  appends each command line to the file
    FAKE_VLLM_FAIL=<name>   fails the experiment of that name (-e) after printing a line
"""

from __future__ import annotations

import argparse
import json
import os
import statistics as st
import sys
from pathlib import Path

from servecast import vllm_experiment as E

#: the factor each provider's fake times get, against the real run
FACTOR = {"servecast.vllm.TimingProvider": 1.02, "linear": 0.97, "replay": 1.0}


def main(argv: list[str]) -> int:
    if argv[:3] != ["bench", "sweep", "simulate"]:
        print(f"fake vllm: unsupported command {argv}", file=sys.stderr)
        return 2
    if os.environ.get("FAKE_VLLM_CALLS"):
        with open(os.environ["FAKE_VLLM_CALLS"], "a", encoding="utf-8") as f:
            f.write(json.dumps(argv) + "\n")
    ap = argparse.ArgumentParser()
    for option in ("--serve-cmd", "--bench-cmd", "--bench-params", "--simulation-config", "-o", "-e"):
        ap.add_argument(option, required=True)
    ap.add_argument("--frontend-latency-ms", type=float, default=0.0)
    ap.add_argument("--resume", action="store_true")
    a = ap.parse_args(argv[3:])
    if os.environ.get("FAKE_VLLM_FAIL") == a.e:
        print("fake vllm: the simulated engine failed", flush=True)
        return 1
    experiment = Path(a.o) / a.e
    if a.resume and not experiment.exists():
        print(f"ValueError: Cannot resume from non-existent experiment_dir={experiment}", file=sys.stderr)
        return 1
    if not a.resume and experiment.exists():
        print(f"ValueError: Cannot overwrite existing experiment_dir={experiment}", file=sys.stderr)
        return 1
    factor = FACTOR[json.loads(a.simulation_config)["timing"]]
    runs = E.real(E.DATA / "sweep")
    for params in json.loads(Path(a.bench_params).read_text(encoding="utf-8")):
        name, rate = params["_benchmark_name"], params["request_rate"]
        out = experiment / f"BENCH--{name}" / f"request_rate={rate}" / "summary.json"
        if out.exists():
            continue
        real = runs[name]
        summary = {k: st.mean(float(r[k]) for r in real) * factor for k, _ in E.METRICS} | {
            "request_rate": rate, "completed": real[0]["completed"], "failed": 0,
            "frontend_latency_ms": a.frontend_latency_ms}
        if factor == 1.0:
            summary |= {"timing_lookups": 100, "timing_lookups_outside_range": 0}
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps([summary]), encoding="utf-8")
        print(f"[DONE] {out.parent.parent}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
