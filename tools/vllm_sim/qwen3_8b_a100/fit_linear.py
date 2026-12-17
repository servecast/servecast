"""vLLM's `linear` timing provider fitted to a step log recorded with `record_step_timing`, here the real sweep's own
recording, so the fit is in sample, the most favourable case for the provider. vLLM ships the provider and no fitter;
this fits it as tools/vllm_sim/fit_linear.py fits it to a probe, by least squares on the relative error with
coefficients that cannot be negative.

    python tools/vllm_sim/qwen3_8b_a100/fit_linear.py <steps.jsonl or steps.jsonl.gz> > linear.json

It prints the simulation config that `--simulation-config` takes, and the in-sample error on stderr. The provider prices
a step as fixed_us + prefill_us_per_token P + decode_us_per_req D + decode_us_per_kv_token K, with P the prefill tokens,
D the decoding requests and K their KV tokens after the step, counted as vLLM's LinearTimingProvider.estimate counts
them. The fit is to the recorded device time, and the host time is 0, as in ServeCast's provider. A step that schedules
no request is left out.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls

NAMES = ("fixed_us", "prefill_us_per_token", "decode_us_per_req", "decode_us_per_kv_token")


def features(step: dict[str, Any]) -> tuple[float, float, float, float]:
    """(1, P, D, K) of a step, as vLLM's LinearTimingProvider.estimate counts them."""
    k = sum(r["num_computed_tokens"] + r["num_scheduled_tokens"] for r in step["requests"] if not r["is_prefill"])
    return 1.0, float(step["num_prefill_tokens"]), float(step["num_decode_reqs"]), float(k)


def records(path: Path) -> Iterator[dict[str, Any]]:
    """The step log's records, from a plain or a gzipped file."""
    with (gzip.open(path, "rt", encoding="utf-8") if path.suffix == ".gz" else path.open(encoding="utf-8")) as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def fit(rows: Sequence[tuple[tuple[float, ...], float]]) -> dict[str, float]:
    """The coefficients, from (features, device time in microseconds) of each step."""
    x = np.array([f for f, _ in rows], dtype=float)
    y = np.array([t for _, t in rows], dtype=float)
    if (y <= 0).any():
        raise ValueError("a step's recorded device time is not positive")
    coef, _ = nnls(x / y[:, None], np.ones(len(y)))
    return {name: float(c) for name, c in zip(NAMES, coef, strict=True)}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("steps", type=Path, help="the step log, plain or gzipped")
    a = ap.parse_args(argv)
    rows = [(features(r["step"]), 1e6 * r["cost"]["device_s"]) for r in records(a.steps) if r["step"]["requests"]]
    if not rows:
        print(f"{a.steps}: no step schedules a request", file=sys.stderr)
        return 2
    coef = fit(rows)
    print(json.dumps({"timing": "linear", "timing_args": coef | {"host_us": 0.0}}))
    x = np.array([f for f, _ in rows])
    y = np.array([t for _, t in rows])
    err = 100 * (x @ np.array([coef[n] for n in NAMES]) - y) / y
    print(f"fitted to {len(rows):,} steps; in sample, median |error| {np.median(np.abs(err)):.1f} %", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
