"""Fit the `linear` timing provider of vLLM's simulator (pull request 61506) to each LLM's A100 probe, the same probe
the paper fitted its cost law to (cost law 2026-10, data/profiling/a100_sxm_40gb/d9cbf1d3). Runs without vLLM.

    python tools/vllm_sim/fit_linear.py tools/vllm_sim/results/linear_args_a100.json

The provider prices a step as fixed + prefill_us_per_token * P + decode_us_per_req * D + decode_us_per_kv_token * K,
with P the prefill tokens, D the decoding requests and K their KV length after the step. A probe cell gives the same
counts (q, nd and the mean of K, the convention ServeCast's beats use) and its mean measured step time. The fit is
least squares on the relative errors with the paper's weight per probe class and non-negative coefficients, the shape
of the paper's own fit; the whole step is device time, as in ServeCast's provider.
"""

from __future__ import annotations

import json
import sys
from importlib import resources
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import nnls

from servecast.calibrate.procedure import v2026_10 as procedure

PROBES = ("data", "profiling", "a100_sxm_40gb", "d9cbf1d3")
NAMES = ("fixed_us", "prefill_us_per_token", "decode_us_per_req", "decode_us_per_kv_token")


def fit(cells: list[dict[str, Any]]) -> tuple[dict[str, float], dict[str, float]]:
    """The provider's arguments in microseconds, and the training MAPE of each probe class."""
    weighted = procedure.reweight(cells, procedure.shares())
    x = np.array([[1.0, float(c["q"]), float(c["nd"]), float(np.mean(c["K"]))] for c in weighted])
    t = np.array([float(c["T"]) for c in weighted])
    w = np.sqrt(np.array([float(c["w"]) for c in weighted]))
    coef, _ = nnls(x * (w / t)[:, None], w)
    pred = x @ coef
    mape = {}
    for cls in sorted({c["cls"] for c in weighted}):
        idx = [i for i, c in enumerate(weighted) if c["cls"] == cls]
        mape[cls] = float(np.mean(np.abs(pred[idx] - t[idx]) / t[idx]) * 100)
    return {n: float(v) * 1e3 for n, v in zip(NAMES, coef, strict=True)}, mape


def main(out: Path) -> int:
    root = resources.files("servecast").joinpath(*PROBES)
    result: dict[str, Any] = {}
    for f in sorted(root.iterdir(), key=lambda p: p.name):
        doc = json.loads(f.read_text(encoding="utf-8"))
        args, mape = fit(doc["cells"])
        result[doc["llm"]] = {"timing_args": args, "training_mape_pct": mape, "cells": len(doc["cells"]),
                              "probe": f.name}
        print(f"{doc['llm']:40s} " + " ".join(f"{n} {v:9.3f}" for n, v in args.items())
              + "  MAPE " + " ".join(f"{k} {v:.1f}%" for k, v in mape.items()))
    out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
