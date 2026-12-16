"""Calibration procedure 2026-12: the staircase law (cost law 2026-12) fitted once per GPU, on synthetic models.
FROZEN: never edit; a change is a new id.

The profiling data are the synthetic models' GEMMs timed alone, each with the tile and split-K cuBLAS ran it with, and
their steps served by the real engine at one locked clock: decode-only steps, and steps with one prefill chunk. The
procedure fits in three stages, each on what the previous one fixed:

1. the GEMM constants (BW, P, p, t0), by least squares on the log of the time, over the GEMMs timed at rows within
   the CUDA-graph sizes whose shape is not held out; the eager constants the same way over the GEMMs timed above them;
2. the decode-only form, by least squares on the relative error of the decode-only steps, their GEMMs priced by 1.;
3. the form with prefill, by least squares on the relative error of the steps with a chunk, their GEMMs priced by 1.
   and their KV read once by 2.'s c_kv.

The tile table the law reads is the fitted GEMMs' own, in the data's order.
"""

from __future__ import annotations

import bisect
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from scipy.optimize import least_squares

from servecast.core.gpus import Gpu
from servecast.model.geometry import Geometry
from servecast.model.law import v2026_12 as law

NAMES = law.NAMES
#: the GEMM fit's start and bounds, (BW in TB/s, P in TFLOP/s, p, t0 in us)
GEMM_START = (1.3, 230.0, 2.0, 3.0)
GEMM_BOUNDS = ((0.3, 50.0, 1.0, 0.0), (2.0, 400.0, 20.0, 50.0))


def geometry_of(model: Mapping[str, Any]) -> Geometry:
    """A profiled synthetic model's geometry."""
    h_kv = int(model["h_kv"])
    return Geometry(str(model["llm"]), n_layers=int(model["n_layers"]), d_model=int(model["d_model"]),
                    d_ff=int(model["d_ff"]), d_kv=h_kv * int(model["head_dim"]), h_kv=h_kv,
                    n_heads=int(model["n_heads"]), vocab=int(model["vocab"]), max_context=0)


def fitted_gemms(rows: Sequence[Sequence[Any]]) -> list[Sequence[Any]]:
    """The GEMMs whose shape is not held out, in the data's order."""
    return [r for r in rows if not r[8]]


def tile_rows(rows: Sequence[Sequence[Any]]) -> list[list[int]]:
    """The law's tile table: [rows m, weight n, weight k, tile along n, tile along m, split-K parts]."""
    return [[int(r[3]), int(r[1]), int(r[2]), int(r[5]), int(r[6]), int(r[7])] for r in rows]


def fit_gemm(rows: Sequence[Sequence[Any]], sms: int) -> Any:
    """Stage 1: least squares on the log time of the GEMMs given."""
    log_us = np.log([float(r[4]) for r in rows])

    def resid(theta: Any) -> np.ndarray:  # the solver's array
        return np.log([law.gemm_us(theta, int(r[1]), int(r[2]), int(r[3]), (int(r[5]), int(r[6]), int(r[7])), sms)
                       for r in rows]) - log_us

    return least_squares(resid, GEMM_START, bounds=GEMM_BOUNDS)


class Gemms:
    """A step's GEMMs in ms, priced with the fitted constants as the fit prices them."""

    def __init__(self, graph: Sequence[float], eager: Sequence[float], tiles: Mapping[str, Any], sms: int) -> None:
        self.graph, self.eager, self.sms = list(graph), list(eager), int(sms)
        self.graph_tiles, self.eager_tiles = law.TileTable(tiles["graph"]), law.TileTable(tiles["eager"])
        self.timed = sorted({int(row[0]) for row in tiles["eager"]})

    def _layers_us(self, theta: Sequence[float], tiles: Callable[[int, int, int], law.Tile], spec: Geometry,
                   rows: int) -> float:
        sh = law.shapes(spec)
        return sum(law.gemm_us(theta, *sh[g], rows, tiles(*sh[g], rows), self.sms) for g in law.LAYER_GEMMS)

    def _eager_us(self, spec: Geometry, rows: int, largest: int) -> float:
        return self._layers_us(self.eager, self.graph_tiles if rows <= largest else self.eager_tiles, spec, rows)

    def ms(self, spec: Geometry, tokens: int, requests: int, captures: Sequence[int]) -> float:
        """The layers' GEMMs for `tokens` rows (in the captured graph at or above them, eager above the largest, a
        row count not timed priced between the timed ones around it) and the vocabulary projection's."""
        largest = captures[-1]
        if tokens <= largest:
            m = captures[bisect.bisect_left(captures, tokens)]
            body = self._layers_us(self.graph, self.graph_tiles, spec, m)
        elif tokens in self.timed:
            body = self._eager_us(spec, tokens, largest)
        else:
            points = [largest, *self.timed]
            i = min(max(bisect.bisect_left(points, tokens), 1), len(points) - 1)
            lo, hi = points[i - 1], points[i]
            a, b = self._eager_us(spec, lo, largest), self._eager_us(spec, hi, largest)
            body = a + (tokens - lo) / (hi - lo) * (b - a)
        n, k = law.shapes(spec)["lm_head"]
        head = law.gemm_us(self.graph, n, k, requests, self.graph_tiles(n, k, requests), self.sms)
        return (spec.n_layers * body + head) / 1000


def decode_features(spec: Geometry, nd: int, context: float) -> list[float]:
    return [1.0, spec.n_layers, context * spec.kv_bytes_per_token / 1e9, nd * spec.n_layers, nd]


def mixed_features(spec: Geometry, q: int, earlier: int, nd: int, context: float) -> list[float]:
    head = spec.d_kv // spec.h_kv
    tflop = 4 * spec.n_layers * spec.n_heads * head * (q * earlier + q * (q + 1) / 2) / 1e12
    once = context * spec.kv_bytes_per_token / 1e9
    tokens = q + nd
    return [1.0, spec.n_layers, tflop, once * (spec.n_heads - spec.h_kv) / spec.h_kv, tokens * spec.n_layers, tokens]


def _relative_lstsq(x: Sequence[Sequence[float]], ms: Sequence[float], known: Sequence[float]) -> np.ndarray:
    t = np.array(ms, dtype=float)
    a = np.array(x, dtype=float)
    return np.linalg.lstsq(a / t[:, None], (t - np.array(known, dtype=float)) / t, rcond=None)[0]


def _priced(profiling: Mapping[str, Any], values: Sequence[float], tiles: Mapping[str, Any],
            sms: int) -> tuple[list[float], list[float]]:
    """Every step's price under `values`, and its measured time: decode-only steps first, then the others."""
    data = profiling["steps"]
    specs = {key: geometry_of(m) for key, m in data["models"].items()}
    caps = {key: sorted(int(s) for s in m["capture_sizes"]) for key, m in data["models"].items()}
    gemms = Gemms(values[0:4], values[4:8], tiles, sms)
    b1, m2, c_kv = np.array(values[8:13]), np.array(values[13:19]), float(values[10])
    price, measured = [], []
    for key, _family, nd, context, ms in data["decode"]:
        spec = specs[key]
        price.append(gemms.ms(spec, nd, nd, caps[key]) + float(np.dot(b1, decode_features(spec, nd, context))))
        measured.append(float(ms))
    for key, _family, q, earlier, nd, context, ms in data["mixed"]:
        spec = specs[key]
        once = context * spec.kv_bytes_per_token / 1e9
        price.append(gemms.ms(spec, q + nd, nd + 1, caps[key]) + c_kv * once
                     + float(np.dot(m2, mixed_features(spec, q, earlier, nd, context))))
        measured.append(float(ms))
    return price, measured


def check(profiling: Mapping[str, Any]) -> None:
    """Refuse data the fit cannot calibrate from."""
    data = profiling.get("steps")
    if data is None:
        raise ValueError("the staircase law is fitted on steps profiling data (GEMMs timed alone and steps)")
    unknown = sorted({str(r[0]) for r in (*data["decode"], *data["mixed"])} - set(data["models"]))
    if unknown:
        raise ValueError(f"steps of model(s) the data do not describe: {', '.join(unknown)}")
    if len(fitted_gemms(data["gemm_graph"])) < 4 or len(fitted_gemms(data["gemm_eager"])) < 4:
        raise ValueError("fewer than four GEMMs to fit a set of GEMM constants on")


def fit(profiling: Mapping[str, Any], gpu: Gpu) -> dict[str, Any]:
    """The GPU's calibration from its synthetic models' GEMMs and steps."""
    check(profiling)
    data, sms = profiling["steps"], int(gpu.n_sm)
    graph_rows, eager_rows = fitted_gemms(data["gemm_graph"]), fitted_gemms(data["gemm_eager"])
    graph, eager = fit_gemm(graph_rows, sms), fit_gemm(eager_rows, sms)
    tiles = {"sms": sms, "graph": tile_rows(graph_rows), "eager": tile_rows(eager_rows)}
    specs = {key: geometry_of(m) for key, m in data["models"].items()}
    caps = {key: sorted(int(s) for s in m["capture_sizes"]) for key, m in data["models"].items()}
    gemms = Gemms(graph.x, eager.x, tiles, sms)
    b1 = _relative_lstsq([decode_features(specs[k], nd, c) for k, _f, nd, c, _ms in data["decode"]],
                         [ms for *_, ms in data["decode"]],
                         [gemms.ms(specs[k], nd, nd, caps[k]) for k, _f, nd, _c, _ms in data["decode"]])
    c_kv = float(b1[2])
    m2 = _relative_lstsq([mixed_features(specs[k], q, e, nd, c) for k, _f, q, e, nd, c, _ms in data["mixed"]],
                         [ms for *_, ms in data["mixed"]],
                         [gemms.ms(specs[k], q + nd, nd + 1, caps[k]) + c_kv * c * specs[k].kv_bytes_per_token / 1e9
                          for k, _f, q, e, nd, c, _ms in data["mixed"]])
    values = [float(x) for x in (*graph.x, *eager.x, *b1, *m2)]
    reference = float(profiling["reference_mhz"])
    return {"names": list(NAMES), "values": values, "success": bool(graph.success and eager.success),
            "evaluations": int(graph.nfev + eager.nfev), "cells": len(data["decode"]) + len(data["mixed"]),
            "reference_mhz": reference, "peak_fraction": reference / float(gpu.boost_sm_mhz), "gemm_tiles": tiles,
            "fitted_on": [str(m["llm"]) for m in data["models"].values()]}


def training_error(profiling: Mapping[str, Any], result: Mapping[str, Any], gpu: Gpu) -> dict[str, float]:
    """The steps' absolute percentage errors under the fit's values, averaged (each step weighs the same, as in the
    fit) and their largest, in %."""
    price, measured = _priced(profiling, result["values"], result["gemm_tiles"], int(gpu.n_sm))
    errors = [abs(p - t) / t for p, t in zip(price, measured, strict=True)]
    return {"mape": round(100 * sum(errors) / len(errors), 3), "max": round(100 * max(errors), 3)}
