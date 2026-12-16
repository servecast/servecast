"""Cost law 2026-12, `staircase`: calibrated once per GPU on synthetic models, each GEMM priced in the tiles and waves
the GPU runs it in. FROZEN: never edit; a change is a new id.

The 2026-11 law prices the layer GEMMs as one roofline whose arithmetic time grows linearly with the rows. A beat's
time does not grow that way: it steps up where vLLM pads the batch to its next CUDA-graph size and cuBLAS starts
another row of tiles or another wave of tiles over the SMs. This law prices each GEMM on its own, with its tiles:

    G(n, k, m) = t0 + (t_mem^p + t_cmp^p)^(1/p)                       a smooth maximum of memory and arithmetic time
    t_mem = 2 (n k + m k + m n) / BW                                  weights, input and output, in 16-bit elements
    t_cmp = ceil(blocks / S) (2 t_n t_m k / s) / (P / S)              the waves of tiles on the busiest of S SMs
    blocks = ceil(n / t_n) ceil(m / t_m) s

for an n x k weight times m rows, (t_n, t_m, s) the tile and split-K cuBLAS runs the shape with and S the GPU's SMs.
The tiles come from the calibration's table of timed shapes: the nearest one in log n and log k, at the same rows or
at the next timed rows. Inside a CUDA graph the GEMMs run at the captured size at or above the beat's tokens, with
(BW, P, p, t0); above the largest captured size they run eager, with their own four constants, and a row count that
was not timed is priced on the straight line between the two timed ones around it.

A beat that only decodes:

    T = L sum_i G(n_i, k_i, M) + G(V, d, n_d) + a0 + a1 L + c_kv kv K + n_d (r1 L + r0)

and a beat with prefill chunks:

    T = L sum_i G(n_i, k_i, M) + G(V, d, R) + a0_mix + a1_mix L + c_attn A + c_kv kv K (1 + c_reread / c_kv (g - 1))
        + N (r1_mix L + r0_mix)

with i the layer's four GEMMs (qkv, o, gate_up, down), L the layers, V the vocabulary, d the width, R the logit rows
(one per request), n_d the decoding requests, kv the KV bytes per token, K their contexts before the beat summed, g the
query heads per KV head (in a beat with prefill the decodes' KV is read once, and again by part of the other query
heads of each group), N the tokens the beat computes and A = 4 L H_q d_h sum q (e + (q + 1) / 2) / 1e12 the chunks'
causal attention work in TFLOP (q tokens after e already computed). The latencies are in ms at the calibration clock;
the law is not scaled to another clock.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from servecast.core.gpus import Gpu
from servecast.model.geometry import Geometry
from servecast.model.law.v2026_10 import CAPTURE_SIZES

NAMES = ("bw", "peak", "p", "t0",                                      # GEMMs in a CUDA graph
         "bw_eager", "peak_eager", "p_eager", "t0_eager",              # GEMMs above the largest captured size
         "a0", "a1", "c_kv", "r1", "r0",                               # a beat that only decodes
         "a0_mix", "a1_mix", "c_attn", "c_reread", "r1_mix", "r0_mix")  # a beat with prefill chunks
#: the calibration entries the law reads besides its parameters
TABLES = ("gemm_tiles",)
#: the clock takes the engine's CUDA-graph capture sizes
READS_CAPTURE_SIZES = True
#: the attention projections are priced by their own shapes, so the query width need not be the hidden size
ANY_QUERY_WIDTH = True
LAYER_GEMMS = ("qkv", "o", "gate_up", "down")

Tile = tuple[int, int, int]


def shapes(spec: Geometry) -> dict[str, tuple[int, int]]:
    """Each GEMM's weight, (n, k): the layer's four and the vocabulary projection."""
    head = spec.d_kv // spec.h_kv
    q = spec.n_heads * head
    return {"qkv": (q + 2 * spec.d_kv, spec.d_model), "o": (spec.d_model, q), "gate_up": (2 * spec.d_ff, spec.d_model),
            "down": (spec.d_model, spec.d_ff), "lm_head": (spec.vocab, spec.d_model)}


def gemm_us(theta: Sequence[float], n: int, k: int, m: int, tile: Tile, sms: int) -> float:
    """G(n, k, m) in microseconds, with theta = (BW in TB/s, P in TFLOP/s, p, t0 in us)."""
    bw, peak, p, t0 = theta
    t_n, t_m, split = tile
    most = math.ceil(math.ceil(n / t_n) * math.ceil(m / t_m) * split / sms)
    t_mem = 2 * (n * k + m * k + m * n) / (bw * 1e6)
    t_cmp = most * (2 * t_n * t_m * k / split) / (peak * 1e6 / sms)
    return t0 + (t_mem ** p + t_cmp ** p) ** (1 / p)


class TileTable:
    """The tile of a shape: that of the nearest timed shape (log n, log k) at the same rows, or at the next timed rows
    (the largest timed rows above them all)."""

    def __init__(self, rows: Sequence[Sequence[int]]) -> None:
        self.by_m: dict[int, list[tuple[float, float, Tile]]] = {}
        for m, n, k, t_n, t_m, split in rows:
            self.by_m.setdefault(int(m), []).append((math.log(int(n)), math.log(int(k)),
                                                     (int(t_n), int(t_m), int(split))))
        self.ms = sorted(self.by_m)

    def __call__(self, n: int, k: int, m: int) -> Tile:
        at = self.ms[min(bisect.bisect_left(self.ms, m), len(self.ms) - 1)]
        ln, lk = math.log(n), math.log(k)
        return min(self.by_m[at], key=lambda x: (x[0] - ln) ** 2 + (x[1] - lk) ** 2)[2]


class Prices:
    """The law's prices for one LLM, in ms, cached by rows. PURE."""

    def __init__(self, theta: Sequence[float], spec: Geometry, sms: int, tiles: Mapping[str, Any],
                 capture_sizes: Sequence[int]) -> None:
        self.th = [float(x) for x in theta]
        self.spec, self.sms, self.shapes = spec, int(sms), shapes(spec)
        self.captures = sorted(int(s) for s in capture_sizes)
        self.graph_tiles, self.eager_tiles = TileTable(tiles["graph"]), TileTable(tiles["eager"])
        self.timed = sorted({int(row[0]) for row in tiles["eager"]})
        self._body: dict[tuple[str, int], float] = {}
        self._head: dict[int, float] = {}

    def _eager_us(self, rows: int) -> float:
        """One layer's four GEMMs, eager, with the tiles timed at `rows` (the graph's at its largest size)."""
        tiles = self.graph_tiles if self.captures and rows <= self.captures[-1] else self.eager_tiles
        return sum(gemm_us(self.th[4:8], *self.shapes[g], rows, tiles(*self.shapes[g], rows), self.sms)
                   for g in LAYER_GEMMS)

    def body_ms(self, rows: int) -> float:
        """The layers' GEMMs for a beat of `rows` tokens."""
        graph = bool(self.captures) and rows <= self.captures[-1]
        m = self.captures[bisect.bisect_left(self.captures, rows)] if graph else rows
        key = ("graph" if graph else "eager", m)
        if key not in self._body:
            if graph:
                us = sum(gemm_us(self.th[0:4], *self.shapes[g], m, self.graph_tiles(*self.shapes[g], m), self.sms)
                         for g in LAYER_GEMMS)
            elif m not in self.timed:
                points = [self.captures[-1] if self.captures else 512, *self.timed]
                i = min(max(bisect.bisect_left(points, m), 1), len(points) - 1)
                lo, hi = points[i - 1], points[i]
                a, b = self._eager_us(lo), self._eager_us(hi)
                us = a + (m - lo) / (hi - lo) * (b - a)
            else:
                us = sum(gemm_us(self.th[4:8], *self.shapes[g], m, self.eager_tiles(*self.shapes[g], m), self.sms)
                         for g in LAYER_GEMMS)
            self._body[key] = self.spec.n_layers * us / 1000
        return self._body[key]

    def head_ms(self, rows: int) -> float:
        """The vocabulary projection, one row per request, after the graph."""
        if rows not in self._head:
            n, k = self.shapes["lm_head"]
            self._head[rows] = gemm_us(self.th[0:4], n, k, rows, self.graph_tiles(n, k, rows), self.sms) / 1000
        return self._head[rows]

    def decode_ms(self, context: int, nd: int) -> float:
        """A beat of `nd` decoding requests whose contexts before the beat sum to `context`."""
        a0, a1, c_kv, r1, r0 = self.th[8:13]
        s = self.spec
        return (a0 + a1 * s.n_layers + self.body_ms(nd) + self.head_ms(nd)
                + context * s.kv_bytes_per_token / 1e9 * c_kv + nd * (r1 * s.n_layers + r0))

    def mixed_ms(self, chunks: Sequence[tuple[int, int]], context: int, nd: int) -> float:
        """A beat with prefill chunks (tokens, tokens computed before) and `nd` decoding requests."""
        a0, a1, c_attn, c_reread, r1, r0 = self.th[13:19]
        c_kv, s = self.th[10], self.spec
        head = s.d_kv // s.h_kv
        tokens = sum(q for q, _ in chunks) + nd
        tflop = sum(4 * s.n_layers * s.n_heads * head * (q * e + q * (q + 1) / 2) for q, e in chunks) / 1e12
        once = context * s.kv_bytes_per_token / 1e9
        return (a0 + a1 * s.n_layers + self.body_ms(tokens) + self.head_ms(len(chunks) + nd)
                + c_attn * tflop + c_kv * once + c_reread * once * (s.n_heads - s.h_kv) / s.h_kv
                + r1 * tokens * s.n_layers + r0 * tokens)


def clock(theta: Sequence[float], spec: Geometry, gpu: Gpu, *, reference_peak: float, peak_fraction: float,
          gemm_tiles: Mapping[str, Any], capture_sizes: Sequence[int] | None = None) -> Callable[[Any], float]:
    """The beat clock (seconds per beat) of the GPU's calibration for the LLM `spec`. `capture_sizes` are the
    engine's CUDA-graph sizes (vLLM's default for 256 sequences and 2,048 batched tokens when unset); the clock
    arguments are accepted and not used, since the law holds at its calibration clock."""
    if len(theta) != len(NAMES):
        raise ValueError(f"cost law 2026-12 has {len(NAMES)} parameters ({', '.join(NAMES)}), got {len(theta)}")
    prices = Prices(theta, spec, int(gemm_tiles.get("sms", gpu.n_sm)), gemm_tiles,
                    CAPTURE_SIZES if capture_sizes is None else capture_sizes)

    def seconds(beat: Any) -> float:
        chunks = [(int(q), int(e)) for q, e in (beat.prefill or ())]
        decode = tuple(beat.decode or ())
        nd = sum(int(count) for _, count in decode)
        context = sum((int(c) - 1) * int(count) for c, count in decode)  # a class's context is the KV after the beat
        if not chunks and not nd:
            return 0.0
        ms = prices.mixed_ms(chunks, context, nd) if chunks else prices.decode_ms(context, nd)
        return ms * 1e-3

    return seconds
