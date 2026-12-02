"""The rule of prereg_a100_all.md, applied: the simulator's errors on the A100 cells against ServeCast's own on the same
cells, with the paper's predictions and Vidur's for reference. Runs without vLLM, on partial results too.

    python tools/vllm_sim/compare_a100.py tools/vllm_sim/results/a100_all.jsonl \\
        tools/vllm_sim/results/servecast_a100_c62ebe75.jsonl

A cell is scored when its measurement is certified and both the simulator and ServeCast converged on it. Exit status:
0 every metric within the rule, 1 a metric outside it, 2 fewer cells scored than the 105 certified ones (no verdict).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from servecast.paper import data as D

GPU = "a100_sxm_40gb"
METRICS = {"X": ("throughput_rps", "throughput_rps", 1.0), "TTFT": ("mean_ttft_ms", "mean_ttft_s", 1e3),
           "TPOT": ("mean_tpot_ms", "mean_tpot_s", 1e3)}
MARGIN_POINTS = 5.0


def lines(path: Path) -> dict[tuple[str, str, int], dict[str, Any]]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        out[(r["llm"], r["trace"], int(r["concurrency"]))] = r
    return out


def ape(pred: float | None, meas: float) -> float:
    return float("nan") if pred is None else 100.0 * abs(pred - meas) / meas


def main(sim_path: Path, servecast_path: Path) -> int:
    sim, sc = lines(sim_path), lines(servecast_path)
    rows = []
    certified = 0
    for c in D.campaigns():
        if c["gpu"] != GPU:
            continue
        for cell in c["cells"]:
            m = cell.get("measured") or {}
            if not m.get("certified"):
                continue
            certified += 1
            key = (c["llm"], c["trace"], int(cell["concurrency"]))
            s, v = sim.get(key), sc.get(key)
            if not (s and s.get("converged") and v and v.get("converged")):
                continue
            paper = (cell.get("predicted") or {}).get(c["llm"]) or {}
            vidur = cell.get("vidur") or {}
            row: dict[str, Any] = {"key": key}
            for name, (ours, theirs, scale) in METRICS.items():
                meas = m[theirs] * scale
                row[name] = {"simulator": ape(s[ours], meas), "servecast": ape(v[ours], meas),
                             "paper": ape((paper.get(theirs) or 0) * scale or None, meas),
                             "vidur": ape((vidur.get(theirs) or 0) * scale or None, meas)}
            rows.append(row)
    print(f"scored {len(rows)} of {certified} certified cells")
    if not rows:
        return 2
    inside = True
    print(f"{'metric':6s} {'simulator':>10s} {'ServeCast':>10s} {'limit':>7s} {'paper':>7s} {'Vidur':>7s}   "
          "cells where the simulator is within 5 points of ServeCast")
    for name in METRICS:
        mean = {k: sum(r[name][k] for r in rows) / len(rows) for k in ("simulator", "servecast", "paper", "vidur")}
        limit = mean["servecast"] + MARGIN_POINTS
        ok = mean["simulator"] <= limit
        inside &= ok
        per_cell = sum(r[name]["simulator"] <= r[name]["servecast"] + MARGIN_POINTS for r in rows)
        print(f"{name:6s} {mean['simulator']:9.1f}% {mean['servecast']:9.1f}% {limit:6.1f}% {mean['paper']:6.1f}% "
              f"{mean['vidur']:6.1f}%   {per_cell}/{len(rows)}" + ("" if ok else "  OUTSIDE"))
    if len(rows) < certified:
        print("NO VERDICT yet: not every certified cell is scored")
        return 2
    print("WITHIN the rule" if inside else "OUTSIDE the rule")
    return 0 if inside else 1


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1]), Path(sys.argv[2])))
