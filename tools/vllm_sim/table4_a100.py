"""The A100 block of the arXiv Tables 4, 13 and 14 (TTFT, throughput and TPOT under transfer), with a row for
ServeCast's plug-in in vLLM's simulator and, given a second file, one for the simulator's own linear provider fitted on
each target LLM. Each entry is the MAPE averaged first over a trace's client populations, then across the three
traces, over the cells the paper evaluates, as the paper computes it. Runs without vLLM.

    python tools/vllm_sim/table4_a100.py tools/vllm_sim/results/a100_all.jsonl \\
        tools/vllm_sim/results/linear_a100_all.jsonl

The second file, the linear provider's run, is optional. --loads low (or high) keeps only each campaign's three lowest
(or highest) client populations, the same cells for every row.

A target whose three traces are not all simulated yet shows its partial value and the number of traces done; a "*"
marks an entry that leaves out a cell where the simulator did not converge within its 30-minute cap.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

from servecast.paper import data as D

GPU = "a100_sxm_40gb"
ORDER = ["meta-llama/Llama-3.2-3B", "meta-llama/Meta-Llama-3-8B", "Qwen/Qwen2.5-3B", "Qwen/Qwen2.5-7B",
         "deepseek-ai/deepseek-coder-1.3b-base", "deepseek-ai/deepseek-llm-7b-base"]
NAMES = ["Llama-3.2-3B", "Llama-3-8B", "Qwen2.5-3B", "Qwen2.5-7B", "DS-Coder-1.3B", "DS-LLM-7B"]
#: table -> (field in the simulator's file, field in the paper's records, scale to the simulator's units)
METRICS = {"TTFT (Table 4)": ("mean_ttft_ms", "mean_ttft_s", 1e3),
           "Throughput (Table 13)": ("throughput_rps", "throughput_rps", 1.0),
           "TPOT (Table 14)": ("mean_tpot_ms", "mean_tpot_s", 1e3)}

Pred = Callable[[dict[str, Any], dict[str, Any]], float | None]
Sim = dict[tuple[str, str, int], dict[str, Any]]
#: the row label of each simulator results file, in the order they are given
RUNS = ("ServeCast plug-in in vLLM", "vLLM linear, target-fitted")
#: --loads: which of a campaign's six client populations count, by rank
LOADS = {"all": "", "low": ", the 3 lowest loads of each campaign", "high": ", the 3 highest loads of each campaign"}
HALF = 3


def ape(pred: float, meas: float) -> float:
    return 100.0 * abs(pred - meas) / meas


def in_half(c: dict[str, Any], x: dict[str, Any], loads: str) -> bool:
    if loads == "all":
        return True
    ranks = sorted(y["concurrency"] for y in c["cells"])
    rank = ranks.index(x["concurrency"])
    return rank < HALF if loads == "low" else rank >= len(ranks) - HALF


def load(path: Path) -> Sim:
    sim: Sim = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        sim[(r["llm"], r["trace"], int(r["concurrency"]))] = r
    return sim


def entry(campaigns: list[dict[str, Any]], sim: Sim | None, target: str, pred: Pred, loads: str = "all"
          ) -> tuple[float | None, int, int]:
    """(MAPE, traces with a value, cells left out because the simulator did not converge); `sim` None for the
    paper's row, which has every cell."""
    traces: list[float] = []
    missing = 0
    for c in campaigns:
        if c["llm"] != target:
            continue
        evaluated = [x for x in c["cells"] if x.get("evaluated") and in_half(c, x, loads)]
        if sim is not None and any((c["llm"], c["trace"], x["concurrency"]) not in sim for x in evaluated):
            continue
        values = [v for v in (pred(c, x) for x in evaluated) if v is not None]
        missing += len(evaluated) - len(values)
        if values:
            traces.append(sum(values) / len(values))
    return (sum(traces) / len(traces) if traces else None), len(traces), missing


def simulated(sim: Sim, ours: str, field: str, scale: float) -> Pred:
    def pred(c: dict[str, Any], x: dict[str, Any]) -> float | None:
        r = sim.get((c["llm"], c["trace"], x["concurrency"]))
        return ape(r[ours], x["measured"][field] * scale) if r and r.get("converged") else None
    return pred


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", type=Path, nargs="+", help="the plug-in's results, then optionally the linear provider's")
    ap.add_argument("--loads", choices=tuple(LOADS), default="all",
                    help="only each campaign's 3 lowest or 3 highest client populations")
    a = ap.parse_args(argv)
    if len(a.runs) > len(RUNS):
        raise SystemExit("usage: table4_a100.py PLUGIN_JSONL [LINEAR_JSONL] [--loads all|low|high]")
    campaigns = [c for c in D.campaigns() if c["gpu"] == GPU]
    sims = [load(p) for p in a.runs]
    for title, (ours, field, scale) in METRICS.items():
        def transferred(c: dict[str, Any], x: dict[str, Any], f: str = field) -> float:
            others = [s for s in x["predicted"] if s != c["llm"]]
            return sum(ape(x["predicted"][s][f], x["measured"][f]) for s in others) / len(others)

        rows: list[tuple[str, Pred, Sim | None]] = [("ServeCast, transferred", transferred, None)]
        rows += [(label, simulated(sim, ours, field, scale), sim) for label, sim in zip(RUNS, sims, strict=False)]
        print(f"\nA100, {title}, MAPE %{LOADS[a.loads]}")
        print(f"{'':28s}" + "".join(f"{n:>15s}" for n in NAMES) + f"{'Mean':>9s}")
        for label, fn, sim in rows:
            vals = [entry(campaigns, sim, t, fn, a.loads) for t in ORDER]
            out = ""
            for v, k, miss in vals:
                star = "*" if miss else " "
                out += f"{'':>15s}" if v is None else (f"{v:14.1f}{star}" if k == 3 else f"{v:10.1f} ({k}/3){star}")
            full = [v for v, k, _ in vals if v is not None and k == 3]
            mean = f"{sum(full) / len(full):9.1f}" if len(full) == len(ORDER) else ""
            print(f"{label:28s}{out}{mean}")
    print("\n* leaves out a cell where the simulator did not converge within its 30-minute cap")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
