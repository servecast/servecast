"""The A100 block of the arXiv Tables 4, 13 and 14 (TTFT, throughput and TPOT under transfer), with a row for
ServeCast's plug-in in vLLM's simulator. Each entry is the MAPE averaged first over a trace's client populations,
then across the three traces, over the cells the paper evaluates, as the paper computes it. Runs without vLLM.

    python tools/vllm_sim/table4_a100.py tools/vllm_sim/results/a100_all.jsonl

A target whose three traces are not all simulated yet shows its partial value and the number of traces done; a "*"
marks an entry that leaves out a cell where the simulator did not converge within its 30-minute cap.
"""

from __future__ import annotations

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


def ape(pred: float, meas: float) -> float:
    return 100.0 * abs(pred - meas) / meas


def entry(campaigns: list[dict[str, Any]], sim: dict[tuple[str, str, int], dict[str, Any]], target: str,
          pred: Pred, simulated: bool) -> tuple[float | None, int, int]:
    """(MAPE, traces with a value, cells left out because the simulator did not converge)."""
    traces: list[float] = []
    missing = 0
    for c in campaigns:
        if c["llm"] != target:
            continue
        evaluated = [x for x in c["cells"] if x.get("evaluated")]
        if simulated and any((c["llm"], c["trace"], x["concurrency"]) not in sim for x in evaluated):
            continue
        values = [v for v in (pred(c, x) for x in evaluated) if v is not None]
        missing += len(evaluated) - len(values)
        if values:
            traces.append(sum(values) / len(values))
    return (sum(traces) / len(traces) if traces else None), len(traces), missing


def main(sim_path: Path) -> int:
    campaigns = [c for c in D.campaigns() if c["gpu"] == GPU]
    sim = {}
    for line in sim_path.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        sim[(r["llm"], r["trace"], int(r["concurrency"]))] = r
    for title, (ours, field, scale) in METRICS.items():
        def transferred(c: dict[str, Any], x: dict[str, Any], f: str = field) -> float:
            others = [s for s in x["predicted"] if s != c["llm"]]
            return sum(ape(x["predicted"][s][f], x["measured"][f]) for s in others) / len(others)

        def plug(c: dict[str, Any], x: dict[str, Any], f: str = field, o: str = ours, k: float = scale
                 ) -> float | None:
            r = sim.get((c["llm"], c["trace"], x["concurrency"]))
            return ape(r[o], x["measured"][f] * k) if r and r.get("converged") else None

        print(f"\nA100, {title}, MAPE %")
        print(f"{'':28s}" + "".join(f"{n:>15s}" for n in NAMES) + f"{'Mean':>9s}")
        for label, fn, simulated in (("ServeCast, transferred", transferred, False),
                                     ("ServeCast plug-in in vLLM", plug, True)):
            vals = [entry(campaigns, sim, t, fn, simulated) for t in ORDER]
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
    sys.exit(main(Path(sys.argv[1])))
