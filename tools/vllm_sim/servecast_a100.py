"""ServeCast's own prediction, with the default components (cost law c62ebe75), for every A100 cell of the paper, with
each campaign's prediction settings. Runs without vLLM.

    python tools/vllm_sim/servecast_a100.py tools/vllm_sim/results/servecast_a100_c62ebe75.jsonl

One JSON line per cell; a cell already in the file is not computed again.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from servecast.core import versions as V
from servecast.model import geometry
from servecast.model import predict as P
from servecast.paper import data as D

GPU = "a100_sxm_40gb"
CALIBRATION = "a100_sxm_40gb/c62ebe75"


def main(out: Path) -> int:
    done = set()
    if out.is_file():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["llm"], r["trace"], r["concurrency"]))
    calibration = P.load_calibration(CALIBRATION)
    components = V.resolve(None)
    for c in sorted((c for c in D.campaigns() if c["gpu"] == GPU), key=lambda c: (c["llm"], c["trace"])):
        pr = c["prediction"]
        engine = P.Engine(kv_blocks=pr["kv_blocks"], block_size=pr["block_size"],
                          max_batched_tokens=pr["max_batched_tokens"], max_sequences=pr["max_sequences"])
        for cell in c["cells"]:
            key = (c["llm"], c["trace"], cell["concurrency"])
            if key in done:
                continue
            started = time.perf_counter()
            row = P.predict_point(calibration, geometry.KNOWN[c["llm"]], P.load_workload_law(c["trace"]), engine,
                                  cell["concurrency"], cell["think_time_s"], components=components,
                                  targets=pr["targets"], seed=pr["seed"], checkpoint_ratio=pr["checkpoint_ratio"])
            rec = {"llm": c["llm"], "trace": c["trace"], "concurrency": cell["concurrency"],
                   "throughput_rps": row["throughput_rps"], "mean_ttft_ms": row["ttft_mean"] * 1e3,
                   "mean_tpot_ms": row["tpot_mean"] * 1e3, "converged": bool(row.get("converged")),
                   "seconds": time.perf_counter() - started}
            with out.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(f"{c['llm']:38s} {c['trace']:18s} N={cell['concurrency']:4d} {rec['seconds']:6.1f} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(Path(sys.argv[1])))
